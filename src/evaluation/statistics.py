"""Inferencia estadística de la evaluación: grupos, contrastes exactos e intervalos.

* Remuestreo (*bootstrap*) **por grupos** de casi-duplicados, para que las
  fotografías correlacionadas no estrechen artificialmente los intervalos.
* Prueba exacta de McNemar con corrección de Holm y contraste de Wilcoxon
  pareado.
* Agregación a la **unidad física** (hoja u órgano) con intervalos exactos de
  Clopper y Pearson, para no contar varias tomas de la misma muestra como
  observaciones independientes.

El módulo no importa nada del paquete ``src``: el cuaderno de Colab,
autocontenido, lo incrusta tal cual.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray
from scipy import stats

CONFIDENCE_LEVEL: Final[float] = 0.95
BOOTSTRAP_RESAMPLES: Final[int] = 5000
OPERATING_TPR: Final[float] = 0.95
MIN_WILCOXON_PAIRS: Final[int] = 2
METRIC_NAMES: Final[tuple[str, ...]] = ("accuracy", "balanced_accuracy", "macro_f1")


@dataclass(frozen=True)
class Interval:
    """Estimación puntual con su intervalo de confianza.

    Attributes:
        point: Estimación sobre los datos originales.
        low: Límite inferior.
        high: Límite superior.
    """

    point: float
    low: float
    high: float


def clopper_pearson(
    successes: int, trials: int, confidence: float = CONFIDENCE_LEVEL
) -> tuple[float, float]:
    """Intervalo exacto de Clopper y Pearson para una proporción binomial.

    Args:
        successes: Número de éxitos.
        trials: Número de ensayos.
        confidence: Nivel de confianza bilateral.

    Returns:
        Tupla ``(inferior, superior)``; ``(nan, nan)`` si no hay ensayos.

    Raises:
        ValueError: Si los recuentos son incoherentes.
    """
    if trials < 0 or not 0 <= successes <= trials:
        raise ValueError("Se requiere 0 <= éxitos <= ensayos")
    if trials == 0:
        return float("nan"), float("nan")
    tail = (1.0 - confidence) / 2.0
    low = 0.0 if successes == 0 else float(stats.beta.ppf(tail, successes, trials - successes + 1))
    high = (
        1.0
        if successes == trials
        else float(stats.beta.ppf(1.0 - tail, successes + 1, trials - successes))
    )
    return low, high


def aggregate_by_specimen(
    specimen_ids: Sequence[Hashable],
    flags: NDArray[np.bool_],
    rule: Literal["any", "all"] = "any",
) -> tuple[list[Hashable], NDArray[np.bool_]]:
    """Reduce una marca por imagen a una marca por unidad física.

    Con ``rule="any"`` un espécimen se marca si **alguna** de sus tomas lo está.
    Para «aceptado como concluyente» es la regla prudente: basta una toma
    aceptada para que una persona usuaria reciba un diagnóstico espurio.

    Args:
        specimen_ids: Identificador de espécimen de cada imagen.
        flags: Marca booleana de cada imagen.
        rule: ``"any"`` (alguna toma) o ``"all"`` (todas las tomas).

    Returns:
        Identificadores únicos, en orden de primera aparición, y su marca.

    Raises:
        ValueError: Si las longitudes difieren.
    """
    if len(specimen_ids) != len(flags):
        raise ValueError("Los identificadores y las marcas deben tener la misma longitud")
    order: dict[Hashable, list[bool]] = {}
    for identifier, flag in zip(specimen_ids, np.asarray(flags, dtype=bool), strict=True):
        order.setdefault(identifier, []).append(bool(flag))
    reducer = any if rule == "any" else all
    return list(order), np.array([reducer(values) for values in order.values()], dtype=bool)


def aggregate_scores_by_specimen(
    specimen_ids: Sequence[Hashable],
    scores: NDArray[np.float64],
    how: Literal["max", "mean"] = "max",
) -> tuple[list[Hashable], NDArray[np.float64]]:
    """Reduce una puntuación por imagen a una puntuación por unidad física.

    Args:
        specimen_ids: Identificador de espécimen de cada imagen.
        scores: Puntuación de cada imagen.
        how: ``"max"`` (toma más confiada) o ``"mean"``.

    Returns:
        Identificadores únicos, en orden de primera aparición, y su puntuación.

    Raises:
        ValueError: Si las longitudes difieren.
    """
    if len(specimen_ids) != len(scores):
        raise ValueError("Los identificadores y las puntuaciones deben tener la misma longitud")
    order: dict[Hashable, list[float]] = {}
    for identifier, score in zip(specimen_ids, np.asarray(scores, dtype=np.float64), strict=True):
        order.setdefault(identifier, []).append(float(score))
    reducer = np.max if how == "max" else np.mean
    return list(order), np.array([reducer(values) for values in order.values()], dtype=np.float64)


@dataclass(frozen=True)
class SpecimenRate:
    """Tasa a nivel de unidad física con su intervalo exacto.

    Attributes:
        images: Imágenes evaluadas.
        image_events: Imágenes con el suceso (p. ej., aceptadas).
        specimens: Unidades físicas distintas.
        specimen_events: Unidades con el suceso según la regla de agregación.
        rate: Proporción de unidades con el suceso.
        low: Límite inferior de Clopper y Pearson.
        high: Límite superior de Clopper y Pearson.
    """

    images: int
    image_events: int
    specimens: int
    specimen_events: int
    rate: float
    low: float
    high: float


def specimen_rate(
    specimen_ids: Sequence[Hashable],
    flags: NDArray[np.bool_],
    rule: Literal["any", "all"] = "any",
    confidence: float = CONFIDENCE_LEVEL,
) -> SpecimenRate:
    """Tasa de un suceso por unidad física, con intervalo exacto de Clopper y Pearson.

    Args:
        specimen_ids: Identificador de espécimen de cada imagen.
        flags: Suceso de cada imagen.
        rule: Regla de agregación a la unidad física.
        confidence: Nivel de confianza.

    Returns:
        Recuentos por imagen y por unidad física, tasa e intervalo.
    """
    _, aggregated = aggregate_by_specimen(specimen_ids, flags, rule)
    events = int(aggregated.sum())
    low, high = clopper_pearson(events, len(aggregated), confidence)
    return SpecimenRate(
        images=len(flags),
        image_events=int(np.asarray(flags, dtype=bool).sum()),
        specimens=len(aggregated),
        specimen_events=events,
        rate=events / len(aggregated) if len(aggregated) else float("nan"),
        low=low,
        high=high,
    )


def confusion_by_group(
    labels: NDArray[np.int64],
    predictions: NDArray[np.int64],
    groups: Sequence[Hashable],
    num_classes: int,
) -> tuple[list[Hashable], NDArray[np.float64]]:
    """Matriz de confusión de cada grupo, aplanada ``(G, C·C)``.

    Args:
        labels: Etiquetas verdaderas ``(N,)``.
        predictions: Clases predichas ``(N,)``.
        groups: Grupo de cada imagen.
        num_classes: Número de clases.

    Returns:
        Identificadores de grupo y recuentos por grupo.
    """
    names = list(dict.fromkeys(groups))
    position = {name: index for index, name in enumerate(names)}
    counts = np.zeros((len(names), num_classes * num_classes), dtype=np.float64)
    for group, label, prediction in zip(groups, labels, predictions, strict=True):
        counts[position[group], int(label) * num_classes + int(prediction)] += 1.0
    return names, counts


def metrics_from_confusions(confusions: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
    """Exactitud, exactitud equilibrada y Macro-F1 de varias matrices de confusión.

    Se sigue la convención de ``scikit-learn``: el Macro-F1 promedia todas las
    clases (F1 nulo si no hay aciertos) y la exactitud equilibrada ignora las
    clases sin muestras verdaderas.

    Args:
        confusions: Matrices ``(B, C, C)`` con filas = clase real.

    Returns:
        Un vector ``(B,)`` por métrica.
    """
    diagonal = np.einsum("bii->bi", confusions)
    support = confusions.sum(axis=2)
    predicted = confusions.sum(axis=1)
    total = confusions.sum(axis=(1, 2))
    recall = np.divide(diagonal, support, out=np.zeros_like(diagonal), where=support > 0)
    denominator = support + predicted
    f1 = np.divide(2.0 * diagonal, denominator, out=np.zeros_like(diagonal), where=denominator > 0)
    present = support > 0
    return {
        "accuracy": diagonal.sum(axis=1) / np.maximum(total, 1.0),
        "balanced_accuracy": (recall * present).sum(axis=1) / np.maximum(present.sum(axis=1), 1),
        "macro_f1": f1.mean(axis=1),
    }


def cluster_bootstrap_metrics(
    labels: NDArray[np.int64],
    predictions_by_seed: Sequence[NDArray[np.int64]],
    groups: Sequence[Hashable],
    num_classes: int,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    confidence: float = CONFIDENCE_LEVEL,
) -> dict[str, Interval]:
    """Intervalos *bootstrap* por grupos de las métricas medias entre semillas.

    En cada remuestreo se extraen con reemplazo los **grupos** (componentes
    conexas de dHash) y se promedia la métrica de todas las semillas sobre el
    mismo remuestreo, de modo que las semillas se comparan sobre los mismos datos.

    Args:
        labels: Etiquetas verdaderas ``(N,)``.
        predictions_by_seed: Una predicción ``(N,)`` por semilla.
        groups: Grupo de cada imagen.
        num_classes: Número de clases.
        n_resamples: Número de remuestreos.
        seed: Semilla del generador.
        confidence: Nivel de confianza.

    Returns:
        Intervalo de cada métrica de :data:`METRIC_NAMES`.
    """
    names: list[Hashable] = []
    per_seed_counts = []
    for predictions in predictions_by_seed:
        names, counts = confusion_by_group(labels, predictions, groups, num_classes)
        per_seed_counts.append(counts)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(
        len(names), np.full(len(names), 1.0 / len(names)), size=n_resamples
    ).astype(np.float64)
    tail = (1.0 - confidence) / 2.0
    shape = (-1, num_classes, num_classes)
    resampled = [metrics_from_confusions((draws @ counts).reshape(shape)) for counts in per_seed_counts]
    observed = [metrics_from_confusions(counts.sum(axis=0).reshape((1, *shape[1:]))) for counts in per_seed_counts]
    intervals: dict[str, Interval] = {}
    for metric in METRIC_NAMES:
        distribution = np.mean([values[metric] for values in resampled], axis=0)
        intervals[metric] = Interval(
            point=float(np.mean([values[metric][0] for values in observed])),
            low=float(np.quantile(distribution, tail)),
            high=float(np.quantile(distribution, 1.0 - tail)),
        )
    return intervals


@dataclass(frozen=True)
class McNemarResult:
    """Resultado de la prueba exacta de McNemar.

    Attributes:
        only_a: Imágenes que acierta solo el modelo A.
        only_b: Imágenes que acierta solo el modelo B.
        p_value: Valor p bilateral exacto.
    """

    only_a: int
    only_b: int
    p_value: float


def mcnemar_exact(correct_a: NDArray[np.bool_], correct_b: NDArray[np.bool_]) -> McNemarResult:
    """Prueba exacta bilateral de McNemar sobre aciertos pareados.

    Bajo la hipótesis nula, las discordancias se reparten como una binomial
    ``B(b + c, 1/2)``. El contraste es exacto (sin aproximación χ²), adecuado
    con pocas discordancias.

    Args:
        correct_a: Acierto de A en cada imagen.
        correct_b: Acierto de B en las mismas imágenes.

    Returns:
        Discordancias y valor p; 1 si no hay discordancias.

    Raises:
        ValueError: Si las longitudes difieren.
    """
    first = np.asarray(correct_a, dtype=bool)
    second = np.asarray(correct_b, dtype=bool)
    if first.shape != second.shape:
        raise ValueError("Los aciertos de A y B deben tener la misma longitud")
    only_a = int((first & ~second).sum())
    only_b = int((~first & second).sum())
    discordant = only_a + only_b
    if discordant == 0:
        return McNemarResult(only_a, only_b, 1.0)
    p_value = float(stats.binomtest(min(only_a, only_b), discordant, 0.5).pvalue)
    return McNemarResult(only_a, only_b, min(p_value, 1.0))


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Valores p ajustados por el método de Holm y Bonferroni.

    Args:
        p_values: Valores p sin ajustar.

    Returns:
        Valores p ajustados, en el orden de entrada y acotados a 1.
    """
    values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


def paired_wilcoxon(first: NDArray[np.float64], second: NDArray[np.float64]) -> float:
    """Valor p bilateral del contraste de Wilcoxon de rangos con signo pareado.

    Args:
        first: Valores del método A.
        second: Valores del método B, pareados con A.

    Returns:
        Valor p; 1 si todas las diferencias son nulas o hay menos de dos pares.

    Raises:
        ValueError: Si las longitudes difieren.
    """
    first_values = np.asarray(first, dtype=np.float64)
    second_values = np.asarray(second, dtype=np.float64)
    if first_values.shape != second_values.shape:
        raise ValueError("Los dos métodos deben tener el mismo número de pares")
    differences = first_values - second_values
    if len(differences) < MIN_WILCOXON_PAIRS or not np.any(differences != 0.0):
        return 1.0
    return float(stats.wilcoxon(differences, alternative="two-sided").pvalue)


def bootstrap_mean_interval(
    values: NDArray[np.float64],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    confidence: float = CONFIDENCE_LEVEL,
) -> Interval:
    """Intervalo *bootstrap* percentil de la media de una muestra (pareada si son diferencias).

    Args:
        values: Valores (o diferencias pareadas) por imagen.
        n_resamples: Número de remuestreos.
        seed: Semilla del generador.
        confidence: Nivel de confianza.

    Returns:
        Media e intervalo percentil.
    """
    data = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(data), size=(n_resamples, len(data)))
    means = data[indices].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return Interval(
        point=float(data.mean()),
        low=float(np.quantile(means, tail)),
        high=float(np.quantile(means, 1.0 - tail)),
    )


def auroc(positive_scores: NDArray[np.float64], negative_scores: NDArray[np.float64]) -> float:
    """Área bajo la curva ROC (U de Mann y Whitney, con empates a medias).

    Args:
        positive_scores: Puntuaciones del dominio (mayor = más típico).
        negative_scores: Puntuaciones OOD.

    Returns:
        AUROC en ``[0, 1]``.
    """
    scores = np.concatenate([positive_scores, negative_scores])
    ranks = stats.rankdata(scores)
    n_pos, n_neg = len(positive_scores), len(negative_scores)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fpr_at_tpr(
    positive_scores: NDArray[np.float64],
    negative_scores: NDArray[np.float64],
    tpr: float = OPERATING_TPR,
) -> float:
    """Fracción de OOD aceptada cuando se acepta al menos ``tpr`` del dominio.

    Args:
        positive_scores: Puntuaciones del dominio.
        negative_scores: Puntuaciones OOD.
        tpr: Tasa de verdaderos positivos exigida.

    Returns:
        Tasa de falsos positivos en ese punto de operación.
    """
    threshold = float(np.quantile(positive_scores, 1.0 - tpr, method="lower"))
    return float((np.asarray(negative_scores) >= threshold).mean())


def cluster_bootstrap_auroc(
    positive_scores: NDArray[np.float64],
    positive_groups: Sequence[Hashable],
    negative_scores: NDArray[np.float64],
    negative_groups: Sequence[Hashable],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    confidence: float = CONFIDENCE_LEVEL,
) -> Interval:
    """AUROC con intervalo *bootstrap* que remuestrea grupos de cada clase por separado.

    Args:
        positive_scores: Puntuaciones del dominio.
        positive_groups: Grupo (o unidad física) de cada positivo.
        negative_scores: Puntuaciones OOD.
        negative_groups: Grupo (o unidad física) de cada negativo.
        n_resamples: Número de remuestreos.
        seed: Semilla del generador.
        confidence: Nivel de confianza.

    Returns:
        AUROC e intervalo percentil.
    """
    rng = np.random.default_rng(seed)

    def members(groups: Sequence[Hashable]) -> list[NDArray[np.int64]]:
        index: dict[Hashable, list[int]] = {}
        for position, group in enumerate(groups):
            index.setdefault(group, []).append(position)
        return [np.asarray(values, dtype=np.int64) for values in index.values()]

    positive_members, negative_members = members(positive_groups), members(negative_groups)
    draws = np.empty(n_resamples, dtype=np.float64)
    for step in range(n_resamples):
        picked_pos = np.concatenate(
            [positive_members[i] for i in rng.integers(0, len(positive_members), len(positive_members))]
        )
        picked_neg = np.concatenate(
            [negative_members[i] for i in rng.integers(0, len(negative_members), len(negative_members))]
        )
        draws[step] = auroc(positive_scores[picked_pos], negative_scores[picked_neg])
    tail = (1.0 - confidence) / 2.0
    return Interval(
        point=auroc(positive_scores, negative_scores),
        low=float(np.quantile(draws, tail)),
        high=float(np.quantile(draws, 1.0 - tail)),
    )
