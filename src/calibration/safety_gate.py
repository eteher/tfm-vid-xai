"""Puerta de seguridad dual: confianza calibrada y puntuación latente de dominio.

La confianza *softmax* calibrada, por sí sola, deja pasar como concluyentes
imágenes fuera de dominio que el modelo asigna con seguridad a una clase
cerrada. Se le añade una segunda comprobación, ajustada **solo con datos de
entrenamiento y validación del dominio** (ningún dato OOD ni de campo
interviene):

* Energía libre ``E(x; T) = -T · log Σ_k exp(z_k / T)``: más alta cuanto más
  atípico es el vector de logits.
* Distancia de Mahalanobis mínima, sobre los *embeddings* globales previos a la
  capa lineal, a las medias de clase del entrenamiento, con la **covarianza
  compartida** (*tied*) de todas las clases de Lee et al. (2018): se estima
  una única ``Σ`` sobre los residuos ``z_i − μ_{y_i}`` y se regulariza por
  contracción de Ledoit y Wolf, de modo que ``d_M(x) = min_k √((z − μ_k)ᵀ Σ⁻¹
  (z − μ_k))`` sigue siendo estable aunque la dimensión (1280) sea grande
  frente al número de muestras por clase.
* Fracción de lámina foliar del encuadre, solo como métrica informativa: no
  bloquea por sí sola, porque una hoja con mucha necrosis o un encuadre muy
  cercano pueden tener poca fracción verde y ser perfectamente diagnosticables.
  Solo se convierte en barrera si ``use_foliar_gate`` se activa de forma
  explícita.

**Control de multiplicidad.** Cada barrera añadida multiplica la probabilidad de
abstener sobre una imagen válida. Para que la abstención total en validación
quede en ``alpha_total`` (≈ 5 %) se reparte ese presupuesto con la corrección de
Bonferroni: con ``m`` barreras (confianza y puntuación latente, más la foliar si
está activa) cada una admite una cola ``alpha_total / m``, y la barrera latente
reparte la suya a partes iguales entre energía y Mahalanobis. Por la cota de la
unión, la abstención conjunta en validación no supera ``alpha_total``.

El módulo no importa nada del paquete ``src``: el cuaderno de Colab,
autocontenido, lo incrusta tal cual.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

_SAFETY_LOG: Final[logging.Logger] = logging.getLogger("tfm.safety_gate")

REASON_LOW_CONFIDENCE: Final[str] = "baja confianza probabilística"
REASON_LATENT_SHIFT: Final[str] = "atipicidad latente o cambio de dominio"
REASON_LOW_FOLIAGE: Final[str] = "encuadre con insuficiente lámina foliar"
REASON_ORDER: Final[tuple[str, ...]] = (
    REASON_LOW_CONFIDENCE,
    REASON_LATENT_SHIFT,
    REASON_LOW_FOLIAGE,
)
TOTAL_ABSTENTION_ALPHA: Final[float] = 0.05
LATENT_SCORE_COUNT: Final[int] = 2


def barrier_alpha(alpha_total: float, use_foliar_gate: bool = False) -> float:
    """Cola que admite cada barrera tras la corrección de Bonferroni.

    Args:
        alpha_total: Abstención total tolerada en validación.
        use_foliar_gate: Si la fracción foliar actúa como barrera adicional.

    Returns:
        ``alpha_total`` dividido entre el número de barreras (2 o 3).
    """
    barriers = 3 if use_foliar_gate else 2
    return alpha_total / barriers


def free_energy(logits: NDArray[np.floating], temperature: float) -> NDArray[np.float64]:
    """Energía libre ``E(x; T) = -T · log Σ_k exp(z_k / T)`` de cada muestra.

    Args:
        logits: Logits ``(N, C)``.
        temperature: Temperatura calibrada ``T > 0``.

    Returns:
        Vector ``(N,)``; valores más bajos indican muestras más típicas.
    """
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    peak = scaled.max(axis=1)
    log_sum = peak + np.log(np.exp(scaled - peak[:, None]).sum(axis=1))
    return -temperature * log_sum


@dataclass(frozen=True)
class LatentStatistics:
    """Estadísticos del entrenamiento para la distancia de Mahalanobis.

    Attributes:
        class_means: Medias de clase de los *embeddings*, ``(C, D)``.
        precision: Inversa de la covarianza compartida contraída, ``(D, D)``.
        shrinkage: Intensidad de contracción de Ledoit y Wolf aplicada.
    """

    class_means: NDArray[np.float64]
    precision: NDArray[np.float64]
    shrinkage: float


def ledoit_wolf_shrinkage(centered: NDArray[np.float64]) -> float:
    """Intensidad de contracción de Ledoit y Wolf (2004) hacia ``μ·I``.

    Args:
        centered: Observaciones centradas ``(N, D)``.

    Returns:
        Intensidad en ``[0, 1]``.
    """
    samples, dimension = centered.shape
    sample_cov = centered.T @ centered / samples
    scale = float(np.trace(sample_cov)) / dimension
    spread = float(((sample_cov - scale * np.eye(dimension)) ** 2).sum()) / dimension
    if spread <= 0.0:
        return 1.0
    fourth_moment = float((np.einsum("nd,nd->n", centered, centered) ** 2).sum())
    noise = (fourth_moment - samples * float((sample_cov**2).sum())) / (
        samples**2 * dimension
    )
    return float(min(max(noise, 0.0), spread) / spread)


def fit_latent_statistics(
    embeddings: NDArray[np.floating], labels: NDArray[np.int64], num_classes: int
) -> LatentStatistics:
    """Ajusta medias de clase y covarianza compartida contraída con el entrenamiento.

    Args:
        embeddings: *Embeddings* de entrenamiento ``(N, D)``.
        labels: Etiquetas de entrenamiento ``(N,)``.
        num_classes: Número de clases.

    Returns:
        Estadísticos para :func:`mahalanobis_min_distance`.

    Raises:
        ValueError: Si alguna clase no tiene muestras.
    """
    features = np.asarray(embeddings, dtype=np.float64)
    counts = np.bincount(labels, minlength=num_classes)
    if (counts == 0).any():
        raise ValueError("Alguna clase no tiene muestras de entrenamiento")
    means = np.stack([features[labels == index].mean(axis=0) for index in range(num_classes)])
    centered = features - means[labels]
    shrinkage = ledoit_wolf_shrinkage(centered)
    dimension = features.shape[1]
    covariance = centered.T @ centered / len(centered)
    scale = float(np.trace(covariance)) / dimension
    shrunk = (1.0 - shrinkage) * covariance + shrinkage * scale * np.eye(dimension)
    precision = np.linalg.inv(shrunk)
    _SAFETY_LOG.info(
        "Estadísticos latentes ajustados: %d clases, dimensión %d, contracción %.4f",
        num_classes,
        dimension,
        shrinkage,
    )
    return LatentStatistics(class_means=means, precision=precision, shrinkage=shrinkage)


def mahalanobis_min_distance(
    embeddings: NDArray[np.floating], statistics: LatentStatistics
) -> NDArray[np.float64]:
    """Distancia de Mahalanobis a la media de clase más cercana.

    Args:
        embeddings: *Embeddings* ``(N, D)``.
        statistics: Estadísticos del entrenamiento.

    Returns:
        Vector ``(N,)`` de distancias no negativas.
    """
    features = np.asarray(embeddings, dtype=np.float64)
    squared = np.stack(
        [
            np.einsum("nd,de,ne->n", diff, statistics.precision, diff)
            for diff in (features - mean for mean in statistics.class_means)
        ]
    )
    return np.sqrt(np.clip(squared.min(axis=0), 0.0, None))


@dataclass(frozen=True)
class SafetyThresholds:
    """Umbrales de la puerta dual; ``None`` desactiva la comprobación respectiva.

    Attributes:
        tau: Umbral de la confianza calibrada máxima (se acepta si ``>= tau``).
        max_energy: Energía libre máxima aceptada.
        max_mahalanobis: Distancia de Mahalanobis máxima aceptada.
        min_foliar_fraction: Fracción foliar mínima; solo bloquea si
            ``use_foliar_gate`` es ``True``.
        use_foliar_gate: Convierte la fracción foliar en barrera de abstención.
        alpha_total: Abstención total tolerada en validación (Bonferroni).
        alpha_barrier: Cola asignada a cada barrera tras la corrección.
    """

    tau: float
    max_energy: float | None = None
    max_mahalanobis: float | None = None
    min_foliar_fraction: float | None = None
    use_foliar_gate: bool = False
    alpha_total: float | None = None
    alpha_barrier: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serializa los umbrales para el JSON de la puerta."""
        return {
            "tau": self.tau,
            "max_energy": self.max_energy,
            "max_mahalanobis": self.max_mahalanobis,
            "min_foliar_fraction": self.min_foliar_fraction,
            "use_foliar_gate": self.use_foliar_gate,
            "alpha_total": self.alpha_total,
            "alpha_barrier": self.alpha_barrier,
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> SafetyThresholds:
        """Reconstruye los umbrales a partir de su JSON.

        Cuando ``use_foliar_gate`` no se especifica, la barrera foliar se activa
        si el JSON incluye una fracción foliar mínima y se desactiva en caso
        contrario.
        """
        min_foliar = _optional_float(values.get("min_foliar_fraction"))
        return cls(
            tau=float(values["tau"]),
            max_energy=_optional_float(values.get("max_energy")),
            max_mahalanobis=_optional_float(values.get("max_mahalanobis")),
            min_foliar_fraction=min_foliar,
            use_foliar_gate=bool(values.get("use_foliar_gate", min_foliar is not None)),
            alpha_total=_optional_float(values.get("alpha_total")),
            alpha_barrier=_optional_float(values.get("alpha_barrier")),
        )


def _optional_float(value: object) -> float | None:
    """Convierte un valor JSON opcional en ``float`` o ``None``."""
    return None if value is None else float(value)  # type: ignore[arg-type]


def calibrate_safety_thresholds(
    tau: float,
    validation_energy: NDArray[np.float64],
    validation_mahalanobis: NDArray[np.float64],
    validation_foliar_fraction: NDArray[np.float64] | None = None,
    alpha_total: float = TOTAL_ABSTENTION_ALPHA,
    use_foliar_gate: bool = False,
) -> SafetyThresholds:
    """Fija los umbrales latentes con validación y corrección de Bonferroni.

    La barrera latente dispone de ``barrier_alpha`` y lo reparte a partes iguales
    entre energía y Mahalanobis, de modo que la unión de las tres comprobaciones
    (τ, energía, Mahalanobis) abstiene a lo sumo ``alpha_total`` del dominio en
    validación. ``tau`` debe haberse elegido con la misma cola ``barrier_alpha``
    como suelo.

    Args:
        tau: Umbral de confianza ya elegido con validación.
        validation_energy: Energía libre de validación.
        validation_mahalanobis: Distancia de Mahalanobis de validación.
        validation_foliar_fraction: Fracción foliar de validación; necesaria
            solo si ``use_foliar_gate``.
        alpha_total: Abstención total tolerada en validación.
        use_foliar_gate: Activa la fracción foliar como barrera adicional.

    Returns:
        Umbrales de la puerta dual.

    Raises:
        ValueError: Si se pide la barrera foliar sin fracciones de validación.
    """
    alpha_barrier = barrier_alpha(alpha_total, use_foliar_gate)
    tail = alpha_barrier / LATENT_SCORE_COUNT
    min_foliar: float | None = None
    if validation_foliar_fraction is not None:
        min_foliar = float(np.quantile(validation_foliar_fraction, alpha_barrier))
    elif use_foliar_gate:
        raise ValueError("La barrera foliar necesita la fracción foliar de validación")
    return SafetyThresholds(
        tau=float(tau),
        max_energy=float(np.quantile(validation_energy, 1.0 - tail)),
        max_mahalanobis=float(np.quantile(validation_mahalanobis, 1.0 - tail)),
        min_foliar_fraction=min_foliar,
        use_foliar_gate=use_foliar_gate,
        alpha_total=float(alpha_total),
        alpha_barrier=float(alpha_barrier),
    )


@dataclass(frozen=True)
class GateOutcome:
    """Decisión vectorizada de la puerta dual.

    Attributes:
        low_confidence: ``True`` si la confianza calibrada no alcanza τ.
        latent_shift: ``True`` si la energía o la distancia de Mahalanobis
            superan su umbral.
        low_foliage: ``True`` si la fracción foliar es inferior al mínimo
            (siempre ``False`` si la barrera foliar no está activa).
    """

    low_confidence: NDArray[np.bool_]
    latent_shift: NDArray[np.bool_]
    low_foliage: NDArray[np.bool_]

    @property
    def accepted(self) -> NDArray[np.bool_]:
        """Muestras aceptadas: pasan las tres comprobaciones."""
        return ~(self.low_confidence | self.latent_shift | self.low_foliage)

    def reasons(self, index: int) -> tuple[str, ...]:
        """Motivos de abstención de una muestra, en el orden canónico."""
        flags = (
            bool(self.low_confidence[index]),
            bool(self.latent_shift[index]),
            bool(self.low_foliage[index]),
        )
        return tuple(reason for reason, active in zip(REASON_ORDER, flags, strict=True) if active)


def evaluate_safety_gate(
    confidence: NDArray[np.float64],
    energy: NDArray[np.float64] | None,
    mahalanobis: NDArray[np.float64] | None,
    foliar_fraction: NDArray[np.float64] | None,
    thresholds: SafetyThresholds,
) -> GateOutcome:
    """Aplica la puerta dual a un lote de muestras.

    Una muestra es concluyente solo si la confianza calibrada alcanza τ **y** su
    puntuación latente cae en la región de aceptación del dominio. Las
    puntuaciones ausentes (``None``) o sin umbral no se comprueban.

    Args:
        confidence: Confianza calibrada máxima ``(N,)``.
        energy: Energía libre ``(N,)`` o ``None``.
        mahalanobis: Distancia de Mahalanobis ``(N,)`` o ``None``.
        foliar_fraction: Fracción foliar ``(N,)`` o ``None``.
        thresholds: Umbrales fijados con validación.

    Returns:
        Decisión desglosada por motivo.
    """
    size = len(confidence)
    never = np.zeros(size, dtype=bool)
    latent = never.copy()
    if energy is not None and thresholds.max_energy is not None:
        latent |= np.asarray(energy) > thresholds.max_energy
    if mahalanobis is not None and thresholds.max_mahalanobis is not None:
        latent |= np.asarray(mahalanobis) > thresholds.max_mahalanobis
    low_foliage = never
    if (
        thresholds.use_foliar_gate
        and foliar_fraction is not None
        and thresholds.min_foliar_fraction is not None
    ):
        low_foliage = np.asarray(foliar_fraction) < thresholds.min_foliar_fraction
    return GateOutcome(
        low_confidence=np.asarray(confidence) < thresholds.tau,
        latent_shift=latent,
        low_foliage=low_foliage,
    )


def validation_joint_coverage(outcome: GateOutcome) -> float:
    """Cobertura conjunta (fracción aceptada) de la puerta dual en validación."""
    return float(outcome.accepted.mean())
