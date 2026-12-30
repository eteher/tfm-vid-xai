"""Controles adicionales sin reentrenar: *baselines* clásicos, controles negativos y calibración.

El módulo es autocontenido (solo NumPy, SciPy y Pillow) porque se incrusta tal
cual en los cuadernos de Colab, que no clonan el repositorio. Todas las
funciones trabajan con tablas ya calculadas (logits, probabilidades, imágenes)
y no cargan datos ni modelos, de modo que pueden probarse de forma aislada.
"""

from __future__ import annotations

import io
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.optimize import minimize_scalar

HISTOGRAM_BINS: Final[int] = 32
GLCM_LEVELS: Final[int] = 32
GLCM_ANGLES: Final[tuple[tuple[int, int], ...]] = ((0, 1), (-1, 1), (-1, 0), (-1, -1))
GLCM_PROPERTY_NAMES: Final[tuple[str, ...]] = (
    "contraste",
    "disimilitud",
    "homogeneidad",
    "energía",
    "correlación",
)
UINT8_LEVELS: Final[int] = 256
NEUTRAL_GRAY: Final[int] = 128
CANVAS_MAX_SIDE_PX: Final[int] = 1024
CANVAS_JPEG_QUALITY: Final[int] = 88
PROBABILITY_FLOOR: Final[float] = 1e-12
ECE_BINS: Final[int] = 15
# Matrices de transformación sRGB (D65) -> XYZ y blanco de referencia.
SRGB_TO_XYZ: Final[NDArray[np.float64]] = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
D65_WHITE: Final[NDArray[np.float64]] = np.array([0.95047, 1.0, 1.08883])
LAB_EPSILON: Final[float] = 216.0 / 24389.0
LAB_KAPPA: Final[float] = 24389.0 / 27.0


# ---------------------------------------------------------------------------
# Características clásicas: histogramas de color y textura GLCM
# ---------------------------------------------------------------------------
def rgb_to_lab(rgb: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Convierte una imagen sRGB de 8 bits a CIE L*a*b* (iluminante D65).

    Args:
        rgb: Imagen ``(alto, ancho, 3)`` en ``uint8``.

    Returns:
        Imagen ``(alto, ancho, 3)`` con L* en ``[0, 100]`` y a*, b* en torno a 0.
    """
    linear = rgb.astype(np.float64) / (UINT8_LEVELS - 1)
    linear = np.where(linear <= 0.04045, linear / 12.92, ((linear + 0.055) / 1.055) ** 2.4)
    xyz = linear @ SRGB_TO_XYZ.T / D65_WHITE
    f = np.where(xyz > LAB_EPSILON, np.cbrt(xyz), (LAB_KAPPA * xyz + 16.0) / 116.0)
    lightness = 116.0 * f[..., 1] - 16.0
    return np.stack(
        [lightness, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1
    )


def _normalized_histogram(
    values: NDArray[np.float64], bins: int, value_range: tuple[float, float]
) -> NDArray[np.float64]:
    counts, _ = np.histogram(values, bins=bins, range=value_range)
    return counts / max(int(counts.sum()), 1)


def color_histogram_features(image: Image.Image, bins: int = HISTOGRAM_BINS) -> NDArray[np.float64]:
    """Histogramas normalizados de HSV y CIE L*a*b*, ``bins`` intervalos por canal.

    Args:
        image: Imagen RGB.
        bins: Intervalos por canal.

    Returns:
        Vector de ``6 * bins`` componentes (H, S, V, L*, a*, b*).
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    hsv = np.asarray(image.convert("RGB").convert("HSV"), dtype=np.float64)
    lab = rgb_to_lab(rgb)
    uint8_range = (0.0, float(UINT8_LEVELS))
    chroma_range = (-128.0, 128.0)
    parts = [_normalized_histogram(hsv[..., channel], bins, uint8_range) for channel in range(3)]
    parts.append(_normalized_histogram(lab[..., 0], bins, (0.0, 100.0)))
    parts += [_normalized_histogram(lab[..., channel], bins, chroma_range) for channel in (1, 2)]
    return np.concatenate(parts)


def glcm_features(
    gray: NDArray[np.uint8],
    levels: int = GLCM_LEVELS,
    offsets: Sequence[tuple[int, int]] = GLCM_ANGLES,
) -> NDArray[np.float64]:
    """Propiedades de la matriz de co-ocurrencia de niveles de gris, promediadas por ángulo.

    La matriz es simétrica y normalizada, con distancia 1. Se calculan contraste,
    disimilitud, homogeneidad, energía y correlación, en este orden.

    Args:
        gray: Imagen en grises ``(alto, ancho)`` en ``uint8``.
        levels: Niveles tras cuantizar.
        offsets: Desplazamientos ``(dy, dx)`` de los ángulos 0°, 45°, 90° y 135°.

    Returns:
        Vector de 5 propiedades.
    """
    quantized = (gray.astype(np.int64) * levels // UINT8_LEVELS).clip(0, levels - 1)
    height, width = quantized.shape
    index = np.arange(levels, dtype=np.float64)
    rows, cols = np.meshgrid(index, index, indexing="ij")
    totals = np.zeros(len(GLCM_PROPERTY_NAMES))
    for dy, dx in offsets:
        origin = quantized[max(0, -dy) : height - max(0, dy), max(0, -dx) : width - max(0, dx)]
        shifted = quantized[max(0, dy) : height - max(0, -dy), max(0, dx) : width - max(0, -dx)]
        matrix = np.bincount(
            (origin * levels + shifted).ravel(), minlength=levels * levels
        ).reshape(levels, levels).astype(np.float64)
        matrix = matrix + matrix.T
        matrix /= matrix.sum()
        mean_row = float((rows * matrix).sum())
        mean_col = float((cols * matrix).sum())
        std_row = math.sqrt(float((((rows - mean_row) ** 2) * matrix).sum()))
        std_col = math.sqrt(float((((cols - mean_col) ** 2) * matrix).sum()))
        difference = np.abs(rows - cols)
        correlation = (
            float((((rows - mean_row) * (cols - mean_col)) * matrix).sum()) / (std_row * std_col)
            if std_row > 0.0 and std_col > 0.0
            else 1.0
        )
        totals += np.array(
            [
                float((difference**2 * matrix).sum()),
                float((difference * matrix).sum()),
                float((matrix / (1.0 + difference**2)).sum()),
                math.sqrt(float((matrix**2).sum())),
                correlation,
            ]
        )
    return totals / len(offsets)


def classical_features(image: Image.Image) -> NDArray[np.float64]:
    """Vector clásico: histogramas HSV y L*a*b* de 32 intervalos más 5 propiedades GLCM."""
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    return np.concatenate([color_histogram_features(image), glcm_features(gray)])


# ---------------------------------------------------------------------------
# Controles negativos y sensibilidad del preprocesado
# ---------------------------------------------------------------------------
def simulate_canvas_pipeline(
    image: Image.Image,
    max_side_px: int = CANVAS_MAX_SIDE_PX,
    quality: int = CANVAS_JPEG_QUALITY,
) -> Image.Image:
    """Aproxima el saneado de la PWA: reducción a ``max_side_px`` y recodificación JPEG.

    Reproduce en Pillow lo que hace el ``<canvas>`` del navegador: lado largo
    como máximo ``max_side_px`` y JPEG de calidad ``quality`` (0,88 en la
    aplicación). No es idéntico bit a bit al codificador del navegador; sirve
    para medir cuánto cambia la predicción con una segunda compresión.

    Args:
        image: Imagen ya orientada.
        max_side_px: Lado largo máximo.
        quality: Calidad JPEG de 1 a 95.

    Returns:
        Imagen RGB decodificada tras la recompresión.
    """
    rgb = image.convert("RGB")
    longest = max(rgb.size)
    if longest > max_side_px:
        scale = max_side_px / longest
        rgb = rgb.resize(
            (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))),
            Image.Resampling.BICUBIC,
        )
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB")


def mask_out_foliage(
    image: Image.Image, mask: NDArray[np.bool_], fill: int = NEUTRAL_GRAY
) -> Image.Image:
    """Deja solo el fondo: sustituye por gris neutro los píxeles foliares.

    Args:
        image: Imagen RGB.
        mask: Máscara foliar ``(alto, ancho)`` (``True`` es hoja).
        fill: Nivel de gris que sustituye a la hoja.

    Returns:
        Imagen RGB con la hoja borrada y el fondo intacto.
    """
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    pixels[mask] = fill
    return Image.fromarray(pixels, "RGB")


def prediction_agreement(
    reference_probs: NDArray[np.float64], other_probs: NDArray[np.float64]
) -> dict[str, float]:
    """Concordancia entre dos conjuntos de probabilidades sobre las mismas imágenes.

    Args:
        reference_probs: Probabilidades de referencia ``(N, C)``.
        other_probs: Probabilidades de la condición comparada ``(N, C)``.

    Returns:
        Fracción de predicciones iguales, diferencia máxima y media de
        probabilidad (valor absoluto, sobre todas las clases).

    Raises:
        ValueError: Si las formas no coinciden o no hay muestras.
    """
    if reference_probs.shape != other_probs.shape or len(reference_probs) == 0:
        raise ValueError("Las probabilidades deben tener la misma forma y no estar vacías")
    delta = np.abs(reference_probs - other_probs)
    return {
        "agreement": float(
            (reference_probs.argmax(axis=1) == other_probs.argmax(axis=1)).mean()
        ),
        "max_delta": float(delta.max()),
        "mean_delta": float(delta.mean()),
    }


def foliar_bbox(
    mask: NDArray[np.bool_], margin_px: int = 0
) -> tuple[int, int, int, int] | None:
    """Caja ``(izquierda, arriba, derecha, abajo)`` que encierra la máscara foliar.

    Args:
        mask: Máscara booleana.
        margin_px: Margen añadido en cada lado, acotado a la imagen.

    Returns:
        La caja, o ``None`` si la máscara está vacía.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if len(rows) == 0:
        return None
    height, width = mask.shape
    return (
        max(0, int(cols[0]) - margin_px),
        max(0, int(rows[0]) - margin_px),
        min(width, int(cols[-1]) + 1 + margin_px),
        min(height, int(rows[-1]) + 1 + margin_px),
    )


def crop_to_foliage(
    image: Image.Image, mask_function: Callable[[Image.Image], NDArray[np.bool_]]
) -> Image.Image:
    """Recorta una imagen a la caja de su lámina foliar (o la devuelve intacta si no hay).

    Args:
        image: Imagen RGB.
        mask_function: Función que segmenta la hoja y devuelve la máscara.

    Returns:
        Imagen recortada.
    """
    box = foliar_bbox(mask_function(image))
    return image if box is None else image.crop(box)


# ---------------------------------------------------------------------------
# Calibración ponderada por clase y umbrales sensibles al coste
# ---------------------------------------------------------------------------
def softmax_temperature(logits: NDArray[np.floating], temperature: float) -> NDArray[np.float64]:
    """Softmax estable con temperatura."""
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    exponentials = np.exp(scaled)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def inverse_frequency_weights(labels: NDArray[np.int64], num_classes: int) -> NDArray[np.float64]:
    """Peso por clase ``N / (K · n_c)``, el mismo criterio que la pérdida de entrenamiento."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    if (counts == 0).any():
        raise ValueError("Alguna clase no tiene muestras")
    return len(labels) / (num_classes * counts)


def weighted_nll(
    logits: NDArray[np.floating],
    labels: NDArray[np.int64],
    temperature: float,
    class_weights: NDArray[np.float64] | None = None,
) -> float:
    """Log-verosimilitud negativa media, opcionalmente ponderada por la clase verdadera."""
    probs = softmax_temperature(logits, temperature)
    picked = np.clip(probs[np.arange(len(labels)), labels], PROBABILITY_FLOOR, None)
    weights = np.ones(len(labels)) if class_weights is None else class_weights[labels]
    return float(-(weights * np.log(picked)).sum() / weights.sum())


def fit_weighted_temperature(
    logits: NDArray[np.floating],
    labels: NDArray[np.int64],
    class_weights: NDArray[np.float64] | None,
    t_min: float,
    t_max: float,
) -> float:
    """Temperatura que minimiza la NLL ponderada por clase, acotada a ``[t_min, t_max]``.

    Con ``class_weights=None`` equivale al escalado de temperatura habitual. La
    ponderación por frecuencia inversa hace que las clases minoritarias pesen
    como las mayoritarias en el ajuste de T.

    Args:
        logits: Logits de validación ``(N, C)``.
        labels: Etiquetas ``(N,)``.
        class_weights: Peso de cada clase, o ``None``.
        t_min: Cota inferior de T.
        t_max: Cota superior de T.

    Returns:
        Temperatura óptima.

    Raises:
        ValueError: Si las cotas no cumplen ``0 < t_min < t_max``.
    """
    if not 0.0 < t_min < t_max:
        raise ValueError(f"Cotas de temperatura inválidas: [{t_min}, {t_max}]")
    result = minimize_scalar(
        lambda log_t: weighted_nll(logits, labels, math.exp(log_t), class_weights),
        bounds=(math.log(t_min), math.log(t_max)),
        method="bounded",
        options={"xatol": 1e-10},
    )
    return float(math.exp(result.x))


def binned_ece(confidence: NDArray[np.float64], correct: NDArray[np.bool_], n_bins: int = ECE_BINS) -> float:
    """ECE con intervalos uniformes ``(a, b]``; ``NaN`` si no hay muestras."""
    if len(confidence) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    index = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)
    error = 0.0
    for bin_index in range(n_bins):
        selected = index == bin_index
        if selected.any():
            error += selected.mean() * abs(
                float(correct[selected].mean()) - float(confidence[selected].mean())
            )
    return float(error)


def per_class_calibration(
    probs: NDArray[np.float64],
    labels: NDArray[np.int64],
    class_names: Sequence[str],
    tau: float,
    n_bins: int = ECE_BINS,
) -> list[dict[str, float | str]]:
    """Calibración y cobertura selectiva desglosadas por clase.

    El ECE y la confianza media se calculan sobre las imágenes **predichas**
    como cada clase (lo que ve quien recibe el diagnóstico). La cobertura y la
    exactitud selectiva se calculan sobre las imágenes **verdaderas** de cada
    clase: de las hojas realmente enfermas, cuántas reciben un diagnóstico (no
    se abstiene el sistema) y en qué fracción de ellas es correcto.

    Args:
        probs: Probabilidades calibradas ``(N, C)``.
        labels: Etiquetas verdaderas ``(N,)``.
        class_names: Nombre de cada clase.
        tau: Umbral de abstención aplicado a la confianza máxima.
        n_bins: Intervalos del ECE.

    Returns:
        Una fila por clase.
    """
    predictions = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    rows: list[dict[str, float | str]] = []
    for index, name in enumerate(class_names):
        predicted = predictions == index
        actual = labels == index
        accepted = actual & (confidence >= tau)
        rows.append(
            {
                "clase": name,
                "n_verdaderas": float(actual.sum()),
                "n_predichas": float(predicted.sum()),
                "ece_predichas": binned_ece(
                    confidence[predicted], (labels[predicted] == index), n_bins
                ),
                "confianza_media_predichas": (
                    float(confidence[predicted].mean()) if predicted.any() else float("nan")
                ),
                "cobertura_selectiva": (
                    float(accepted.sum() / actual.sum()) if actual.any() else float("nan")
                ),
                "exactitud_selectiva": (
                    float((predictions[accepted] == index).mean())
                    if accepted.any()
                    else float("nan")
                ),
            }
        )
    return rows


@dataclass(frozen=True)
class CostModel:
    """Costes de decisión asimétricos para elegir un umbral por clase predicha.

    Attributes:
        error_cost: Matriz ``(C, C)`` con el coste de aceptar la clase predicha
            ``j`` cuando la verdadera es ``i`` (diagonal nula).
        abstention_cost: Coste por clase verdadera de derivar la imagen a un
            técnico en lugar de emitir diagnóstico.
    """

    error_cost: NDArray[np.float64]
    abstention_cost: NDArray[np.float64]


def default_cost_model(class_names: Sequence[str]) -> CostModel:
    """Costes que penalizan más no detectar mildiu u oídio que una falsa alarma.

    Declarar ``sana`` una hoja con mildiu u oídio cuesta 5 (retrasa el
    tratamiento de una enfermedad de propagación rápida); con yesca, 3 (el
    síntoma foliar es tardío y no se trata en hoja); cualquier otra confusión,
    2; una falsa alarma (diagnosticar enfermedad en una hoja sana), 1.
    Derivar a un técnico cuesta 0,5 en toda clase.

    Args:
        class_names: Nombres de clase; deben incluir ``sana``, ``mildiu``,
            ``oidio`` y ``yesca``.

    Returns:
        Modelo de costes.
    """
    names = list(class_names)
    count = len(names)
    errors = np.full((count, count), 2.0)
    np.fill_diagonal(errors, 0.0)
    healthy = names.index("sana")
    errors[:, healthy] = [5.0 if name in ("mildiu", "oidio") else 3.0 for name in names]
    errors[healthy, :] = 1.0
    np.fill_diagonal(errors, 0.0)
    return CostModel(error_cost=errors, abstention_cost=np.full(count, 0.5))


def anomalous_acceptance_cost(cost: CostModel, predicted: int) -> float:
    """Coste esperado de aceptar como ``predicted`` una imagen anómala de clase desconocida.

    La clase verdadera de una imagen anómala o incierta no se conoce, de modo que
    se promedia el coste de error de aceptarla como ``predicted`` sobre las demás
    clases (distintas de ``predicted``).

    Args:
        cost: Modelo de costes.
        predicted: Índice de la clase predicha.

    Returns:
        Coste medio de la aceptación errónea.
    """
    others = [index for index in range(cost.error_cost.shape[0]) if index != predicted]
    return float(cost.error_cost[others, predicted].mean())


def select_class_thresholds(
    probs: NDArray[np.float64],
    labels: NDArray[np.int64],
    cost: CostModel,
    grid: NDArray[np.float64],
    anomaly_prior: float = 0.0,
) -> NDArray[np.float64]:
    """Umbral de confianza por clase predicha que minimiza el coste esperado en validación.

    Para cada clase ``k`` se consideran las imágenes predichas como ``k``: se
    acepta la predicción si su confianza alcanza ``τ_k`` (coste ``error_cost``
    de la clase verdadera frente a ``k``) y en otro caso se deriva (coste de
    abstención de la clase verdadera). Gana el ``τ_k`` de menor coste medio y,
    en empate, el menor.

    La validación solo contiene imágenes del dominio, casi todas con confianza
    próxima a 1: sin más información aceptar es siempre más barato que derivar y
    los umbrales degeneran al borde inferior de la rejilla. ``anomaly_prior`` es
    un *prior* explícito sobre la fracción de imágenes anómalas o inciertas que
    llegarán en producción y que la validación no recoge. Se supone que su
    confianza es uniforme en ``[1/C, 1]``, de modo que aceptarlas con umbral
    ``τ`` ocurre con probabilidad ``(1 − τ) / (1 − 1/C)`` y cuesta
    :func:`anomalous_acceptance_cost`; derivarlas cuesta lo que una abstención.
    Con ``anomaly_prior=0`` se recupera el criterio de validación pura.

    Args:
        probs: Probabilidades calibradas de validación ``(N, C)``.
        labels: Etiquetas verdaderas ``(N,)``.
        cost: Modelo de costes.
        grid: Candidatos de umbral, en orden creciente.
        anomaly_prior: Fracción esperada de imágenes anómalas, en ``[0, 1)``.

    Returns:
        Vector ``(C,)`` de umbrales; ``grid[0]`` para clases sin predicciones.

    Raises:
        ValueError: Si ``anomaly_prior`` está fuera de ``[0, 1)``.
    """
    if not 0.0 <= anomaly_prior < 1.0:
        raise ValueError(f"El prior de anomalía debe estar en [0, 1): {anomaly_prior}")
    predictions = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    num_classes = probs.shape[1]
    thresholds = np.full(num_classes, float(grid[0]))
    for index in range(num_classes):
        selected = predictions == index
        if not selected.any():
            continue
        true = labels[selected]
        accepted_cost = cost.error_cost[true, index]
        abstained_cost = cost.abstention_cost[true]
        anomaly_error = anomalous_acceptance_cost(cost, index)
        anomaly_abstention = float(cost.abstention_cost.mean())
        scores = []
        for tau in grid:
            validated = float(np.where(confidence[selected] >= tau, accepted_cost, abstained_cost).mean())
            accept_probability = float(np.clip((1.0 - tau) / (1.0 - 1.0 / num_classes), 0.0, 1.0))
            anomalous = accept_probability * anomaly_error + (1.0 - accept_probability) * anomaly_abstention
            scores.append((1.0 - anomaly_prior) * validated + anomaly_prior * anomalous)
        thresholds[index] = float(grid[int(np.argmin(scores))])
    return thresholds


def class_threshold_outcome(
    probs: NDArray[np.float64],
    labels: NDArray[np.int64],
    thresholds: NDArray[np.float64],
    cost: CostModel,
) -> dict[str, float]:
    """Resultado de aplicar un umbral por clase predicha: cobertura, errores y coste medio.

    Args:
        probs: Probabilidades calibradas ``(N, C)``.
        labels: Etiquetas verdaderas ``(N,)``.
        thresholds: Umbral de cada clase predicha ``(C,)``.
        cost: Modelo de costes.

    Returns:
        Cobertura, exactitud selectiva y coste medio por imagen.
    """
    predictions = probs.argmax(axis=1)
    accepted = probs.max(axis=1) >= thresholds[predictions]
    per_image = np.where(
        accepted, cost.error_cost[labels, predictions], cost.abstention_cost[labels]
    )
    return {
        "coverage": float(accepted.mean()),
        "selective_accuracy": (
            float((predictions[accepted] == labels[accepted]).mean())
            if accepted.any()
            else float("nan")
        ),
        "mean_cost": float(per_image.mean()),
    }


def false_negative_rate(
    probs: NDArray[np.float64],
    labels: NDArray[np.int64],
    thresholds: NDArray[np.float64],
    healthy_index: int,
) -> float:
    """Fracción de hojas enfermas aceptadas como sanas, sobre todas las enfermas.

    Args:
        probs: Probabilidades calibradas ``(N, C)``.
        labels: Etiquetas verdaderas ``(N,)``.
        thresholds: Umbral de cada clase predicha ``(C,)``.
        healthy_index: Índice de la clase ``sana``.

    Returns:
        Tasa de falsos negativos, o ``NaN`` si no hay hojas enfermas.
    """
    predictions = probs.argmax(axis=1)
    accepted = probs.max(axis=1) >= thresholds[predictions]
    diseased = labels != healthy_index
    if not diseased.any():
        return float("nan")
    return float((diseased & accepted & (predictions == healthy_index)).sum() / diseased.sum())
