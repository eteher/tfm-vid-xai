"""Desacoplamiento entre fuente y clase: resolución efectiva y fondo no foliar.

``esca_alessandrini`` aporta fotografías de 1280×720 a 1920×1080 px, mientras
que ``ngld`` ya viene a 256×256 px. Reducir ambas a 224 px deja huellas de
remuestreo muy distintas (256→224 frente a 1920→224) y fondos de laboratorio o
de campo distintos, dos atajos que permiten acertar sin mirar la lesión. Este
módulo ofrece dos transformaciones deterministas que mitigan ambos:

* :func:`equalize_effective_resolution` lleva toda imagen de más de 256 px de
  lado corto a 256×256 antes de la reducción canónica a 224×224.
* :func:`equalize_and_letterbox` hace lo mismo conservando la proporción: el
  lado largo se lleva a 256 px y el resto se rellena con gris neutro hasta un
  cuadrado 1:1, de modo que una fotografía 16:9 no se aplasta antes de
  reducirla a 224×224.
* :func:`suppress_background_exg` sustituye el fondo no foliar, segmentado con
  el índice de verdor en exceso (ExG) y el umbral de Otsu, por un color neutro.

El módulo no importa nada del paquete ``src``: el cuaderno de Colab, que es
autocontenido, incrusta su código tal cual, de modo que el entrenamiento y la
inferencia local aplican exactamente el mismo preprocesado.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

_DECONFOUNDING_LOG: Final[logging.Logger] = logging.getLogger("tfm.deconfounding")

RGB_CHANNELS: Final[int] = 3
UINT8_MAX: Final[int] = 255
OTSU_LEVELS: Final[int] = 256
CHROMA_EPSILON: Final[float] = 1e-6
NEUTRAL_GRAY_LEVEL: Final[int] = 128


@dataclass(frozen=True)
class DeconfoundingSettings:
    """Parámetros de la segmentación foliar y de la sustitución del fondo.

    Attributes:
        equalized_side_px: Lado (px) de la imagen tras igualar la resolución
            efectiva; también es la resolución de trabajo de la segmentación.
        min_exg: ExG cromático mínimo para considerar verde un píxel. Evita que
            Otsu declare «hoja» a una escena sin vegetación.
        opening_radius_px: Radio de la apertura morfológica (quita motas).
        closing_radius_px: Radio del cierre morfológico (une la lámina con sus
            lesiones necróticas, que tienen poco verdor).
        dilation_radius_px: Dilatación final, para no recortar el borde de la hoja.
        feather_sigma_px: Desviación típica del suavizado del borde de la máscara.
        min_mask_fraction: Fracción foliar por debajo de la cual se considera
            fallida la segmentación y la imagen se deja intacta.
        train_gray_range: Intervalo de grises neutros (incluye casi blanco)
            que se sortea como fondo durante el entrenamiento.
        train_blur_probability: Probabilidad de mezclar el fondo con el original
            desenfocado durante el entrenamiento.
        train_blur_mix: Proporción de fondo original desenfocado en esa mezcla.
        blur_sigma_px: Desviación típica del desenfoque gaussiano del fondo.
    """

    equalized_side_px: int = 256
    min_exg: float = 0.02
    opening_radius_px: int = 2
    closing_radius_px: int = 7
    dilation_radius_px: int = 2
    feather_sigma_px: float = 1.5
    min_mask_fraction: float = 0.05
    train_gray_range: tuple[int, int] = (96, 255)
    train_blur_probability: float = 0.3
    train_blur_mix: float = 0.5
    blur_sigma_px: float = 8.0


DECONFOUNDING_SETTINGS: Final[DeconfoundingSettings] = DeconfoundingSettings()


@dataclass(frozen=True)
class BackgroundFill:
    """Relleno del fondo no foliar.

    Attributes:
        color: Color RGB neutro de relleno.
        blur_mix: Proporción (0 a 1) del fondo original desenfocado que se
            mezcla con el color; 0 produce un fondo plano.
    """

    color: tuple[int, int, int] = (NEUTRAL_GRAY_LEVEL,) * RGB_CHANNELS
    blur_mix: float = 0.0


NEUTRAL_FILL: Final[BackgroundFill] = BackgroundFill()


@dataclass(frozen=True)
class FoliarSegmentation:
    """Resultado de segmentar la lámina foliar de una imagen.

    Attributes:
        mask: Máscara booleana ``(alto, ancho)``; ``True`` es lámina foliar.
        fraction: Fracción de píxeles foliares.
        applied: ``False`` si la fracción es demasiado baja y la segmentación
            se descarta (la imagen no debe modificarse).
    """

    mask: NDArray[np.bool_]
    fraction: float
    applied: bool


@dataclass(frozen=True)
class DeconfoundingFlags:
    """Preprocesado activo de un modelo, tal y como se registra en sus metadatos.

    Attributes:
        equalize_resolution: Igualar la resolución efectiva a ``equalized_side_px``.
        suppress_background: Neutralizar el fondo no foliar de forma determinista.
        equalized_side_px: Lado de la igualación de resolución.
        letterbox_square: Igualar la resolución conservando la proporción y
            rellenar a un cuadrado 1:1 con gris neutro (preprocesado isótropo);
            tiene precedencia sobre ``equalize_resolution``.
    """

    equalize_resolution: bool = False
    suppress_background: bool = False
    equalized_side_px: int = DECONFOUNDING_SETTINGS.equalized_side_px
    letterbox_square: bool = False

    @classmethod
    def from_metadata(cls, metadata: dict[str, Any] | None) -> DeconfoundingFlags:
        """Reconstruye las banderas a partir del bloque ``preprocessing`` del JSON.

        Args:
            metadata: Bloque ``preprocessing`` de ``metadatos_modelo.json``; si
                es ``None`` o está vacío se aplican los valores por defecto de
                cada campo opcional (ninguna transformación adicional).

        Returns:
            Banderas de preprocesado.
        """
        if not metadata:
            return cls()
        return cls(
            equalize_resolution=bool(metadata.get("equalize_resolution", False)),
            suppress_background=bool(metadata.get("suppress_background", False)),
            equalized_side_px=int(
                metadata.get("equalized_side_px", DECONFOUNDING_SETTINGS.equalized_side_px)
            ),
            letterbox_square=bool(metadata.get("letterbox_square", False)),
        )

    def to_metadata(self) -> dict[str, Any]:
        """Serializa las banderas para ``metadatos_modelo.json``."""
        return {
            "equalize_resolution": self.equalize_resolution,
            "suppress_background": self.suppress_background,
            "equalized_side_px": self.equalized_side_px,
            "letterbox_square": self.letterbox_square,
        }


def equalize_effective_resolution(
    image: Image.Image, side_px: int = DECONFOUNDING_SETTINGS.equalized_side_px
) -> Image.Image:
    """Reduce a ``side_px``×``side_px`` las imágenes de mayor resolución efectiva.

    Una imagen cuyo lado corto supera ``side_px`` se reduce con interpolación
    bicúbica (sin recorte, igual que la reducción canónica a 224 px). Las que ya
    tienen ``side_px`` o menos se devuelven sin tocar, de modo que ``ngld``
    (256×256) y ``esca_alessandrini`` (1920×1080) llegan al remuestreo final a
    224 px con la misma huella de frecuencias.

    Args:
        image: Imagen de entrada.
        side_px: Lado de destino.

    Returns:
        Imagen RGB, nueva o convertida; nunca la misma instancia modificada.
    """
    rgb = image.convert("RGB")
    if min(rgb.size) > side_px:
        return rgb.resize((side_px, side_px), Image.Resampling.BICUBIC)
    return rgb.copy()


def letterbox_content_box(
    size: tuple[int, int], side_px: int = DECONFOUNDING_SETTINGS.equalized_side_px
) -> tuple[int, int, int, int]:
    """Caja ``(izquierda, arriba, derecha, abajo)`` que ocupa la imagen dentro del lienzo 1:1.

    Es la geometría que usa :func:`equalize_and_letterbox`; fuera de esa caja solo
    hay relleno neutro, de modo que las métricas espaciales (por ejemplo, la
    activación del fondo) pueden excluirlo.

    Args:
        size: Tamaño ``(ancho, alto)`` de la imagen original.
        side_px: Lado del lienzo cuadrado.

    Returns:
        Caja de contenido en coordenadas del lienzo de ``side_px``.
    """
    width, height = size
    longest = max(width, height)
    if longest > side_px:
        scale = side_px / longest
        width, height = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (side_px - width) // 2, (side_px - height) // 2
    return left, top, left + width, top + height


def equalize_and_letterbox(
    image: Image.Image,
    side_px: int = DECONFOUNDING_SETTINGS.equalized_side_px,
    fill: tuple[int, int, int] = (NEUTRAL_GRAY_LEVEL,) * RGB_CHANNELS,
) -> Image.Image:
    """Iguala la resolución efectiva conservando la proporción y rellena a 1:1.

    Si el lado largo supera ``side_px`` se reduce con interpolación bicúbica
    hasta ``side_px`` manteniendo la proporción; las imágenes menores no se
    amplían (ampliar fabricaría una resolución efectiva que no existe). El
    resultado se centra sobre un lienzo cuadrado ``side_px``×``side_px`` de gris
    neutro. Es determinista e idempotente para una imagen ya cuadrada de
    ``side_px``, como las de ``ngld``; las de ``esca_alessandrini`` (16:9) dejan
    de aplastarse y conservan la geometría de las lesiones.

    Args:
        image: Imagen de entrada.
        side_px: Lado del lienzo cuadrado de salida.
        fill: Color RGB de relleno.

    Returns:
        Imagen RGB ``side_px``×``side_px``.
    """
    rgb = image.convert("RGB")
    left, top, right, bottom = letterbox_content_box(rgb.size, side_px)
    content_size = (right - left, bottom - top)
    if content_size != rgb.size:
        rgb = rgb.resize(content_size, Image.Resampling.BICUBIC)
    if content_size == (side_px, side_px):
        return rgb.copy()
    canvas = Image.new("RGB", (side_px, side_px), fill)
    canvas.paste(rgb, (left, top))
    return canvas


def excess_green(rgb: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Índice de verdor en exceso con coordenadas cromáticas: ``ExG = 2g − r − b``.

    Normalizar por la suma ``R + G + B`` hace el índice robusto a la iluminación.

    Args:
        rgb: Imagen ``(alto, ancho, 3)`` en ``uint8``.

    Returns:
        ExG por píxel, en ``[-1, 2]``.
    """
    channels = rgb.astype(np.float64)
    total = channels.sum(axis=-1) + CHROMA_EPSILON
    red, green, blue = (channels[..., index] / total for index in range(RGB_CHANNELS))
    return 2.0 * green - red - blue


def otsu_threshold(values: NDArray[np.uint8]) -> int:
    """Umbral de Otsu de una imagen de 8 bits."""
    histogram = np.bincount(values.reshape(-1), minlength=OTSU_LEVELS).astype(np.float64)
    levels = np.arange(OTSU_LEVELS, dtype=np.float64)
    weight_low = np.cumsum(histogram)
    weight_high = histogram.sum() - weight_low
    sum_low = np.cumsum(histogram * levels)
    valid = (weight_low > 0) & (weight_high > 0)
    mean_low = np.divide(sum_low, weight_low, out=np.zeros(OTSU_LEVELS), where=valid)
    mean_high = np.divide(
        (histogram * levels).sum() - sum_low,
        weight_high,
        out=np.zeros(OTSU_LEVELS),
        where=valid,
    )
    between = np.where(valid, weight_low * weight_high * (mean_low - mean_high) ** 2, -1.0)
    return int(np.argmax(between))


def _disk(radius_px: int) -> NDArray[np.bool_]:
    """Elemento estructurante circular de radio ``radius_px``."""
    offsets = np.arange(-radius_px, radius_px + 1)
    return offsets[:, None] ** 2 + offsets[None, :] ** 2 <= radius_px**2


def _largest_component(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Conserva solo la mayor componente conexa de una máscara."""
    labels, count = ndimage.label(mask)
    if count <= 1:
        return mask
    sizes = np.bincount(labels.reshape(-1))[1:]
    return labels == (int(np.argmax(sizes)) + 1)


def segment_foliage(
    image: Image.Image,
    settings: DeconfoundingSettings = DECONFOUNDING_SETTINGS,
    fill_internal_holes: bool = False,
) -> FoliarSegmentation:
    """Segmenta la lámina foliar con ExG, Otsu y limpieza morfológica.

    El umbral de Otsu se calcula sobre el ExG reescalado a 8 bits y se exige
    además un verdor absoluto mínimo. Después se aplican apertura, cierre
    (que reincorpora las lesiones necróticas internas, poco verdes), relleno de
    huecos, la mayor componente conexa y una dilatación leve. Si la fracción
    resultante es muy baja la segmentación se marca como no aplicable.

    El relleno de huecos ya se aplica antes de elegir la mayor componente; con
    ``fill_internal_holes`` se repite además tras la dilatación final. Así se
    conservan como tejido foliar las manchas necróticas interiores que
    comunicaban con el exterior por una fisura que la dilatación cierra y que,
    sin esta pasada, quedarían como un bolsillo de fondo dentro de la hoja. Con
    ``False`` (valor por defecto) solo se rellenan los huecos previos a la
    selección de la mayor componente.

    Args:
        image: Imagen de la que se segmenta la hoja; los radios morfológicos
            están dados para la resolución de trabajo (256 px).
        settings: Parámetros de la segmentación.
        fill_internal_holes: Rellenar de nuevo los huecos tras la dilatación.

    Returns:
        Máscara foliar, su fracción y si debe aplicarse.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    exg = excess_green(rgb)
    span = float(exg.max() - exg.min())
    scaled = ((exg - exg.min()) / (span if span > 0.0 else 1.0) * UINT8_MAX).astype(np.uint8)
    mask = (scaled > otsu_threshold(scaled)) & (exg > settings.min_exg)
    mask = ndimage.binary_opening(mask, structure=_disk(settings.opening_radius_px))
    mask = ndimage.binary_closing(mask, structure=_disk(settings.closing_radius_px))
    mask = ndimage.binary_fill_holes(mask)
    mask = _largest_component(mask)
    mask = ndimage.binary_dilation(mask, structure=_disk(settings.dilation_radius_px))
    if fill_internal_holes:
        mask = ndimage.binary_fill_holes(mask)
    fraction = float(mask.mean())
    applied = fraction >= settings.min_mask_fraction
    if not applied:
        _DECONFOUNDING_LOG.debug(
            "Fracción foliar %.3f inferior al mínimo %.3f: no se neutraliza el fondo",
            fraction,
            settings.min_mask_fraction,
        )
    return FoliarSegmentation(mask=mask, fraction=fraction, applied=applied)


def foliar_fraction_exg(
    image: Image.Image, settings: DeconfoundingSettings = DECONFOUNDING_SETTINGS
) -> float:
    """Fracción de lámina foliar de una imagen, medida a la resolución de trabajo.

    Se reduce siempre a ``equalized_side_px`` para que la medida sea comparable
    entre fotografías de móvil y datos públicos de 256 px.

    Args:
        image: Imagen de cualquier tamaño.
        settings: Parámetros de la segmentación.

    Returns:
        Fracción de píxeles foliares en ``[0, 1]``.
    """
    side = settings.equalized_side_px
    working = image.convert("RGB").resize((side, side), Image.Resampling.BICUBIC)
    return segment_foliage(working, settings).fraction


def sample_background_fill(
    rng: random.Random, settings: DeconfoundingSettings = DECONFOUNDING_SETTINGS
) -> BackgroundFill:
    """Sortea el fondo de una imagen de entrenamiento.

    Args:
        rng: Generador sembrado (en el cuaderno, uno por proceso de carga).
        settings: Intervalo de grises y probabilidad de mezcla desenfocada.

    Returns:
        Relleno con un gris neutro (o casi blanco) y, a veces, una mezcla
        suave con el fondo original desenfocado.
    """
    low, high = settings.train_gray_range
    level = rng.randint(low, high)
    mixed = rng.random() < settings.train_blur_probability
    return BackgroundFill(
        color=(level,) * RGB_CHANNELS,
        blur_mix=settings.train_blur_mix if mixed else 0.0,
    )


def suppress_background_exg(
    image: Image.Image,
    fill: BackgroundFill = NEUTRAL_FILL,
    segmentation: FoliarSegmentation | None = None,
    settings: DeconfoundingSettings = DECONFOUNDING_SETTINGS,
    fill_internal_holes: bool = False,
) -> Image.Image:
    """Sustituye el fondo no foliar por un color neutro, conservando la hoja.

    Con ``fill=NEUTRAL_FILL`` el resultado es determinista y es el que se aplica
    en validación, test e inferencia. En entrenamiento se pasa un relleno
    sorteado con :func:`sample_background_fill`. Si la segmentación falla (muy
    poca lámina foliar) la imagen se devuelve intacta: es preferible conservar
    la escena a borrar la hoja.

    Args:
        image: Imagen a procesar.
        fill: Color de relleno y mezcla con el fondo desenfocado.
        segmentation: Segmentación ya calculada de esa misma imagen (útil para
            reutilizarla en cada época); si es ``None`` se calcula.
        settings: Parámetros de segmentación y suavizado.
        fill_internal_holes: Se pasa a :func:`segment_foliage` cuando la
            segmentación no se facilita ya calculada.

    Returns:
        Imagen RGB del mismo tamaño con el fondo neutralizado.
    """
    rgb_image = image.convert("RGB")
    result = segmentation or segment_foliage(rgb_image, settings, fill_internal_holes)
    if not result.applied:
        return rgb_image
    mask = result.mask
    if mask.shape != (rgb_image.height, rgb_image.width):
        resized = Image.fromarray(mask.astype(np.uint8) * UINT8_MAX).resize(
            rgb_image.size, Image.Resampling.NEAREST
        )
        mask = np.asarray(resized) > 0
    alpha = ndimage.gaussian_filter(mask.astype(np.float32), sigma=settings.feather_sigma_px)
    pixels = np.asarray(rgb_image, dtype=np.float32)
    background = np.broadcast_to(np.asarray(fill.color, dtype=np.float32), pixels.shape)
    if fill.blur_mix > 0.0:
        blurred = ndimage.gaussian_filter(
            pixels, sigma=(settings.blur_sigma_px, settings.blur_sigma_px, 0.0)
        )
        background = (1.0 - fill.blur_mix) * background + fill.blur_mix * blurred
    composite = alpha[..., None] * pixels + (1.0 - alpha[..., None]) * background
    return Image.fromarray(np.clip(np.rint(composite), 0, UINT8_MAX).astype(np.uint8), "RGB")


def prepare_model_input(
    image: Image.Image,
    flags: DeconfoundingFlags,
    input_side_px: int,
    settings: DeconfoundingSettings = DECONFOUNDING_SETTINGS,
) -> Image.Image:
    """Preprocesado determinista previo a la normalización del modelo.

    Es el único camino de preprocesado de validación, test e inferencia: primero
    la igualación de resolución (isótropa con relleno 1:1 si ``letterbox_square``,
    o la reducción directa a cuadrado), después la neutralización del fondo (todo
    opcional) y por último la reducción canónica bicúbica a la entrada del
    modelo. Sin banderas activas equivale a ``convert("RGB").resize(...)``.

    Args:
        image: Imagen original orientada.
        flags: Transformaciones activas del modelo.
        input_side_px: Lado de la entrada del modelo (224).
        settings: Parámetros de las transformaciones.

    Returns:
        Imagen RGB ``input_side_px``×``input_side_px``.
    """
    processed = image.convert("RGB")
    if flags.letterbox_square:
        processed = equalize_and_letterbox(processed, flags.equalized_side_px)
    elif flags.equalize_resolution:
        processed = equalize_effective_resolution(processed, flags.equalized_side_px)
    if flags.suppress_background:
        processed = suppress_background_exg(processed, NEUTRAL_FILL, settings=settings)
    return processed.resize((input_side_px, input_side_px), Image.Resampling.BICUBIC)
