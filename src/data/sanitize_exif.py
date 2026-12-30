"""Saneado de metadatos EXIF/GPS de las fotografías de campo.

Las fotografías de teléfono pueden incrustar coordenadas GPS y datos del
dispositivo, lo que obliga a eliminarlos por privacidad (RGPD). El módulo
elige la vía menos destructiva posible para cada fichero:

* **JPEG sin rotación EXIF pendiente:** se filtran los segmentos del
  contenedor a nivel de bytes. Los datos de imagen codificados no se tocan,
  de modo que los píxeles decodificados son idénticos a los originales.
* **JPEG con orientación EXIF distinta de 1:** la orientación vive en los
  metadatos que hay que borrar; si solo se eliminase, la foto aparecería girada.
  Se aplica antes la rotación a los píxeles y se recodifica con calidad alta
  y submuestreo 4:4:4, comprobando un PSNR mínimo antes de escribir.
* **PNG:** se filtran los bloques auxiliares a nivel de bytes.

La escritura es atómica (fichero temporal más ``os.replace``), de modo que un
fallo nunca deja un fichero a medias.
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import struct
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

from src.config import PATHS, SANITIZE_SETTINGS, SanitizeSettings
from src.data.image_validation import (
    ImageIntegrityError,
    list_image_files,
    validate_image,
)
from src.data.manifest import build_manifest, write_manifest
from src.logging_utils import configure_logging

logger = logging.getLogger(__name__)

JPEG_SOI: Final[bytes] = b"\xff\xd8"
JPEG_EOI: Final[int] = 0xD9
JPEG_SOS: Final[int] = 0xDA
JPEG_APP0: Final[int] = 0xE0
JPEG_APP2: Final[int] = 0xE2
JPEG_APP14: Final[int] = 0xEE
JPEG_COM: Final[int] = 0xFE
JPEG_STANDALONE_MARKERS: Final[frozenset[int]] = frozenset({0x01, *range(0xD0, 0xD9)})
JPEG_RESTART_MARKERS: Final[frozenset[int]] = frozenset(range(0xD0, 0xD8))
JFIF_SIGNATURE: Final[bytes] = b"JFIF\x00"
ICC_SIGNATURE: Final[bytes] = b"ICC_PROFILE\x00"
ADOBE_SIGNATURE: Final[bytes] = b"Adobe"
PNG_SIGNATURE: Final[bytes] = b"\x89PNG\r\n\x1a\n"
PNG_AUXILIARY_METADATA_CHUNKS: Final[frozenset[bytes]] = frozenset(
    {b"eXIf", b"tEXt", b"zTXt", b"iTXt", b"tIME"}
)
EXIF_ORIENTATION_TAG: Final[int] = 274
EXIF_GPS_IFD_TAG: Final[int] = 0x8825
EXIF_NORMAL_ORIENTATION: Final[int] = 1
MAX_PIXEL_VALUE: Final[float] = 255.0
TEMP_SUFFIX: Final[str] = ".saneando"


@dataclass(frozen=True)
class SanitizeResult:
    """Resultado del saneado de un fichero.

    Attributes:
        path: Fichero procesado.
        action: ``"sin_cambios"``, ``"filtrado_sin_perdida"`` o ``"recodificado"``.
        bytes_before: Tamaño previo en bytes.
        bytes_after: Tamaño posterior en bytes.
    """

    path: Path
    action: str
    bytes_before: int
    bytes_after: int


# ---------------------------------------------------------------------------
# Análisis del contenedor JPEG
# ---------------------------------------------------------------------------
def _iter_jpeg_segments(data: bytes) -> Iterator[tuple[int, int, int]]:
    """Recorre los segmentos de cabecera de un JPEG hasta el primer ``SOS``.

    Args:
        data: Contenido completo del fichero JPEG.

    Yields:
        Tuplas ``(marcador, inicio, fin)`` donde ``inicio`` apunta al byte
        ``0xFF`` del marcador y ``fin`` es el primer byte posterior al segmento.
        El segmento ``SOS`` se emite con ``fin`` igual al inicio de los datos
        entrópicos.

    Raises:
        ImageIntegrityError: Si la estructura del JPEG es inválida.
    """
    if not data.startswith(JPEG_SOI):
        raise ImageIntegrityError("El fichero no empieza con la marca SOI de JPEG")
    yield 0xD8, 0, 2
    pos = 2
    while pos < len(data):
        if data[pos] != 0xFF:
            raise ImageIntegrityError(
                f"Marcador JPEG inválido en el desplazamiento {pos}"
            )
        while pos < len(data) and data[pos] == 0xFF:
            pos += 1
        start = pos - 1
        marker = data[pos]
        pos += 1
        if marker in JPEG_STANDALONE_MARKERS or marker == JPEG_EOI:
            yield marker, start, pos
            if marker == JPEG_EOI:
                return
            continue
        (length,) = struct.unpack(">H", data[pos : pos + 2])
        end = pos + length
        if end > len(data):
            raise ImageIntegrityError("Segmento JPEG truncado")
        if marker == JPEG_SOS:
            yield marker, start, end
            return
        yield marker, start, end
        pos = end
    raise ImageIntegrityError("El JPEG termina antes de los datos de imagen")


def _find_jpeg_image_end(data: bytes, scan_start: int) -> int:
    """Localiza el final (tras ``EOI``) de la primera imagen de un JPEG.

    Los ficheros MPO concatenan imágenes adicionales (mapas de profundidad o
    de ganancia) con sus propios metadatos; deben descartarse.

    Args:
        data: Contenido completo del fichero.
        scan_start: Inicio de los datos entrópicos del primer ``SOS``.

    Returns:
        Posición del primer byte posterior al ``EOI`` de la imagen principal.

    Raises:
        ImageIntegrityError: Si no se encuentra el ``EOI``.
    """
    pos = scan_start
    while True:
        pos = data.find(b"\xff", pos)
        if pos == -1 or pos + 1 >= len(data):
            raise ImageIntegrityError("No se encontró el marcador EOI del JPEG")
        marker = data[pos + 1]
        if marker == JPEG_EOI:
            return pos + 2
        pos += 2


def _is_preserved_jpeg_segment(marker: int, payload: bytes) -> bool:
    """Indica si un segmento JPEG debe conservarse al sanear.

    Se conservan los segmentos estructurales, el JFIF básico, el perfil de
    color ICC y el segmento Adobe (transformación de color); se descartan
    EXIF/XMP (``APP1``), IPTC (``APP13``), MPF, miniaturas JFXX y comentarios.
    """
    if marker == JPEG_APP0:
        return payload.startswith(JFIF_SIGNATURE)
    if marker == JPEG_APP2:
        return payload.startswith(ICC_SIGNATURE)
    if marker == JPEG_APP14:
        return payload.startswith(ADOBE_SIGNATURE)
    return not (0xE1 <= marker <= 0xEF or marker == JPEG_COM)


def strip_jpeg_metadata(data: bytes) -> bytes:
    """Elimina los segmentos de metadatos de un JPEG sin recodificar la imagen.

    Args:
        data: Contenido completo de un fichero JPEG (o MPO).

    Returns:
        Bytes del JPEG de la imagen principal sin EXIF, XMP, IPTC ni comentarios.

    Raises:
        ImageIntegrityError: Si el JPEG está malformado.
    """
    output = bytearray()
    scan_start = 0
    for marker, start, end in _iter_jpeg_segments(data):
        payload = data[start + 4 : end] if end - start > 4 else b""
        if marker == JPEG_SOS:
            output += data[start:end]
            scan_start = end
            break
        if marker == 0xD8 or _is_preserved_jpeg_segment(marker, payload):
            output += data[start:end]
    image_end = _find_jpeg_image_end(data, scan_start)
    output += data[scan_start:image_end]
    return bytes(output)


def list_jpeg_metadata_segments(data: bytes) -> list[str]:
    """Enumera los segmentos de metadatos presentes en un JPEG.

    Args:
        data: Contenido completo de un fichero JPEG.

    Returns:
        Nombres legibles de los segmentos no permitidos tras el saneado.
    """
    found: list[str] = []
    for marker, start, end in _iter_jpeg_segments(data):
        payload = data[start + 4 : end] if end - start > 4 else b""
        if marker not in (0xD8, JPEG_SOS) and not _is_preserved_jpeg_segment(
            marker, payload
        ):
            found.append(f"segmento_jpeg_0x{marker:02X}")
    return found


# ---------------------------------------------------------------------------
# Análisis del contenedor PNG
# ---------------------------------------------------------------------------
def _iter_png_chunks(data: bytes) -> Iterator[tuple[bytes, int, int]]:
    """Recorre los bloques de un PNG.

    Yields:
        Tuplas ``(tipo, inicio, fin)`` del bloque completo (longitud, tipo,
        datos y CRC).

    Raises:
        ImageIntegrityError: Si la firma o la estructura son inválidas.
    """
    if not data.startswith(PNG_SIGNATURE):
        raise ImageIntegrityError("El fichero no tiene la firma de PNG")
    pos = len(PNG_SIGNATURE)
    while pos + 8 <= len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        chunk_type = data[pos + 4 : pos + 8]
        end = pos + 12 + length
        if end > len(data):
            raise ImageIntegrityError("Bloque PNG truncado")
        yield chunk_type, pos, end
        pos = end
        if chunk_type == b"IEND":
            return


def strip_png_metadata(data: bytes, settings: SanitizeSettings) -> bytes:
    """Elimina los bloques auxiliares de un PNG sin tocar los píxeles.

    Args:
        data: Contenido completo del fichero PNG.
        settings: Parámetros con la lista blanca de bloques a conservar.

    Returns:
        Bytes del PNG con solo los bloques permitidos.
    """
    output = bytearray(PNG_SIGNATURE)
    for chunk_type, start, end in _iter_png_chunks(data):
        if chunk_type in settings.preserved_png_chunks:
            output += data[start:end]
    return bytes(output)


# ---------------------------------------------------------------------------
# Validación e inspección
# ---------------------------------------------------------------------------
def read_exif_orientation(path: Path) -> int:
    """Lee la orientación EXIF declarada (1 si no existe).

    Args:
        path: Fichero de imagen.

    Returns:
        Valor de la etiqueta de orientación EXIF.
    """
    with Image.open(path) as image:
        return int(image.getexif().get(EXIF_ORIENTATION_TAG, EXIF_NORMAL_ORIENTATION))


def find_residual_metadata(path: Path) -> list[str]:
    """Busca metadatos EXIF/GPS (y afines) que persistan en un fichero.

    Args:
        path: Fichero de imagen.

    Returns:
        Descripciones de los metadatos hallados; lista vacía si está limpio.
    """
    data = path.read_bytes()
    residual: list[str] = []
    if data.startswith(JPEG_SOI):
        residual.extend(list_jpeg_metadata_segments(data))
    else:
        residual.extend(
            f"bloque_png_{chunk_type.decode('ascii')}"
            for chunk_type, _, _ in _iter_png_chunks(data)
            if chunk_type in PNG_AUXILIARY_METADATA_CHUNKS
        )
    with Image.open(path) as image:
        exif = image.getexif()
        residual.extend(f"etiqueta_exif_{tag}" for tag in exif)
        if exif.get_ifd(EXIF_GPS_IFD_TAG):
            residual.append("ifd_gps")
    return residual


def _decode_pixels(data: bytes) -> NDArray[np.uint8]:
    """Decodifica bytes de imagen a una matriz RGB(A) ``uint8``."""
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return np.asarray(image, dtype=np.uint8)


def _compute_psnr(reference: NDArray[np.uint8], candidate: NDArray[np.uint8]) -> float:
    """Calcula el PSNR en dB entre dos matrices de igual forma."""
    mse = float(
        np.mean((reference.astype(np.float64) - candidate.astype(np.float64)) ** 2)
    )
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10(MAX_PIXEL_VALUE**2 / mse))


def _reencode_oriented_jpeg(path: Path, settings: SanitizeSettings) -> bytes:
    """Aplica la orientación EXIF a los píxeles y recodifica sin metadatos.

    Args:
        path: JPEG con orientación EXIF distinta de 1.
        settings: Calidad, submuestreo y PSNR mínimo.

    Returns:
        Bytes del JPEG recodificado.

    Raises:
        ImageIntegrityError: Si la degradación supera el umbral de PSNR.
    """
    with Image.open(path) as image:
        icc_profile = image.info.get("icc_profile")
        dpi = image.info.get("dpi")
        oriented = ImageOps.exif_transpose(image).convert("RGB")
    expected = np.asarray(oriented, dtype=np.uint8)
    buffer = io.BytesIO()
    save_kwargs: dict[str, object] = {
        "format": "JPEG",
        "quality": settings.jpeg_quality,
        "subsampling": settings.jpeg_subsampling,
        "optimize": True,
    }
    if icc_profile:
        save_kwargs["icc_profile"] = icc_profile
    if dpi:
        save_kwargs["dpi"] = dpi
    oriented.save(buffer, **save_kwargs)
    encoded = buffer.getvalue()
    psnr = _compute_psnr(expected, _decode_pixels(encoded))
    if psnr < settings.min_psnr_db:
        raise ImageIntegrityError(
            f"PSNR {psnr:.1f} dB inferior al mínimo {settings.min_psnr_db:.1f} dB "
            f"en {path}"
        )
    logger.info(
        "Rotación EXIF aplicada a los píxeles y recodificado | fichero=%s | psnr_db=%.1f",
        path.name,
        psnr,
    )
    return encoded


def _write_atomically(path: Path, content: bytes) -> None:
    """Sustituye un fichero de forma atómica mediante un temporal contiguo."""
    temp_path = path.with_name(path.name + TEMP_SUFFIX)
    try:
        temp_path.write_bytes(content)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def sanitize_file(path: Path, settings: SanitizeSettings) -> SanitizeResult:
    """Elimina todos los metadatos de un fichero en el sitio.

    Args:
        path: Imagen JPEG o PNG.
        settings: Parámetros de saneado.

    Returns:
        Resumen de la acción realizada.

    Raises:
        ImageIntegrityError: Si el fichero no es válido, cambia visualmente o
            conserva metadatos tras el proceso (el original queda intacto).
    """
    original = path.read_bytes()
    validate_image(path)
    if not find_residual_metadata(path):
        logger.debug("Sin metadatos que eliminar | fichero=%s", path.name)
        return SanitizeResult(path, "sin_cambios", len(original), len(original))

    if original.startswith(JPEG_SOI):
        if read_exif_orientation(path) != EXIF_NORMAL_ORIENTATION:
            cleaned = _reencode_oriented_jpeg(path, settings)
            action = "recodificado"
        else:
            cleaned = strip_jpeg_metadata(original)
            action = "filtrado_sin_perdida"
    else:
        cleaned = strip_png_metadata(original, settings)
        action = "filtrado_sin_perdida"

    if action == "filtrado_sin_perdida" and not np.array_equal(
        _decode_pixels(original), _decode_pixels(cleaned)
    ):
        raise ImageIntegrityError(f"El filtrado alteró los píxeles de {path}")

    _write_atomically(path, cleaned)
    leftovers = find_residual_metadata(path)
    if leftovers:
        raise ImageIntegrityError(f"Persisten metadatos en {path}: {leftovers}")
    validate_image(path)
    logger.info(
        "Metadatos eliminados | fichero=%s | accion=%s | bytes=%d->%d",
        path.name,
        action,
        len(original),
        len(cleaned),
    )
    return SanitizeResult(path, action, len(original), len(cleaned))


def sanitize_directory(root: Path, settings: SanitizeSettings) -> list[SanitizeResult]:
    """Sanea todas las imágenes de un directorio, en el sitio.

    Args:
        root: Directorio raíz del conjunto de datos.
        settings: Parámetros de saneado.

    Returns:
        Un resultado por fichero procesado.

    Raises:
        ImageIntegrityError: Si el directorio no contiene imágenes.
    """
    files = list_image_files(root)
    if not files:
        raise ImageIntegrityError(f"No se encontraron imágenes en {root}")
    logger.info("Iniciando saneado | directorio=%s | ficheros=%d", root, len(files))
    return [sanitize_file(path, settings) for path in files]


def build_argument_parser() -> argparse.ArgumentParser:
    """Construye el analizador de argumentos de la línea de órdenes."""
    parser = argparse.ArgumentParser(
        description=(
            "Elimina los metadatos EXIF/GPS de las fotografías de campo en el "
            "sitio, valida su integridad y genera manifiesto.csv."
        )
    )
    parser.add_argument(
        "--directorio",
        type=Path,
        default=PATHS.field_data_dir,
        help="Directorio del conjunto de datos (por defecto, datos/campo_espana_2026).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada: sanea el directorio y regenera el manifiesto.

    Args:
        argv: Argumentos de la línea de órdenes; ``None`` usa ``sys.argv``.

    Returns:
        Código de salida del proceso (0 si todo fue correcto).
    """
    configure_logging()
    args = build_argument_parser().parse_args(argv)
    directory: Path = args.directorio
    try:
        results = sanitize_directory(directory, SANITIZE_SETTINGS)
        rows = build_manifest(directory)
    except ImageIntegrityError:
        logger.exception("Saneado abortado; los ficheros pendientes no se modificaron")
        return 1
    manifest_path = directory / PATHS.manifest_path.name
    write_manifest(rows, manifest_path)
    modified = sum(result.action != "sin_cambios" for result in results)
    logger.info(
        "Proceso completado | ficheros=%d | modificados=%d | manifiesto=%s",
        len(results),
        modified,
        manifest_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
