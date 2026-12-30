"""Validación de integridad y descubrimiento de imágenes del conjunto de datos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from src.config import IMAGE_EXTENSIONS


class ImageIntegrityError(RuntimeError):
    """Imagen corrupta, ilegible o alterada durante el saneado."""


@dataclass(frozen=True)
class ImageInfo:
    """Propiedades verificadas de una imagen decodificable.

    Attributes:
        image_format: Formato real (``JPEG`` o ``PNG``).
        width_px: Anchura en píxeles.
        height_px: Altura en píxeles.
        mode: Modo de color de Pillow.
    """

    image_format: str
    width_px: int
    height_px: int
    mode: str


def validate_image(path: Path) -> ImageInfo:
    """Valida la integridad de una imagen y devuelve sus propiedades.

    Se verifica primero la estructura (``verify``) y después se decodifican
    todos los píxeles, porque ``verify`` por sí solo no detecta truncamientos
    en los datos comprimidos.

    Args:
        path: Fichero de imagen.

    Returns:
        Formato, dimensiones y modo de color.

    Raises:
        ImageIntegrityError: Si la imagen está corrupta o tiene dimensiones nulas.
    """
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            info = ImageInfo(
                image_format=str(image.format),
                width_px=image.width,
                height_px=image.height,
                mode=image.mode,
            )
    except (OSError, SyntaxError, ValueError) as error:
        raise ImageIntegrityError(f"Imagen corrupta o ilegible: {path}") from error
    if info.width_px <= 0 or info.height_px <= 0:
        raise ImageIntegrityError(f"Dimensiones inválidas en {path}")
    return info


def list_image_files(root: Path) -> list[Path]:
    """Lista de forma determinista las imágenes bajo un directorio.

    Args:
        root: Directorio raíz del conjunto de datos.

    Returns:
        Rutas de imagen ordenadas.
    """
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
