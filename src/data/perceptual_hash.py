"""Hash perceptual (dHash) y agrupamiento de casi-duplicados.

El dHash compara el brillo de píxeles contiguos de una miniatura en grises, por
lo que es robusto a recompresión y a pequeños cambios de escala, y permite
agrupar tomas casi idénticas de una misma hoja cuando no hay identificadores.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.config import PerceptualHashSettings

# Las ocho simetrías del cuadrado (identidad, giros de 90° y reflejos).
DIHEDRAL_TRANSFORMS: tuple[Image.Transpose | None, ...] = (None, *Image.Transpose)


def _dhash_of_gray(gray: Image.Image, settings: PerceptualHashSettings) -> int:
    """Calcula el dHash de una imagen ya convertida a grises."""
    thumbnail = gray.resize(
        (settings.hash_size + 1, settings.hash_size), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(thumbnail, dtype=np.int16)
    value = 0
    for bit in (pixels[:, 1:] > pixels[:, :-1]).reshape(-1):
        value = (value << 1) | int(bit)
    return value


def compute_dhash(path: Path, settings: PerceptualHashSettings) -> int:
    """Calcula el dHash de una imagen.

    Args:
        path: Fichero de imagen.
        settings: Tamaño de la cuadrícula del hash.

    Returns:
        Hash como entero de ``hash_size**2`` bits.
    """
    with Image.open(path) as image:
        return _dhash_of_gray(image.convert("L"), settings)


def compute_dihedral_dhashes(
    path: Path, settings: PerceptualHashSettings
) -> tuple[int, ...]:
    """Calcula el dHash de las ocho orientaciones de una imagen.

    Permite reconocer copias giradas o reflejadas. Se aplica antes la
    orientación EXIF, porque las copias reenviadas suelen perder la etiqueta.
    No detecta recortes: para eso hace falta revisión visual.

    Args:
        path: Fichero de imagen.
        settings: Tamaño de la cuadrícula del hash.

    Returns:
        Ocho hashes, el primero sin transformar.
    """
    with Image.open(path) as image:
        gray = ImageOps.exif_transpose(image).convert("L")
    return tuple(
        _dhash_of_gray(
            gray if transform is None else gray.transpose(transform), settings
        )
        for transform in DIHEDRAL_TRANSFORMS
    )


def dihedral_distance(variants: Sequence[int], other: int) -> int:
    """Menor distancia de Hamming entre un hash y las orientaciones de otro."""
    return min(hamming_distance(variant, other) for variant in variants)


def hamming_distance(first: int, second: int) -> int:
    """Distancia de Hamming entre dos hashes enteros."""
    return (first ^ second).bit_count()


def hash_to_hex(value: int, settings: PerceptualHashSettings) -> str:
    """Representa un hash como cadena hexadecimal de ancho fijo."""
    return f"{value:0{settings.hash_size**2 // 4}x}"


def cluster_by_hamming(hashes: Sequence[int], max_distance: int) -> list[int]:
    """Agrupa hashes por enlace simple (componentes conexas) con unión-búsqueda.

    Args:
        hashes: Hashes a agrupar.
        max_distance: Distancia máxima para unir dos elementos.

    Returns:
        Etiqueta de grupo (``0..k-1``) de cada hash, en orden de primera aparición.
    """
    parent = list(range(len(hashes)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            if hamming_distance(hashes[i], hashes[j]) <= max_distance:
                parent[find(j)] = find(i)
    labels: dict[int, int] = {}
    return [labels.setdefault(find(i), len(labels)) for i in range(len(hashes))]
