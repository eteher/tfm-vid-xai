"""Generación y verificación del manifiesto de las fotografías de campo."""

from __future__ import annotations

import csv
import hashlib
import logging
import re
from dataclasses import dataclass, fields
from pathlib import Path

from src.config import (
    ALTERNATIVE_CLASS_DIRS,
    CAPTURE_LOTS,
    DEFAULT_LOT,
    EVALUATION_ROLES,
    FIELD_CLASSES,
    FIELD_SOURCE,
    IMAGE_EXTENSIONS,
    LOT_FILENAME_REGEX,
    MANIFEST_HEADERS,
    OOD_NON_FOLIAR_CLASS,
    OOD_SUBCATEGORIES,
    PERCEPTUAL_SETTINGS,
    SAMPLE_GROUPS,
    PerceptualHashSettings,
)
from src.data.image_validation import list_image_files, validate_image
from src.data.perceptual_hash import compute_dhash, hamming_distance, hash_to_hex

logger = logging.getLogger(__name__)

HASH_CHUNK_BYTES = 1 << 20


class ManifestError(ValueError):
    """Inconsistencia al construir o verificar el manifiesto."""


@dataclass(frozen=True)
class ManifestRow:
    """Fila del manifiesto (véase el esquema en ``src/config.py``).

    Attributes:
        relative_path: Ruta POSIX respecto al directorio del conjunto de datos.
        class_name: Clase del directorio contenedor.
        subcategory: Subcategoría OOD (vacía en las clases supervisadas).
        is_foliar: ``True`` si la imagen es de hoja.
        evaluation_role: ``test_externo_dominio`` o ``test_externo_ood``.
        source_origin: Procedencia de la imagen.
        capture_lot: Tanda de captura.
        sample_id: Identificador de la hoja física fotografiada.
        image_format: Formato real del fichero.
        width_px: Anchura en píxeles.
        height_px: Altura en píxeles.
        size_bytes: Tamaño en bytes.
        sha256: Huella SHA-256 del contenido.
        perceptual_hash: dHash de 64 bits en hexadecimal.
    """

    relative_path: str
    class_name: str
    subcategory: str
    is_foliar: bool
    evaluation_role: str
    source_origin: str
    capture_lot: str
    sample_id: str
    image_format: str
    width_px: int
    height_px: int
    size_bytes: int
    sha256: str
    perceptual_hash: str


def compute_sha256(path: Path) -> str:
    """Calcula la huella SHA-256 de un fichero leyéndolo por bloques."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _slugify(stem: str) -> str:
    """Normaliza un nombre de fichero a un identificador ASCII en minúsculas."""
    return "_".join(stem.lower().split())


def classify_path(relative: Path) -> tuple[str, str]:
    """Deduce la clase y la subcategoría de una ruta relativa al conjunto.

    Se admiten ``<clase>/<fichero>`` para las clases supervisadas,
    ``<clase_ood>/<subcategoria>/<fichero>`` para las OOD y los directorios de
    primer nivel equivalentes a una clase OOD (``ALTERNATIVE_CLASS_DIRS``).

    Args:
        relative: Ruta relativa del fichero.

    Returns:
        Tupla ``(clase, subcategoria)``; la subcategoría es vacía si no aplica.

    Raises:
        ManifestError: Si la ruta no respeta la estructura de directorios.
    """
    directories = relative.parts[:-1]
    if len(directories) == 1:
        if directories[0] in ALTERNATIVE_CLASS_DIRS:
            return ALTERNATIVE_CLASS_DIRS[directories[0]]
        if directories[0] in FIELD_CLASSES and directories[0] not in OOD_SUBCATEGORIES:
            return directories[0], ""
    elif len(directories) == 2 and directories[1] in OOD_SUBCATEGORIES.get(
        directories[0], ()
    ):
        return directories[0], directories[1]
    raise ManifestError(
        f"Fichero fuera de un directorio de clase válido: {relative.as_posix()}"
    )


def capture_lot_of(stem: str) -> str:
    """Obtiene la tanda de captura codificada en el nombre de fichero."""
    match = re.search(LOT_FILENAME_REGEX, _slugify(stem))
    return f"lote_{match.group('numero')}" if match else DEFAULT_LOT


def _resolve_sample_ids(files: list[Path], root: Path) -> dict[Path, str]:
    """Asigna ``id_muestra`` a cada fichero.

    Las tomas listadas en ``SAMPLE_GROUPS`` comparten identificador; el resto
    de ficheros constituye una muestra por sí mismo.

    Raises:
        ManifestError: Si un grupo declarado referencia ficheros inexistentes.
    """
    group_by_key = {
        (spec.class_name, stem): spec.sample_id
        for spec in SAMPLE_GROUPS
        for stem in spec.stems
    }
    sample_ids: dict[Path, str] = {}
    used_keys: set[tuple[str, str]] = set()
    for path in files:
        class_name, _ = classify_path(path.relative_to(root))
        key = (class_name, _slugify(path.stem))
        if key in group_by_key:
            used_keys.add(key)
            sample_ids[path] = group_by_key[key]
        else:
            sample_ids[path] = f"{class_name}_{key[1]}"
    missing = set(group_by_key) - used_keys
    if missing:
        raise ManifestError(
            f"Grupos declarados sin fichero correspondiente: {sorted(missing)}"
        )
    return sample_ids


def build_manifest(
    root: Path, settings: PerceptualHashSettings = PERCEPTUAL_SETTINGS
) -> list[ManifestRow]:
    """Construye el manifiesto de todas las imágenes de un directorio.

    Args:
        root: Directorio con un subdirectorio por clase.
        settings: Parámetros del hash perceptual.

    Returns:
        Filas ordenadas por ruta relativa.

    Raises:
        ManifestError: Si hay ficheros fuera de un directorio de clase válido
            o si dos ficheros tienen exactamente el mismo contenido.
    """
    files = list_image_files(root)
    for path in files:
        classify_path(path.relative_to(root))
    sample_ids = _resolve_sample_ids(files, root)
    rows: list[ManifestRow] = []
    for path in files:
        info = validate_image(path)
        class_name, subcategory = classify_path(path.relative_to(root))
        rows.append(
            ManifestRow(
                relative_path=path.relative_to(root).as_posix(),
                class_name=class_name,
                subcategory=subcategory,
                is_foliar=class_name != OOD_NON_FOLIAR_CLASS,
                evaluation_role=EVALUATION_ROLES[class_name],
                source_origin=FIELD_SOURCE,
                capture_lot=capture_lot_of(path.stem),
                sample_id=sample_ids[path],
                image_format=info.image_format,
                width_px=info.width_px,
                height_px=info.height_px,
                size_bytes=path.stat().st_size,
                sha256=compute_sha256(path),
                perceptual_hash=hash_to_hex(compute_dhash(path, settings), settings),
            )
        )
    duplicated = _find_exact_duplicates(rows)
    if duplicated:
        raise ManifestError(f"Ficheros con contenido idéntico (SHA-256): {duplicated}")
    for first, second, distance in find_perceptual_conflicts(
        rows, settings.max_hamming
    ):
        logger.warning(
            "Casi-duplicado entre muestras distintas | %s | %s | hamming=%d",
            first,
            second,
            distance,
        )
    logger.info("Manifiesto construido | filas=%d", len(rows))
    return rows


def _find_exact_duplicates(rows: list[ManifestRow]) -> list[list[str]]:
    """Agrupa las rutas que comparten SHA-256."""
    by_hash: dict[str, list[str]] = {}
    for row in rows:
        by_hash.setdefault(row.sha256, []).append(row.relative_path)
    return [paths for paths in by_hash.values() if len(paths) > 1]


def find_perceptual_conflicts(
    rows: list[ManifestRow], max_distance: int
) -> list[tuple[str, str, int]]:
    """Busca pares casi idénticos que pertenecen a ``id_muestra`` distintos.

    Un par así sugiere una agrupación pendiente en ``SAMPLE_GROUPS``.

    Args:
        rows: Filas del manifiesto.
        max_distance: Distancia de Hamming máxima.

    Returns:
        Tuplas ``(ruta_a, ruta_b, distancia)``.
    """
    conflicts: list[tuple[str, str, int]] = []
    for i, first in enumerate(rows):
        for second in rows[i + 1 :]:
            if first.sample_id == second.sample_id:
                continue
            distance = hamming_distance(
                int(first.perceptual_hash, 16), int(second.perceptual_hash, 16)
            )
            if distance <= max_distance:
                conflicts.append((first.relative_path, second.relative_path, distance))
    return conflicts


def write_manifest(rows: list[ManifestRow], path: Path) -> None:
    """Escribe el manifiesto en CSV UTF-8 con cabeceras en castellano.

    Args:
        rows: Filas a escribir.
        path: Fichero de destino.
    """
    attributes = [item.name for item in fields(ManifestRow)]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow([MANIFEST_HEADERS[name] for name in attributes])
        for row in rows:
            writer.writerow(
                [
                    int(row.is_foliar) if name == "is_foliar" else getattr(row, name)
                    for name in attributes
                ]
            )
    logger.info("Manifiesto escrito | fichero=%s | filas=%d", path, len(rows))


def read_manifest(path: Path) -> list[ManifestRow]:
    """Lee un manifiesto CSV.

    Args:
        path: Fichero ``manifiesto.csv``.

    Returns:
        Filas tipadas.

    Raises:
        ManifestError: Si las cabeceras no coinciden con el esquema.
    """
    attributes = [item.name for item in fields(ManifestRow)]
    expected = [MANIFEST_HEADERS[name] for name in attributes]
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != expected:
            raise ManifestError(f"Cabeceras inesperadas: {reader.fieldnames}")
        return [
            ManifestRow(
                relative_path=record["ruta_relativa"],
                class_name=record["clase"],
                subcategory=record["subcategoria"],
                is_foliar=record["es_foliar"] == "1",
                evaluation_role=record["rol_evaluacion"],
                source_origin=record["fuente_origen"],
                capture_lot=record["lote_origen"],
                sample_id=record["id_muestra"],
                image_format=record["formato"],
                width_px=int(record["anchura_px"]),
                height_px=int(record["altura_px"]),
                size_bytes=int(record["tamano_bytes"]),
                sha256=record["sha256"],
                perceptual_hash=record["hash_perceptual"],
            )
            for record in reader
        ]


def find_manifest_inconsistencies(rows: list[ManifestRow], root: Path) -> list[str]:
    """Comprueba la coherencia del manifiesto con el disco y consigo mismo.

    Args:
        rows: Filas del manifiesto.
        root: Directorio del conjunto de datos.

    Returns:
        Descripción de cada inconsistencia; vacía si todo es coherente.
    """
    problems: list[str] = []
    paths = [row.relative_path for row in rows]
    if len(paths) != len(set(paths)):
        problems.append("hay rutas duplicadas")
    on_disk = {path.relative_to(root).as_posix() for path in list_image_files(root)}
    problems.extend(
        f"fichero sin entrada: {name}" for name in sorted(on_disk - set(paths))
    )
    problems.extend(
        f"entrada sin fichero: {name}" for name in sorted(set(paths) - on_disk)
    )
    problems.extend(
        f"contenido duplicado: {group}" for group in _find_exact_duplicates(rows)
    )
    classes_by_sample: dict[str, set[str]] = {}
    for row in rows:
        classes_by_sample.setdefault(row.sample_id, set()).add(row.class_name)
        if row.class_name not in FIELD_CLASSES:
            problems.append(f"clase desconocida: {row.class_name}")
        elif row.evaluation_role != EVALUATION_ROLES[row.class_name]:
            problems.append(f"rol de evaluación incoherente: {row.relative_path}")
        if row.is_foliar != (row.class_name != OOD_NON_FOLIAR_CLASS):
            problems.append(f"marca foliar incoherente: {row.relative_path}")
        if (row.class_name, row.subcategory) != classify_path(Path(row.relative_path)):
            problems.append(f"subcategoría incoherente: {row.relative_path}")
        if row.capture_lot not in CAPTURE_LOTS:
            problems.append(f"lote desconocido: {row.relative_path}")
        if Path(row.relative_path).suffix.lower() not in IMAGE_EXTENSIONS:
            problems.append(f"extensión no admitida: {row.relative_path}")
        file_path = root / row.relative_path
        if file_path.is_file():
            if row.sha256 != compute_sha256(file_path):
                problems.append(f"huella desactualizada: {row.relative_path}")
            if row.size_bytes != file_path.stat().st_size:
                problems.append(f"tamaño desactualizado: {row.relative_path}")
            stored = compute_dhash(file_path, PERCEPTUAL_SETTINGS)
            if row.perceptual_hash != hash_to_hex(stored, PERCEPTUAL_SETTINGS):
                problems.append(f"hash perceptual desactualizado: {row.relative_path}")
    problems.extend(
        f"id_muestra con varias clases: {sample_id}"
        for sample_id, classes in classes_by_sample.items()
        if len(classes) > 1
    )
    return problems
