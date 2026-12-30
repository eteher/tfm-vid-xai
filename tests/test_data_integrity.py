"""Pruebas de integridad de las fotografías de campo y de su manifiesto."""

from __future__ import annotations

import io
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import (
    CAPTURE_LOTS,
    FIELD_CLASSES,
    FIELD_SOURCE,
    OOD_CLASSES,
    OOD_FOLIAR_CLASS,
    OOD_NON_FOLIAR_CLASS,
    OOD_SUBCATEGORIES,
    PATHS,
    PERCEPTUAL_SETTINGS,
    ROLE_DOMAIN,
    ROLE_OOD,
    SAMPLE_GROUPS,
    SANITIZE_SETTINGS,
    SUPERVISED_CLASSES,
)
from src.data.image_validation import list_image_files, validate_image
from src.data.manifest import (
    ManifestError,
    ManifestRow,
    capture_lot_of,
    classify_path,
    compute_sha256,
    find_manifest_inconsistencies,
    find_perceptual_conflicts,
    read_manifest,
)
from src.data.perceptual_hash import (
    cluster_by_hamming,
    compute_dhash,
    compute_dihedral_dhashes,
    dihedral_distance,
    hamming_distance,
    hash_to_hex,
)
from src.data.sanitize_exif import (
    find_residual_metadata,
    sanitize_file,
    strip_jpeg_metadata,
)

FIELD_DIR = PATHS.field_data_dir
GPS_IFD_TAG = 0x8825
ORIENTATION_TAG = 274


@pytest.fixture(scope="module")
def image_files() -> list[Path]:
    """Imágenes reales del conjunto de campo."""
    files = list_image_files(FIELD_DIR)
    assert files, "No hay imágenes en datos/campo_espana_2026/"
    return files


@pytest.fixture(scope="module")
def manifest_rows() -> list[ManifestRow]:
    """Filas del manifiesto generado."""
    return read_manifest(PATHS.manifest_path)


def test_no_exif_tags_remain(image_files: list[Path]) -> None:
    """Ninguna imagen conserva etiquetas EXIF ni coordenadas GPS."""
    for path in image_files:
        with Image.open(path) as image:
            exif = image.getexif()
            assert len(exif) == 0, f"EXIF residual en {path.name}: {dict(exif)}"
            assert not exif.get_ifd(GPS_IFD_TAG), f"GPS residual en {path.name}"
        assert find_residual_metadata(path) == [], path.name


def test_all_images_decode(image_files: list[Path]) -> None:
    """Todas las imágenes se decodifican por completo y tienen tamaño útil."""
    for path in image_files:
        info = validate_image(path)
        assert info.width_px > 0 and info.height_px > 0


def test_manifest_matches_disk(manifest_rows: list[ManifestRow]) -> None:
    """El manifiesto refleja exactamente los ficheros, huellas y tamaños."""
    assert find_manifest_inconsistencies(manifest_rows, FIELD_DIR) == []


def test_manifest_covers_all_classes(manifest_rows: list[ManifestRow]) -> None:
    """Todas las clases de campo aparecen y la marca foliar es coherente."""
    assert {row.class_name for row in manifest_rows} == set(FIELD_CLASSES)
    for row in manifest_rows:
        assert row.is_foliar == (row.class_name != OOD_NON_FOLIAR_CLASS)


def test_supervised_classes_are_the_four_in_domain_ones() -> None:
    """El alcance supervisado es exactamente sana, mildiu, oidio y yesca."""
    assert SUPERVISED_CLASSES == ("sana", "mildiu", "oidio", "yesca")
    assert set(OOD_CLASSES) == {OOD_FOLIAR_CLASS, OOD_NON_FOLIAR_CLASS}


def test_evaluation_roles_follow_the_class(manifest_rows: list[ManifestRow]) -> None:
    """Las clases supervisadas son test de dominio; el resto, OOD."""
    for row in manifest_rows:
        expected = ROLE_DOMAIN if row.class_name in SUPERVISED_CLASSES else ROLE_OOD
        assert row.evaluation_role == expected, row.relative_path
        assert row.source_origin == FIELD_SOURCE


def test_subcategories_and_lots(manifest_rows: list[ManifestRow]) -> None:
    """Cada fila OOD tiene subcategoría válida y todas, un lote conocido."""
    for row in manifest_rows:
        if row.class_name in SUPERVISED_CLASSES:
            assert row.subcategory == "", row.relative_path
        else:
            assert row.subcategory in OOD_SUBCATEGORIES[row.class_name]
        assert row.capture_lot == capture_lot_of(Path(row.relative_path).stem)
    assert {row.capture_lot for row in manifest_rows} == set(CAPTURE_LOTS)


def test_one_physical_sample_never_spans_two_lots_or_classes(
    manifest_rows: list[ManifestRow],
) -> None:
    """Un ``id_muestra`` pertenece a una sola clase y a una sola tanda."""
    seen: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in manifest_rows:
        seen[row.sample_id].add((row.class_name, row.capture_lot))
    assert all(len(values) == 1 for values in seen.values())


@pytest.mark.parametrize(
    ("relative", "expected"),
    [
        ("sana/a.jpg", ("sana", "")),
        ("ood_foliar/granizo/a.jpg", (OOD_FOLIAR_CLASS, "granizo")),
        ("ood_no_foliar/yesca_palo/a.jpg", (OOD_NON_FOLIAR_CLASS, "yesca_palo")),
        ("erinosis/a.jpg", (OOD_FOLIAR_CLASS, "erinosis")),
        ("no_foliar_racimos/a.jpg", (OOD_NON_FOLIAR_CLASS, "racimo")),
    ],
)
def test_classify_path_accepts_both_layouts(
    relative: str, expected: tuple[str, str]
) -> None:
    """Las dos formas de nombrar los directorios OOD se interpretan igual."""
    assert classify_path(Path(relative)) == expected


@pytest.mark.parametrize(
    "relative",
    ["a.jpg", "ood_foliar/a.jpg", "ood_foliar/racimo/a.jpg", "sana/x/a.jpg"],
)
def test_classify_path_rejects_invalid_layouts(relative: str) -> None:
    """Un fichero mal ubicado detiene la construcción del manifiesto."""
    with pytest.raises(ManifestError):
        classify_path(Path(relative))


def test_dihedral_dhash_catches_rotated_and_mirrored_copies(tmp_path: Path) -> None:
    """Una copia girada o reflejada se reconoce como la misma captura."""
    original, turned = tmp_path / "a.png", tmp_path / "b.png"
    coarse = np.random.default_rng(2).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    image = Image.fromarray(coarse).resize((320, 240), Image.Resampling.BICUBIC)
    image.save(original)
    image.transpose(Image.Transpose.ROTATE_90).transpose(
        Image.Transpose.FLIP_LEFT_RIGHT
    ).save(turned)
    reference = compute_dhash(original, PERCEPTUAL_SETTINGS)
    variants = compute_dihedral_dhashes(turned, PERCEPTUAL_SETTINGS)
    assert dihedral_distance(variants, reference) <= PERCEPTUAL_SETTINGS.max_hamming


def test_no_exact_or_perceptual_duplicates_across_samples(
    manifest_rows: list[ManifestRow],
) -> None:
    """No hay SHA-256 repetidos ni casi-duplicados entre muestras distintas."""
    hashes = [row.sha256 for row in manifest_rows]
    assert len(hashes) == len(set(hashes))
    assert (
        find_perceptual_conflicts(manifest_rows, PERCEPTUAL_SETTINGS.max_hamming) == []
    )


def test_shared_samples_are_grouped(manifest_rows: list[ManifestRow]) -> None:
    """Las tomas de una misma hoja física comparten un único ``id_muestra``."""
    ids_by_path = {row.relative_path: row.sample_id for row in manifest_rows}
    for spec in SAMPLE_GROUPS:
        ids = {
            sample_id
            for relative_path, sample_id in ids_by_path.items()
            if Path(relative_path).parts[0] == spec.class_name
            and Path(relative_path).stem.lower() in spec.stems
        }
        assert ids == {spec.sample_id}


def test_ungrouped_files_have_unique_samples(manifest_rows: list[ManifestRow]) -> None:
    """Fuera de los grupos declarados, cada fichero es su propia muestra."""
    members: dict[str, int] = defaultdict(int)
    for row in manifest_rows:
        members[row.sample_id] += 1
    declared = {spec.sample_id: len(spec.stems) for spec in SAMPLE_GROUPS}
    for sample_id, count in members.items():
        assert count == declared.get(sample_id, 1), sample_id


def _make_jpeg_with_exif(orientation: int) -> bytes:
    """Genera un JPEG sintético con orientación y GPS EXIF."""
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, size=(32, 48, 3), dtype=np.uint8)
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = orientation
    gps = exif.get_ifd(GPS_IFD_TAG)
    gps[1] = "N"
    gps[2] = (40.0, 25.0, 0.0)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=90, exif=exif)
    return buffer.getvalue()


def test_lossless_strip_preserves_pixels(tmp_path: Path) -> None:
    """El filtrado a nivel de contenedor no altera ni un solo píxel."""
    original = _make_jpeg_with_exif(orientation=1)
    path = tmp_path / "con_gps.jpg"
    path.write_bytes(original)
    assert find_residual_metadata(path), "La imagen sintética debería tener EXIF"

    result = sanitize_file(path, SANITIZE_SETTINGS)

    assert result.action == "filtrado_sin_perdida"
    assert find_residual_metadata(path) == []
    with Image.open(io.BytesIO(original)) as before, Image.open(path) as after:
        assert np.array_equal(np.asarray(before), np.asarray(after))
    assert path.read_bytes() == strip_jpeg_metadata(original)


def test_rotated_exif_is_applied_to_pixels(tmp_path: Path) -> None:
    """Con orientación 6 la foto se rota físicamente antes de borrar el EXIF."""
    path = tmp_path / "girada.jpg"
    path.write_bytes(_make_jpeg_with_exif(orientation=6))

    result = sanitize_file(path, SANITIZE_SETTINGS)

    assert result.action == "recodificado"
    assert find_residual_metadata(path) == []
    with Image.open(path) as image:
        assert image.size == (32, 48)


def test_sanitize_is_idempotent(tmp_path: Path) -> None:
    """Sanear un fichero ya limpio no lo modifica."""
    path = tmp_path / "limpia.jpg"
    path.write_bytes(_make_jpeg_with_exif(orientation=1))
    sanitize_file(path, SANITIZE_SETTINGS)
    cleaned = path.read_bytes()

    result = sanitize_file(path, SANITIZE_SETTINGS)

    assert result.action == "sin_cambios"
    assert path.read_bytes() == cleaned


def _save_gradient_image(path: Path, size: tuple[int, int], quality: int) -> None:
    """Guarda una imagen sintética con estructura (no ruido) para probar el dHash."""
    rng = np.random.default_rng(1)
    coarse = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    image = Image.fromarray(coarse).resize(size, Image.Resampling.BICUBIC)
    image.save(path, format="JPEG", quality=quality)


def test_dhash_is_stable_under_recompression_and_scaling(tmp_path: Path) -> None:
    """La misma escena recomprimida o reescalada queda a distancia mínima."""
    original, recompressed, scaled = (tmp_path / n for n in ("a.jpg", "b.jpg", "c.jpg"))
    _save_gradient_image(original, (256, 256), quality=95)
    _save_gradient_image(recompressed, (256, 256), quality=60)
    _save_gradient_image(scaled, (128, 128), quality=90)
    reference = compute_dhash(original, PERCEPTUAL_SETTINGS)
    for other in (recompressed, scaled):
        distance = hamming_distance(
            reference, compute_dhash(other, PERCEPTUAL_SETTINGS)
        )
        assert distance <= PERCEPTUAL_SETTINGS.max_hamming


def test_cross_format_copy_is_caught_by_dhash_not_by_sha256(tmp_path: Path) -> None:
    """Una copia PNG→JPEG de la misma foto nunca comparte SHA-256; solo el dHash la delata.

    Explica por qué una búsqueda de duplicados exactos informa de cero
    coincidencias entre pares como «hoja sana.png» / «hoja sana_2.jpg»: los
    bytes difieren por formato y recompresión, de modo que la única defensa es
    ``find_perceptual_conflicts``, que exige ``id_muestra`` común.
    """
    original, copy = tmp_path / "hoja sana.png", tmp_path / "hoja sana_2.jpg"
    rng = np.random.default_rng(4)
    coarse = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    image = Image.fromarray(coarse).resize((640, 480), Image.Resampling.BICUBIC)
    image.save(original, format="PNG")
    image.save(copy, format="JPEG", quality=85)

    rows = [
        ManifestRow(
            relative_path=f"sana/{path.name}",
            class_name="sana",
            subcategory="",
            is_foliar=True,
            evaluation_role=ROLE_DOMAIN,
            source_origin=FIELD_SOURCE,
            capture_lot="lote_1",
            sample_id=f"sana_{index}",
            image_format=fmt,
            width_px=640,
            height_px=480,
            size_bytes=path.stat().st_size,
            sha256=compute_sha256(path),
            perceptual_hash=hash_to_hex(
                compute_dhash(path, PERCEPTUAL_SETTINGS), PERCEPTUAL_SETTINGS
            ),
        )
        for index, (path, fmt) in enumerate(((original, "PNG"), (copy, "JPEG")))
    ]

    assert rows[0].sha256 != rows[1].sha256
    conflicts = find_perceptual_conflicts(rows, PERCEPTUAL_SETTINGS.max_hamming)
    assert [(a, b) for a, b, _ in conflicts] == [
        ("sana/hoja sana.png", "sana/hoja sana_2.jpg")
    ]


def test_cluster_by_hamming_links_near_hashes_transitively() -> None:
    """El agrupamiento es por enlace simple: a~b y b~c implican un solo grupo."""
    base = 0
    near_one = 0b1
    near_two = 0b11
    far = (1 << 40) - 1
    labels = cluster_by_hamming([base, near_one, near_two, far], max_distance=1)
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] != labels[0]


def test_gitignore_tracks_results_and_final_model() -> None:
    """``resultados/`` y el modelo final se versionan; otros pesos siguen ignorados."""
    rules = (PATHS.root / ".gitignore").read_text(encoding="utf-8").splitlines()
    active = [
        line.strip() for line in rules if line.strip() and not line.startswith("#")
    ]
    assert "*.pth" in active
    assert "!resultados/modelo/mejor_modelo.pth" in active
    assert active.index("!resultados/modelo/mejor_modelo.pth") > active.index("*.pth")
    assert not any(
        rule.startswith("resultados") for rule in active if not rule.startswith("!")
    )
    model = PATHS.root / "resultados" / "modelo" / "mejor_modelo.pth"
    assert model.stat().st_size < 50 * 1024**2
