"""Pruebas del código del cuaderno 01: agrupamiento dHash, partición, descarga y XAI.

Las funciones se extraen del propio ``.ipynb`` (véase ``tests/notebook_loader.py``),
de modo que se prueba exactamente el código que se ejecutará en Colab.
"""

from __future__ import annotations

import io
import logging
import os
import random
import re
import shutil
import threading
import time
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace, TracebackType
from typing import Any, Final, Self

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from src.config import CALIBRATION_SETTINGS, PATHS
from src.data.manifest import classify_path, read_manifest
from tests.notebook_loader import load_notebook_objects

DHASH_OBJECTS: Final[tuple[str, ...]] = (
    "POPCOUNT_TABLE",
    "DHASH_SIZE",
    "DHASH_ROW_CHUNK",
    "DIHEDRAL_TRANSPOSES",
    "dhash_of",
    "hamming_matrix",
    "dhash_variants",
    "min_distance_to_variants",
    "near_duplicate_distances",
    "cluster_near_duplicates",
    "group_diameters",
)
DOWNLOAD_OBJECTS: Final[tuple[str, ...]] = (
    "DatasetUnavailableError",
    "RETRYABLE_STATUS",
    "HASH_CHUNK_BYTES",
    "PARTIAL_SUFFIX",
    "THREAD_STATE",
    "backoff_delay",
    "sha256_of",
    "download_entry",
)
BACKBONES: Final[tuple[str, ...]] = (
    "mobilenetv2_100",
    "mobilenetv3_small_100",
    "efficientnet_b0",
    "resnet50",
)
INPUT_SIZE: Final[int] = 224


# ---------------------------------------------------------------------------
# Configuración del cuaderno
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def notebook_config() -> Any:
    """Instancia de ``Config`` del cuaderno con sus valores por defecto."""
    namespace = load_notebook_objects(
        ["Config"], {"dataclass": dataclass, "field": field, "Path": Path}
    )
    return namespace["Config"]()


def test_notebook_config_matches_thesis_and_src(notebook_config: Any) -> None:
    """Los valores críticos del cuaderno coinciden con la memoria y con ``src/config``."""
    assert notebook_config.rotation_degrees == 30.0
    assert notebook_config.jitter_strength == 0.2
    assert len(notebook_config.seeds) >= 2
    assert notebook_config.ece_bins == CALIBRATION_SETTINGS.ece_bins
    assert notebook_config.temperature_min == CALIBRATION_SETTINGS.temperature_min
    assert notebook_config.temperature_max == CALIBRATION_SETTINGS.temperature_max
    assert notebook_config.dhash_dihedral is True
    assert notebook_config.dhash_chain_diameter > notebook_config.dhash_max_distance
    assert notebook_config.download_threads <= 6
    assert (
        notebook_config.train_folds + notebook_config.val_folds
        < notebook_config.split_folds
    )


# ---------------------------------------------------------------------------
# dHash invariante a giros/volteos y detección de encadenamiento
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dhash_ns() -> dict[str, Any]:
    """Funciones de dHash y agrupamiento del cuaderno."""
    return load_notebook_objects(
        DHASH_OBJECTS, {"np": np, "Image": Image, "NDArray": NDArray, "Final": Final}
    )


def _asymmetric_leaf(seed: int) -> Image.Image:
    """Imagen sintética suave y asimétrica (no coincide con sus giros)."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 256, size=(6, 6, 3), dtype=np.uint8)
    return Image.fromarray(coarse).resize(
        (INPUT_SIZE, INPUT_SIZE), Image.Resampling.BICUBIC
    )


def test_hamming_matrix_matches_python_popcount(dhash_ns: dict[str, Any]) -> None:
    """La distancia vectorizada coincide con ``int.bit_count`` en hashes aleatorios."""
    rng = np.random.default_rng(5)
    rows = rng.integers(0, 2**63, size=40, dtype=np.uint64) * np.uint64(2)
    columns = rng.integers(0, 2**63, size=300, dtype=np.uint64) | np.uint64(1)
    result = dhash_ns["hamming_matrix"](rows, columns)
    expected = np.array(
        [[(int(a) ^ int(b)).bit_count() for b in columns] for a in rows]
    )
    assert np.array_equal(result, expected)


@pytest.mark.parametrize(
    "transpose",
    [
        Image.Transpose.FLIP_LEFT_RIGHT,
        Image.Transpose.FLIP_TOP_BOTTOM,
        Image.Transpose.ROTATE_90,
        Image.Transpose.ROTATE_180,
    ],
)
def test_augmented_copy_is_grouped_only_with_dihedral_hash(
    dhash_ns: dict[str, Any], transpose: Image.Transpose
) -> None:
    """Una copia girada o volteada de la misma hoja cae en su grupo solo con hash D4."""
    max_distance = 6
    original = _asymmetric_leaf(seed=21)
    images = [original, original.transpose(transpose), _asymmetric_leaf(seed=99)]

    def labels_for(dihedral: bool) -> NDArray[np.int64]:
        variants = np.stack([dhash_ns["dhash_variants"](im, dihedral) for im in images])
        distances = dhash_ns["near_duplicate_distances"](variants)
        return dhash_ns["cluster_near_duplicates"](distances, max_distance)

    plain, dihedral = labels_for(False), labels_for(True)
    assert plain[0] != plain[1], "La imagen de prueba debería ser asimétrica"
    assert dihedral[0] == dihedral[1]
    assert dihedral[2] != dihedral[0]


def test_group_diameter_exposes_transitive_chaining(dhash_ns: dict[str, Any]) -> None:
    """Enlace simple encadena A~B~C~D en un grupo cuyo diámetro triplica el umbral."""
    max_distance = 3
    chain = [0b0, 0b111, 0b111111, 0b111111111]
    variants = np.array(chain, dtype=np.uint64)[:, None]
    distances = dhash_ns["near_duplicate_distances"](variants)
    labels = dhash_ns["cluster_near_duplicates"](distances, max_distance)
    diameters = dhash_ns["group_diameters"](distances, labels)
    assert len(set(labels.tolist())) == 1
    assert diameters[0] == 9 > max_distance


def test_singleton_groups_have_zero_diameter(dhash_ns: dict[str, Any]) -> None:
    """Los grupos de una sola imagen tienen diámetro 0."""
    variants = np.array([0, (1 << 40) - 1], dtype=np.uint64)[:, None]
    distances = dhash_ns["near_duplicate_distances"](variants)
    labels = dhash_ns["cluster_near_duplicates"](distances, 6)
    assert dhash_ns["group_diameters"](distances, labels).tolist() == [0, 0]


# ---------------------------------------------------------------------------
# Partición estratificada por grupos
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def split_ns() -> dict[str, Any]:
    """Función de partición del cuaderno."""
    return load_notebook_objects(
        ["SPLIT_ORDER", "group_aware_split"],
        {
            "np": np,
            "pd": pd,
            "Final": Final,
            "StratifiedGroupKFold": StratifiedGroupKFold,
            "logger": logging.getLogger("prueba_cuaderno"),
        },
    )


def _synthetic_pool(
    groups_per_stratum: dict[tuple[str, str], int], group_size: int
) -> pd.DataFrame:
    """Reserva sintética con grupos de casi-duplicados por clase × fuente."""
    records = []
    for (class_name, source), n_groups in groups_per_stratum.items():
        for group in range(n_groups):
            for member in range(group_size):
                records.append(
                    {
                        "path": f"{source}/{class_name}/{group}_{member}.jpg",
                        "class_name": class_name,
                        "source": source,
                        "group": f"{source}|{class_name}|{group}",
                    }
                )
    return pd.DataFrame.from_records(records)


SPLIT_CFG: Final[SimpleNamespace] = SimpleNamespace(
    split_folds=20, train_folds=14, val_folds=3
)


def test_split_has_no_group_overlap_and_both_sana_sources_everywhere(
    split_ns: dict[str, Any],
) -> None:
    """Cero grupos compartidos y ``sana`` de ambas fuentes en las tres particiones."""
    pool = _synthetic_pool(
        {
            ("sana", "ngld"): 300,
            ("sana", "esca_alessandrini"): 200,
            ("mildiu", "ngld"): 240,
            ("oidio", "ngld"): 100,
            ("yesca", "esca_alessandrini"): 220,
        },
        group_size=2,
    )
    result = split_ns["group_aware_split"](pool, SPLIT_CFG, 42)
    by_split = {
        name: set(result.loc[result["split"] == name, "group"])
        for name in split_ns["SPLIT_ORDER"]
    }
    assert by_split["entrenamiento"].isdisjoint(by_split["validacion"])
    assert by_split["entrenamiento"].isdisjoint(by_split["test"])
    assert by_split["validacion"].isdisjoint(by_split["test"])
    sana = result[result["class_name"] == "sana"]
    for source in ("ngld", "esca_alessandrini"):
        assert set(sana.loc[sana["source"] == source, "split"]) == set(
            split_ns["SPLIT_ORDER"]
        )
    fractions = result["split"].value_counts(normalize=True)
    assert fractions["entrenamiento"] == pytest.approx(0.70, abs=0.05)


def test_split_fails_loudly_when_a_stratum_misses_a_split(
    split_ns: dict[str, Any],
) -> None:
    """Un estrato con muy pocos grupos (p. ej., por encadenamiento) aborta la partición."""
    pool = _synthetic_pool(
        {
            ("sana", "ngld"): 200,
            ("sana", "esca_alessandrini"): 2,
            ("mildiu", "ngld"): 200,
            ("oidio", "ngld"): 200,
            ("yesca", "esca_alessandrini"): 200,
        },
        group_size=1,
    )
    with (
        pytest.warns(UserWarning),
        pytest.raises(AssertionError, match="sana\\|esca_alessandrini"),
    ):
        split_ns["group_aware_split"](pool, SPLIT_CFG, 42)


# ---------------------------------------------------------------------------
# Descarga verificada con reintentos
# ---------------------------------------------------------------------------
class FakeRequestException(Exception):
    """Sustituto de ``requests.RequestException`` (``requests`` no es obligatorio aquí)."""


@dataclass
class FakeResponse:
    """Respuesta HTTP mínima compatible con el uso que hace ``download_entry``."""

    status_code: int
    body: bytes = b""
    headers: dict[str, str] = field(default_factory=dict)

    def iter_content(self, chunk_size: int) -> Iterator[bytes]:
        """Entrega el cuerpo por bloques, como ``stream=True``."""
        stream = io.BytesIO(self.body)
        while chunk := stream.read(chunk_size):
            yield chunk

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None


@dataclass
class FakeSession:
    """Sesión que devuelve una secuencia fija de respuestas o excepciones."""

    outcomes: list[FakeResponse | Exception]
    calls: int = 0

    def get(self, url: str, timeout: float, stream: bool) -> FakeResponse:
        """Simula ``requests.Session.get``."""
        outcome = self.outcomes[min(self.calls, len(self.outcomes) - 1)]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture(scope="module")
def download_ns() -> dict[str, Any]:
    """Funciones de descarga del cuaderno, con ``requests`` sustituido."""
    fake_requests = SimpleNamespace(
        RequestException=FakeRequestException, Session=object
    )
    return load_notebook_objects(
        DOWNLOAD_OBJECTS,
        {
            "Final": Final,
            "threading": threading,
            "random": random,
            "time": time,
            "os": os,
            "sha256": sha256,
            "Path": Path,
            "requests": fake_requests,
        },
    )


DOWNLOAD_CFG: Final[SimpleNamespace] = SimpleNamespace(
    download_retries=4,
    download_backoff_s=0.0,
    download_backoff_cap_s=0.0,
    http_timeout_s=1,
    download_chunk_bytes=7,
)
PAYLOAD: Final[bytes] = b"hoja de vid sintetica" * 10


def _entry(payload: bytes = PAYLOAD) -> dict[str, object]:
    return {
        "filename": "Healthy Leaves_1.jpg",
        "content_details": {
            "sha256_hash": sha256(payload).hexdigest(),
            "download_url": "https://ejemplo.invalido/fichero",
        },
    }


def test_download_retries_transient_errors_and_writes_atomically(
    download_ns: dict[str, Any], tmp_path: Path
) -> None:
    """Un reinicio de conexión y un 503 se reintentan; el fichero final es íntegro."""
    target = tmp_path / "Healthy Leaves_1.jpg"
    session = FakeSession(
        [
            FakeRequestException("Connection reset by peer"),
            FakeResponse(503),
            FakeResponse(200, PAYLOAD),
        ]
    )
    download_ns["download_entry"](
        _entry(), target, DOWNLOAD_CFG, threading.Event(), session
    )
    assert target.read_bytes() == PAYLOAD
    assert session.calls == 3
    assert list(tmp_path.iterdir()) == [target], "No deben quedar ficheros .parcial"


def test_download_skips_valid_cached_file(
    download_ns: dict[str, Any], tmp_path: Path
) -> None:
    """Un fichero ya descargado con SHA-256 correcto no se vuelve a pedir."""
    target = tmp_path / "Healthy Leaves_1.jpg"
    target.write_bytes(PAYLOAD)
    session = FakeSession([FakeResponse(500)])
    download_ns["download_entry"](
        _entry(), target, DOWNLOAD_CFG, threading.Event(), session
    )
    assert session.calls == 0


def test_download_rejects_corrupt_payload_without_leaving_files(
    download_ns: dict[str, Any], tmp_path: Path
) -> None:
    """Si el SHA-256 nunca coincide, se aborta, se activa la señal y no queda nada en disco."""
    target = tmp_path / "Healthy Leaves_1.jpg"
    stop = threading.Event()
    session = FakeSession([FakeResponse(200, b"contenido alterado")])
    with pytest.raises(download_ns["DatasetUnavailableError"], match="SHA-256"):
        download_ns["download_entry"](_entry(), target, DOWNLOAD_CFG, stop, session)
    assert stop.is_set()
    assert session.calls == DOWNLOAD_CFG.download_retries
    assert list(tmp_path.iterdir()) == []


def test_download_does_not_retry_permanent_errors(
    download_ns: dict[str, Any], tmp_path: Path
) -> None:
    """Un 404 no es transitorio: se abandona al primer intento."""
    session = FakeSession([FakeResponse(404)])
    with pytest.raises(download_ns["DatasetUnavailableError"], match="HTTP 404"):
        download_ns["download_entry"](
            _entry(), tmp_path / "x.jpg", DOWNLOAD_CFG, threading.Event(), session
        )
    assert session.calls == 1


def test_backoff_honours_retry_after_and_cap(download_ns: dict[str, Any]) -> None:
    """``Retry-After`` manda (acotado) y, sin él, la espera crece con jitter y tope."""
    cfg = SimpleNamespace(download_backoff_s=2.0, download_backoff_cap_s=60.0)
    rng = random.Random(0)
    backoff = download_ns["backoff_delay"]
    assert backoff(0, cfg, "5", rng) == 5.0
    assert backoff(0, cfg, "3600", rng) == 60.0
    delays = [backoff(attempt, cfg, None, rng) for attempt in range(10)]
    assert all(0.0 <= delay <= 60.0 for delay in delays)
    assert all(delay <= 2.0 * 2**attempt for attempt, delay in enumerate(delays))


# ---------------------------------------------------------------------------
# Capas objetivo de Grad-CAM (requiere torch y timm; se omite si no están)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model_name", BACKBONES)
def test_gradcam_target_layers_have_expected_resolution(model_name: str) -> None:
    """Cada *backbone* expone una capa terminal 7×7 y una intermedia 14×14."""
    torch = pytest.importorskip("torch")
    timm = pytest.importorskip("timm")
    namespace = load_notebook_objects(
        ["DatasetStructureError", "stage_modules", "find_target_layers"],
        {"torch": torch, "nn": torch.nn},
    )
    model = timm.create_model(model_name, pretrained=False, num_classes=4).eval()
    layers = namespace["find_target_layers"](model, INPUT_SIZE)
    shapes: dict[str, int] = {}
    handles = [
        layer.register_forward_hook(
            lambda _m, _i, out, key=key: shapes.__setitem__(key, out.shape[-1])
        )
        for key, layer in layers.items()
    ]
    with torch.inference_mode():
        model(torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE))
    for handle in handles:
        handle.remove()
    assert shapes == {"7x7": 7, "14x14": 14}
    if hasattr(model, "bn2"):
        assert layers["7x7"] is model.bn2, (
            "El 7×7 debe ser la capa convolucional terminal"
        )


# ---------------------------------------------------------------------------
# Benchmark OOD estratificado sobre las fotos de campo
# ---------------------------------------------------------------------------
OOD_OBJECTS: Final[tuple[str, ...]] = (
    "CLASS_NAMES",
    "OOD_FOLIAR_CLASS",
    "OOD_NON_FOLIAR_CLASS",
    "FIELD_DIR_ALIASES",
    "OOD_NGLD_TIER",
    "OOD_FIELD_TIERS",
    "ALL_SUBCATEGORIES",
    "ROLE_OOD",
    "field_location",
    "ood_strata",
)


@pytest.fixture(scope="module")
def ood_ns() -> dict[str, Any]:
    """Funciones de estratificación OOD del cuaderno."""
    return load_notebook_objects(
        OOD_OBJECTS,
        {"np": np, "pd": pd, "Path": Path, "Final": Final, "NDArray": NDArray},
    )


def test_field_location_matches_src_layout(ood_ns: dict[str, Any]) -> None:
    """El cuaderno y ``src`` clasifican igual cada ruta del manifiesto."""
    rows = read_manifest(PATHS.manifest_path)
    for row in rows:
        relative = Path(row.relative_path)
        assert ood_ns["field_location"](relative) == classify_path(relative)


def test_ood_strata_reports_three_tiers_by_subcategory(
    ood_ns: dict[str, Any],
) -> None:
    """Cada nivel de campo lleva su total seguido de sus subcategorías."""
    frame = pd.DataFrame(
        {
            "role": [ood_ns["ROLE_OOD"]] * 3 + ["test_externo_dominio"],
            "class_name": ["ood_foliar", "ood_foliar", "ood_no_foliar", "sana"],
            "subcategory": ["granizo", "insectos", "racimo", ""],
            "sample_id": ["a", "a", "b", "c"],
            "confidence": [0.2, 0.4, 0.6, 0.9],
        }
    )
    strata = ood_ns["ood_strata"](np.array([0.5]), frame)
    assert [(s[1], len(s[2]), s[3]) for s in strata] == [
        ("(todas)", 1, None),
        ("(todas)", 2, 1),
        ("granizo", 1, 1),
        ("insectos", 1, 1),
        ("(todas)", 1, 1),
        ("racimo", 1, 1),
    ]
    assert len(ood_ns["ood_strata"](np.array([0.5]), None)) == 1


# ---------------------------------------------------------------------------
# Obtención de datos desde los .zip de Google Drive
# ---------------------------------------------------------------------------
DRIVE_OBJECTS: Final[tuple[str, ...]] = (
    "DatasetUnavailableError",
    "DatasetStructureError",
    "PARTIAL_SUFFIX",
    "DRIVE_MOUNT_POINT",
    "DRIVE_ROOT",
    "EXTRACTION_MARKER",
    "ensure_drive_mounted",
    "extract_zip_safely",
    "extract_source_archive",
    "drive_source_dir",
    "resolve_source_dir",
)


@pytest.fixture
def drive_ns() -> dict[str, Any]:
    """Resolución de fuentes del cuaderno, sin Drive ni red reales."""
    calls: list[str] = []

    def fake_download(spec: Any, cfg: Any) -> Path:
        calls.append("descarga")
        return cfg.data_dir / "descargado"

    namespace = load_notebook_objects(
        DRIVE_OBJECTS,
        {
            "Path": Path,
            "Final": Final,
            "re": re,
            "shutil": shutil,
            "zipfile": zipfile,
            "logger": logging.getLogger("prueba"),
            "download_source": fake_download,
            "mount_google_drive": lambda: calls.append("montaje"),
        },
    )
    namespace["calls"] = calls
    return namespace


def _source_setup(tmp_path: Path, member: str) -> tuple[Any, Any]:
    """Crea un Drive simulado con el ``.zip`` de una fuente."""
    drive = tmp_path / "drive"
    drive.mkdir()
    with zipfile.ZipFile(drive / "datos.zip", "w") as archive:
        archive.writestr(member, b"imagen")
    spec = SimpleNamespace(
        key="ngld", archive_name="datos.zip", file_regex=r"^hoja_\d+\.jpg$"
    )
    cfg = SimpleNamespace(
        drive_dataset_dir=str(drive), use_drive_first=True, data_dir=tmp_path / "local"
    )
    return spec, cfg


def test_drive_zip_is_extracted_once_and_replaces_partial_data(
    drive_ns: dict[str, Any], tmp_path: Path
) -> None:
    """Se descomprime el ``.zip``, se descarta lo parcial y después se reutiliza."""
    spec, cfg = _source_setup(tmp_path, "interior/hoja_1.jpg")
    stale = cfg.data_dir / "ngld" / "a_medias.jpg"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"x")

    target = drive_ns["resolve_source_dir"](spec, cfg)

    assert target == cfg.data_dir / "ngld"
    assert (target / "interior" / "hoja_1.jpg").is_file()
    assert not stale.exists()
    (Path(cfg.drive_dataset_dir) / "datos.zip").unlink()
    assert drive_ns["resolve_source_dir"](spec, cfg) == target
    assert drive_ns["calls"] == []


def test_drive_zip_without_images_is_rejected(
    drive_ns: dict[str, Any], tmp_path: Path
) -> None:
    """Un ``.zip`` equivocado no se da por extraído."""
    spec, cfg = _source_setup(tmp_path, "notas.txt")
    with pytest.raises(drive_ns["DatasetStructureError"]):
        drive_ns["resolve_source_dir"](spec, cfg)
    assert not (cfg.data_dir / "ngld").exists()


def test_unpacked_folder_and_mendeley_fallbacks(
    drive_ns: dict[str, Any], tmp_path: Path
) -> None:
    """Sin ``.zip`` se usa la carpeta de Drive y, sin ella, Mendeley."""
    spec, cfg = _source_setup(tmp_path, "hoja_1.jpg")
    spec.archive_name = "no_existe.zip"
    assert drive_ns["resolve_source_dir"](spec, cfg) == cfg.data_dir / "descargado"
    folder = Path(cfg.drive_dataset_dir) / "ngld"
    folder.mkdir()
    assert drive_ns["resolve_source_dir"](spec, cfg) == folder
    assert drive_ns["calls"] == ["descarga"]


def test_drive_is_mounted_only_for_drive_paths(drive_ns: dict[str, Any]) -> None:
    """El montaje solo se pide para rutas de Google Drive aún no montadas."""
    drive_ns["ensure_drive_mounted"](None)
    drive_ns["ensure_drive_mounted"]("/content/campo.zip")
    assert drive_ns["calls"] == []
    drive_ns["ensure_drive_mounted"]("/content/drive/MyDrive/TFM_Vid_Datasets")
    assert drive_ns["calls"] == ["montaje"]


# ---------------------------------------------------------------------------
# Extracción de .zip creados en Windows y umbral de rechazo del cuaderno
# ---------------------------------------------------------------------------
def _windows_zip(path: Path, entries: dict[str, bytes]) -> None:
    """Crea un ``.zip`` cuyos nombres conservan ``\\`` como separador, como ``Compress-Archive``."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in entries.items():
            info = zipfile.ZipInfo("marcador")
            info.filename = name
            archive.writestr(info, payload)


def test_extract_zip_normalises_windows_separators(
    drive_ns: dict[str, Any], tmp_path: Path
) -> None:
    """Los nombres con ``\\`` generan subdirectorios reales, no ficheros planos."""
    archive = tmp_path / "windows.zip"
    _windows_zip(
        archive,
        {
            "campo\\sana\\": b"",
            "campo\\sana\\hoja_1.jpg": b"a",
            "campo\\hoja_2.jpg": b"b",
        },
    )
    destination = tmp_path / "salida"
    destination.mkdir()

    drive_ns["extract_zip_safely"](archive, destination)

    assert (destination / "campo" / "sana" / "hoja_1.jpg").read_bytes() == b"a"
    assert (destination / "campo" / "hoja_2.jpg").read_bytes() == b"b"
    assert sorted(p.name for p in destination.iterdir()) == ["campo"]


@pytest.mark.parametrize(
    "name", ["..\\..\\fuera.txt", "../fuera.txt", "a\\..\\..\\fuera.txt"]
)
def test_extract_zip_rejects_traversal_with_either_separator(
    drive_ns: dict[str, Any], tmp_path: Path, name: str
) -> None:
    """Una ruta que escapa del destino se rechaza con ``/`` y con ``\\``."""
    archive = tmp_path / "malo.zip"
    _windows_zip(archive, {name: b"x"})
    destination = tmp_path / "salida"
    destination.mkdir()
    with pytest.raises(drive_ns["DatasetStructureError"]):
        drive_ns["extract_zip_safely"](archive, destination)
    assert not (tmp_path / "fuera.txt").exists()


@pytest.fixture(scope="module")
def tau_ns() -> dict[str, Any]:
    """Política de umbral de rechazo del cuaderno."""
    return load_notebook_objects(
        ("abstention_curve", "_policy_tau", "optimize_tau", "operating_point"),
        {
            "np": np,
            "pd": pd,
            "NDArray": NDArray,
            "logger": logging.getLogger("prueba"),
        },
    )


def test_notebook_tau_matches_src_policy(tau_ns: dict[str, Any]) -> None:
    """El cuaderno y ``src/calibration`` eligen el mismo τ, con suelo en el cuantil 0,025."""
    from src.calibration.abstention import abstention_curve as src_curve
    from src.calibration.abstention import optimize_tau as src_optimize
    from src.config import CALIBRATION_SETTINGS as settings

    rng = np.random.default_rng(3)
    size = 800
    confidence = 1.0 - rng.exponential(0.05, size).clip(0.0, 0.69)
    labels = rng.integers(0, 4, size)
    predicted = np.where(rng.random(size) < 0.995, labels, (labels + 1) % 4)
    probs = np.full((size, 4), 0.0)
    probs[np.arange(size), predicted] = confidence
    cfg = SimpleNamespace(
        target_selective_accuracy=settings.target_selective_accuracy,
        fallback_min_coverage=settings.fallback_min_coverage,
        tau_floor_quantile=settings.tau_floor_quantile,
    )
    taus = np.linspace(
        settings.tau_grid_min, settings.tau_grid_max, settings.tau_grid_points
    )

    notebook_curve = tau_ns["abstention_curve"](probs, labels, taus)
    notebook_tau = tau_ns["optimize_tau"](notebook_curve, confidence, cfg)
    reference = src_optimize(
        src_curve(confidence, predicted == labels, taus), confidence
    )

    assert notebook_tau == pytest.approx(reference)
    assert notebook_tau >= float(np.quantile(confidence, settings.tau_floor_quantile))
    point = tau_ns["operating_point"](probs, labels, notebook_tau)
    assert point["coverage"] == pytest.approx(0.975, abs=0.01)
