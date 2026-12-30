"""Configuración tipada e inmutable del proyecto.

Centraliza rutas, nombres de clase, agrupaciones de muestras físicas y
umbrales para que ningún otro módulo contenga valores literales dispersos.

Esquema de ``manifiesto.csv`` (una fila por fichero de imagen):

* ``ruta_relativa``: ruta POSIX respecto a ``datos/campo_espana_2026/``.
* ``clase``: ``sana``, ``mildiu``, ``oidio``, ``yesca``, ``ood_foliar`` u
  ``ood_no_foliar``.
* ``subcategoria``: condición u órgano dentro de las clases OOD (vacía en las
  clases supervisadas).
* ``es_foliar``: ``0`` solo en ``ood_no_foliar`` (racimos, sarmientos, cepas,
  madera o vistas de la cepa completa).
* ``rol_evaluacion``: ``test_externo_dominio`` (clases supervisadas) o
  ``test_externo_ood`` (condiciones que el modelo nunca ve y que deben acabar
  en «No concluyente»).
* ``lote_origen``: tanda de captura (``lote_1``, ``lote_2`` o ``lote_3``).
* ``fuente_origen``: procedencia de la imagen (``campo_espana_2026``).
* ``id_muestra``: identificador de la hoja u hojas físicas fotografiadas; varias
  tomas de la misma muestra comparten identificador y deben permanecer juntas
  en cualquier partición.
* ``formato``: formato real del fichero (``JPEG`` o ``PNG``).
* ``anchura_px`` / ``altura_px``: dimensiones tras sanear los metadatos.
* ``tamano_bytes``: tamaño del fichero en bytes.
* ``sha256``: huella del contenido, para detectar alteraciones posteriores.
* ``hash_perceptual``: dHash de 64 bits en hexadecimal, para detectar
  casi-duplicados entre ficheros.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from src.calibration.safety_gate import TOTAL_ABSTENTION_ALPHA
from src.evaluation.statistics import BOOTSTRAP_RESAMPLES, CONFIDENCE_LEVEL
from src.preprocessing.deconfounding import (
    DECONFOUNDING_SETTINGS,
    DeconfoundingSettings,
)

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]

SUPERVISED_CLASSES: Final[tuple[str, ...]] = ("sana", "mildiu", "oidio", "yesca")
OOD_FOLIAR_CLASS: Final[str] = "ood_foliar"
OOD_NON_FOLIAR_CLASS: Final[str] = "ood_no_foliar"
OOD_CLASSES: Final[tuple[str, ...]] = (OOD_FOLIAR_CLASS, OOD_NON_FOLIAR_CLASS)
FIELD_CLASSES: Final[tuple[str, ...]] = (*SUPERVISED_CLASSES, *OOD_CLASSES)

# Subcategorías admitidas (subdirectorios) de cada clase OOD.
OOD_SUBCATEGORIES: Final[dict[str, tuple[str, ...]]] = {
    OOD_FOLIAR_CLASS: (
        "erinosis",
        "granizo",
        "clorosis_compactacion",
        "insectos",
        "sintomas_no_determinados",
    ),
    OOD_NON_FOLIAR_CLASS: (
        "racimo",
        "sarmiento",
        "erinosis",
        "granizo",
        "sequia_estres_hidrico",
        "escoriosis",
        "eutipiosis",
        "yesca_cepa",
        "yesca_palo",
    ),
}

# Directorios de primer nivel que equivalen a una clase OOD con su subcategoría.
ALTERNATIVE_CLASS_DIRS: Final[dict[str, tuple[str, str]]] = {
    "erinosis": (OOD_FOLIAR_CLASS, "erinosis"),
    "no_foliar_racimos": (OOD_NON_FOLIAR_CLASS, "racimo"),
}

CAPTURE_LOTS: Final[tuple[str, ...]] = ("lote_1", "lote_2", "lote_3")
DEFAULT_LOT: Final[str] = "lote_1"
# Los ficheros importados se llaman ``<grupo>_loteN_NN``; el resto son de lote_1.
LOT_FILENAME_REGEX: Final[str] = r"_lote(?P<numero>[23])_\d+$"

ROLE_DOMAIN: Final[str] = "test_externo_dominio"
ROLE_OOD: Final[str] = "test_externo_ood"
FIELD_SOURCE: Final[str] = "campo_espana_2026"
EVALUATION_ROLES: Final[dict[str, str]] = {
    **{name: ROLE_DOMAIN for name in SUPERVISED_CLASSES},
    **{name: ROLE_OOD for name in OOD_CLASSES},
}

IMAGE_EXTENSIONS: Final[frozenset[str]] = frozenset({".jpg", ".jpeg", ".png"})
MANIFEST_FILENAME: Final[str] = "manifiesto.csv"

# Correspondencia entre atributos de ``ManifestRow`` y cabeceras en es-ES.
MANIFEST_HEADERS: Final[dict[str, str]] = {
    "relative_path": "ruta_relativa",
    "class_name": "clase",
    "subcategory": "subcategoria",
    "is_foliar": "es_foliar",
    "evaluation_role": "rol_evaluacion",
    "source_origin": "fuente_origen",
    "capture_lot": "lote_origen",
    "sample_id": "id_muestra",
    "image_format": "formato",
    "width_px": "anchura_px",
    "height_px": "altura_px",
    "size_bytes": "tamano_bytes",
    "sha256": "sha256",
    "perceptual_hash": "hash_perceptual",
}


@dataclass(frozen=True)
class PerceptualHashSettings:
    """Parámetros del hash perceptual (dHash) para detectar casi-duplicados.

    Attributes:
        hash_size: Lado de la cuadrícula del hash (``8`` genera 64 bits).
        max_hamming: Distancia de Hamming máxima para considerar que dos
            imágenes son casi idénticas.
    """

    hash_size: int = 8
    max_hamming: int = 6


PERCEPTUAL_SETTINGS: Final[PerceptualHashSettings] = PerceptualHashSettings()


@dataclass(frozen=True)
class SampleGroupSpec:
    """Conjunto de tomas que fotografían la misma hoja u hojas físicas.

    Attributes:
        sample_id: Identificador común (``id_muestra``) de todas las tomas.
        class_name: Clase (directorio) a la que pertenecen las tomas.
        stems: Nombres de fichero sin extensión, en minúsculas.
    """

    sample_id: str
    class_name: str
    stems: tuple[str, ...]


SAMPLE_GROUPS: Final[tuple[SampleGroupSpec, ...]] = (
    SampleGroupSpec(
        "erinosis_hojas_1",
        "ood_foliar",
        (
            "erinosis_1",
            "erinosis_2",
            "erinosis_3",
        ),
    ),
    SampleGroupSpec(
        "oidio_hojas_1",
        "oidio",
        (
            "oidio_3",
            "oidio_5",
            "oidio_6",
        ),
    ),
    SampleGroupSpec(
        "mildiu_hojas_1",
        "mildiu",
        (
            "mildiu_2",
            "mildiu_5",
        ),
    ),
    SampleGroupSpec(
        "erinosis_brotes_lote2",
        "ood_foliar",
        (
            "erinosis_lote2_01",
            "erinosis_lote2_02",
        ),
    ),
    SampleGroupSpec(
        "erinosis_hojas_lote3",
        "ood_foliar",
        (
            "erinosis_lote3_01",
            "erinosis_lote3_02",
        ),
    ),
    SampleGroupSpec(
        "yesca_hoja_lote3",
        "yesca",
        (
            "yesca_lote3_02",
            "yesca_lote3_03",
        ),
    ),
    SampleGroupSpec(
        "sequia_cepa_a_lote3",
        "ood_no_foliar",
        (
            "sequia_estres_hidrico_lote3_01",
            "sequia_estres_hidrico_lote3_03",
        ),
    ),
    SampleGroupSpec(
        "sequia_cepa_b_lote3",
        "ood_no_foliar",
        (
            "sequia_estres_hidrico_lote3_04",
            "sequia_estres_hidrico_lote3_05",
        ),
    ),
    SampleGroupSpec(
        "yesca_cepa_tronco_lote3",
        "ood_no_foliar",
        (
            "yesca_cepa_lote3_02",
            "yesca_cepa_lote3_03",
            "yesca_cepa_lote3_04",
            "yesca_cepa_lote3_05",
            "yesca_cepa_lote3_06",
        ),
    ),
    SampleGroupSpec(
        "yesca_palo_a_lote3",
        "ood_no_foliar",
        (
            "yesca_palo_lote3_01",
            "yesca_palo_lote3_05",
            "yesca_palo_lote3_06",
        ),
    ),
    SampleGroupSpec(
        "yesca_palo_b_lote3",
        "ood_no_foliar",
        (
            "yesca_palo_lote3_02",
            "yesca_palo_lote3_04",
        ),
    ),
)


@dataclass(frozen=True)
class ProjectPaths:
    """Rutas del proyecto derivadas de un único directorio raíz.

    Attributes:
        root: Directorio raíz del repositorio.
    """

    root: Path

    @property
    def data_dir(self) -> Path:
        """Directorio de datos del proyecto."""
        return self.root / "datos"

    @property
    def field_data_dir(self) -> Path:
        """Fotografías de campo de España (test externo 100 % aislado)."""
        return self.data_dir / "campo_espana_2026"

    @property
    def external_data_dir(self) -> Path:
        """Conjuntos de datos externos descargados (ignorado por Git)."""
        return self.data_dir / "externos"

    @property
    def manifest_path(self) -> Path:
        """Ruta del manifiesto de las fotografías de campo."""
        return self.field_data_dir / MANIFEST_FILENAME

    @property
    def notebooks_dir(self) -> Path:
        """Directorio de cuadernos reproducibles."""
        return self.root / "cuadernos"

    @property
    def model_dir(self) -> Path:
        """Modelo exportado: punto de control, calibración y metadatos."""
        return self.root / "resultados" / "modelo"

    @property
    def web_dir(self) -> Path:
        """Aplicación web progresiva servida por la API."""
        return self.root / "src" / "web"

    @property
    def figures_dir(self) -> Path:
        """Figuras de la memoria a 300 DPI."""
        return self.root / "resultados" / "figuras"

    @property
    def tables_dir(self) -> Path:
        """Tablas de la memoria en CSV y Markdown."""
        return self.root / "resultados" / "tablas"


PATHS: Final[ProjectPaths] = ProjectPaths(root=PROJECT_ROOT)


@dataclass(frozen=True)
class SanitizeSettings:
    """Parámetros del saneado de metadatos y de la validación de integridad.

    Attributes:
        jpeg_quality: Calidad al recodificar JPEG cuando es inevitable (solo
            si la orientación EXIF obliga a rotar los píxeles).
        jpeg_subsampling: Submuestreo de crominancia (``0`` = 4:4:4, sin
            pérdida de color añadida).
        min_psnr_db: PSNR mínimo aceptado entre la imagen esperada y la
            recodificada; por debajo se aborta sin tocar el fichero.
        preserved_png_chunks: Bloques PNG que se conservan; el resto
            (``eXIf``, ``tEXt``, ``tIME``...) se elimina.
    """

    jpeg_quality: int = 98
    jpeg_subsampling: int = 0
    min_psnr_db: float = 40.0
    preserved_png_chunks: frozenset[bytes] = field(
        default=frozenset(
            {
                b"IHDR",
                b"PLTE",
                b"IDAT",
                b"IEND",
                b"tRNS",
                b"gAMA",
                b"cHRM",
                b"sRGB",
                b"iCCP",
                b"sBIT",
                b"pHYs",
            }
        )
    )


SANITIZE_SETTINGS: Final[SanitizeSettings] = SanitizeSettings()


@dataclass(frozen=True)
class CalibrationSettings:
    """Parámetros de la calibración posterior (*Temperature Scaling*).

    Attributes:
        ece_bins: Número de intervalos de confianza para ECE, MCE y diagramas
            de fiabilidad.
        temperature_min: Cota inferior de T. Evita que una validación separable
            (exactitud del 100 %) lleve T hacia 0 y sature las probabilidades.
        temperature_max: Cota superior de T. Evita aplanar las probabilidades
            hasta la distribución uniforme si la validación es muy ruidosa.
        tau_grid_min: Menor umbral de rechazo τ evaluado.
        tau_grid_max: Mayor umbral de rechazo τ evaluado.
        tau_grid_points: Número de umbrales de la rejilla.
        target_selective_accuracy: Exactitud selectiva mínima exigida para elegir τ.
        fallback_min_coverage: Cobertura mínima si ningún τ alcanza el objetivo.
        tau_floor_quantile: Cuantil de la confianza de validación que actúa de
            suelo de τ. Es la cola que la corrección de Bonferroni asigna a la
            barrera de confianza (abstención total de 0,05 entre dos barreras):
            0,025 equivale a una cobertura de validación del 97,5 %.
    """

    ece_bins: int = 15
    temperature_min: float = 0.05
    temperature_max: float = 10.0
    tau_grid_min: float = 0.30
    tau_grid_max: float = 0.99
    tau_grid_points: int = 70
    target_selective_accuracy: float = 0.95
    fallback_min_coverage: float = 0.50
    tau_floor_quantile: float = 0.025


CALIBRATION_SETTINGS: Final[CalibrationSettings] = CalibrationSettings()


# Preprocesado de desacoplamiento y puerta de seguridad: los valores viven en los
# módulos compartidos con el cuaderno y aquí se reexportan como configuración.
DECONFOUNDING: Final[DeconfoundingSettings] = DECONFOUNDING_SETTINGS
SAFETY_ALPHA_TOTAL: Final[float] = TOTAL_ABSTENTION_ALPHA
STATISTICS_RESAMPLES: Final[int] = BOOTSTRAP_RESAMPLES
STATISTICS_CONFIDENCE: Final[float] = CONFIDENCE_LEVEL

MODEL_DIR_ENV: Final[str] = "TFM_MODEL_DIR"
POOL_SIZE_ENV: Final[str] = "TFM_POOL_SIZE"
TORCH_THREADS_ENV: Final[str] = "TFM_TORCH_THREADS"
RATE_LIMIT_ENV: Final[str] = "TFM_RATE_LIMIT_REQUESTS"
TRUST_PROXY_HEADERS_ENV: Final[str] = "TFM_TRUST_PROXY_HEADERS"
TRUTHY_ENV_VALUES: Final[frozenset[str]] = frozenset({"1", "true", "yes", "si"})
CHECKPOINT_FILENAME: Final[str] = "mejor_modelo.pth"
CALIBRATION_FILENAME: Final[str] = "calibracion_temperatura.json"
METADATA_FILENAME: Final[str] = "metadatos_modelo.json"
SAFETY_GATE_FILENAME: Final[str] = "puerta_seguridad.json"
LATENT_STATISTICS_FILENAME: Final[str] = "estadisticos_latentes.npz"
DEFAULT_MAX_POOL_SIZE: Final[int] = 2


def default_pool_size() -> int:
    """Tamaño por defecto del grupo de predictores: ``min(2, núcleos de CPU)``."""
    return min(DEFAULT_MAX_POOL_SIZE, os.cpu_count() or 1)


def _non_negative_int_from_environment(name: str) -> int | None:
    """Lee un entero no negativo de una variable de entorno (0 desactiva la función).

    Args:
        name: Nombre de la variable.

    Returns:
        El valor, o ``None`` si la variable no está definida.

    Raises:
        ValueError: Si el valor no es un entero mayor o igual que cero.
    """
    raw = os.environ.get(name)
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 0:
        raise ValueError(f"La variable {name} debe ser un entero no negativo, no «{raw}»")
    return value


def _positive_int_from_environment(name: str) -> int | None:
    """Lee un entero positivo de una variable de entorno.

    Args:
        name: Nombre de la variable.

    Returns:
        El valor, o ``None`` si la variable no está definida.

    Raises:
        ValueError: Si el valor no es un entero positivo.
    """
    raw = os.environ.get(name)
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f"La variable {name} debe ser un entero positivo, no «{raw}»")
    return value

# Etiquetas legibles de las clases supervisadas que se muestran al usuario.
CLASS_DISPLAY_NAMES: Final[dict[str, str]] = {
    "sana": "Hoja sana",
    "mildiu": "Mildiu",
    "oidio": "Oídio",
    "yesca": "Yesca",
}


@dataclass(frozen=True)
class InferenceSettings:
    """Parámetros del servicio de inferencia y de la API.

    Attributes:
        model_dir: Directorio con el modelo exportado. Se puede sustituir con
            la variable de entorno ``TFM_MODEL_DIR`` (útil en las pruebas).
        web_dir: Directorio de la aplicación web estática.
        max_upload_bytes: Tamaño máximo admitido de la imagen subida.
        multipart_overhead_bytes: Margen para las cabeceras y los campos del
            formulario multipart al limitar el tamaño del cuerpo completo.
        max_image_pixels: Máximo de píxeles decodificables; protege frente a
            imágenes comprimidas que se expanden de forma desmesurada.
        max_aspect_ratio: Proporción máxima entre el lado largo y el corto.
        min_side_px: Lado mínimo admitido.
        allowed_mime_types: Tipos MIME aceptados en la subida.
        allowed_formats: Formatos reales (según PIL) aceptados tras decodificar.
        yesca_note_probability: Probabilidad calibrada de yesca a partir de la
            cual se muestra el aviso agronómico aunque no sea la clase final.
        xai_image_weight: Peso de la imagen original al mezclarla con el mapa
            de calor (``show_cam_on_image``).
        png_compress_level: Nivel de compresión zlib de las vistas PNG.
        pool_size: Instancias independientes de modelo y Grad-CAM que atienden
            peticiones en paralelo.
        pool_wait_timeout_s: Espera máxima (s) de una petición por una instancia
            libre antes de responder 503.
        torch_threads: Hilos intraoperador de PyTorch por proceso; ``None``
            conserva el valor por defecto de la biblioteca.
        rate_limit_requests: Diagnósticos máximos por dirección IP y ventana;
            ``0`` desactiva el límite.
        rate_limit_window_s: Duración (s) de la ventana deslizante del límite.
        rate_limit_max_tracked: Direcciones IP que se recuerdan a la vez en
            memoria; acota el uso de memoria frente a un barrido de IP.
        trust_proxy_headers: Si es ``True``, el límite de tasa identifica al
            cliente por el último valor de ``X-Forwarded-For`` (el que añade el
            proxy de confianza más cercano). Por defecto es ``False``: una
            cabecera enviada directamente por el cliente es falsificable y
            permitiría eludir el límite rotando direcciones inventadas.
    """

    model_dir: Path
    web_dir: Path
    max_upload_bytes: int = 10 * 1024 * 1024
    multipart_overhead_bytes: int = 64 * 1024
    max_image_pixels: int = 50_000_000
    max_aspect_ratio: float = 8.0
    min_side_px: int = 32
    allowed_mime_types: frozenset[str] = frozenset(
        {"image/jpeg", "image/png", "image/webp"}
    )
    allowed_formats: frozenset[str] = frozenset({"JPEG", "PNG", "WEBP"})
    yesca_note_probability: float = 0.10
    xai_image_weight: float = 0.5
    png_compress_level: int = 3
    pool_size: int = field(default_factory=default_pool_size)
    pool_wait_timeout_s: float = 30.0
    torch_threads: int | None = None
    rate_limit_requests: int = 30
    rate_limit_window_s: float = 60.0
    rate_limit_max_tracked: int = 10_000
    trust_proxy_headers: bool = False

    @classmethod
    def from_environment(cls) -> InferenceSettings:
        """Construye la configuración leyendo las variables de entorno.

        ``TFM_MODEL_DIR`` sustituye al directorio del modelo, ``TFM_POOL_SIZE``
        al tamaño del grupo de predictores y ``TFM_TORCH_THREADS`` a los hilos
        de PyTorch de cada proceso.
        """
        override = os.environ.get(MODEL_DIR_ENV)
        pool_size = _positive_int_from_environment(POOL_SIZE_ENV)
        return cls(
            model_dir=Path(override) if override else PATHS.model_dir,
            web_dir=PATHS.web_dir,
            pool_size=pool_size if pool_size is not None else default_pool_size(),
            torch_threads=_positive_int_from_environment(TORCH_THREADS_ENV),
            rate_limit_requests=(
                rate_limit
                if (rate_limit := _non_negative_int_from_environment(RATE_LIMIT_ENV)) is not None
                else cls.rate_limit_requests
            ),
            trust_proxy_headers=os.environ.get(TRUST_PROXY_HEADERS_ENV, "").strip().lower()
            in TRUTHY_ENV_VALUES,
        )
