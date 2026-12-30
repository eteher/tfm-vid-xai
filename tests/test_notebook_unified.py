"""Validación estática del cuaderno de entrenamiento y evaluación."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from src.config import PATHS
from tests.notebook_loader import NOTEBOOK_PATH, SHELL_PREFIXES, load_notebook_objects

ROOT = Path(__file__).resolve().parents[1]
SHARED_MODULES = (
    "src/preprocessing/deconfounding.py",
    "src/calibration/safety_gate.py",
    "src/evaluation/statistics.py",
    "src/evaluation/controls.py",
)
REQUIRED_TABLES = (
    "tabla_auditoria_dhash_d4",
    "tabla_auditoria_dhash_d4_grupos",
    "tabla_ablacion_mitigacion_dominio",
    "tabla_comparativa_modelos",
    "tabla_metricas_por_semilla",
    "tabla_metricas_por_clase",
    "tabla_tests_estadisticos_modelos",
    "tabla_baselines_clasicos",
    "tabla_controles_negativos_preprocesado",
    "tabla_calibracion",
    "tabla_calibracion_ponderada_global",
    "tabla_calibracion_ponderada_por_clase",
    "tabla_puerta_dual_cobertura",
    "tabla_seguridad_clinica_puerta_dual",
    "tabla_umbrales_por_clase_coste",
    "tabla_fidelidad_xai",
    "tabla_diagnostico_fuente_activacion_fondo",
    "tabla_evaluacion_campo_dominio",
    "tabla_campo_matriz_confusion",
    "tabla_campo_por_canal",
    "tabla_benchmark_ood",
)
REQUIRED_FIGURES = (
    "figura_ablacion_mitigacion_dominio",
    "figura_baselines_clasicos",
    "figura_controles_negativos_preprocesado",
    "figura_calibracion_ponderada_por_clase",
    "figura_matriz_confusion_campo",
    "diagrama_fiabilidad",
    "umbral_rechazo_tau",
    "fidelidad_xai_deletion_insertion",
    "mapas_activacion_ejemplos",
    "diagnostico_fuente_activacion_fondo",
    "matriz_confusion_",
    "curvas_entrenamiento_",
)
REQUIRED_EXPORTS = (
    "mejor_modelo.pth",
    "calibracion_temperatura.json",
    "metadatos_modelo.json",
    "puerta_seguridad.json",
    "estadisticos_latentes.npz",
    "resultados_tfm",
)
FORBIDDEN_PATTERNS = (
    r"[A-Za-z]:\\Users",
    r"/home/[a-z]",
    r"/Users/[A-Za-z]",
    r"estef",
    r"@gmail\.",
    r"[Rr]evisor",
    r"[Tt]ribunal",
    r"[Ee]valuador",
    r"[Aa]uditor[ií]a externa",
    r"02_controles",
    r"cuaderno 02",
)
EXPECTED_HEADINGS = (
    "# Parte 4 · Calibración probabilística, puerta dual y análisis de costes",
    "## 4.1 Escalado por temperatura",
    "## 4.2 Umbral de rechazo τ",
    "## 4.3 Calibración ponderada por clase",
    "## 4.4 Puerta de seguridad dual en el espacio latente",
    "## 4.5 Umbrales por clase sensibles al coste",
    "# Parte 5 · Referencias clásicas y controles de preprocesado",
    "## 5.1 Configuración y conjuntos de prueba",
    "## 5.2 Clasificadores clásicos de color y textura",
    "## 5.3 Controles contrafactuales y sensibilidad del preprocesado",
    "## 3.1 Entrenamiento de las cuatro arquitecturas en cinco semillas",
    "## 7.1 Evaluación OOD intradominio y seguridad de la puerta dual",
    "## 7.2 Curvas ROC y aceptación por unidad física",
    "## 7.3 Desempeño en campo por clase, matriz de confusión y canal de captura",
)
RESIDUAL_MARKERS = (
    "modelos anteriores",
    "JSON anteriores",
    "versión anterior",
    "estructura anterior",
    "Cuaderno único",
    "no es el titular",
    "LEGACY_FIELD_DIRS",
    "LEGACY_CLASS_DIRS",
    "en silencio",
    "a ojo",
    "única fuente",
    "informa pero no decide",
    "La numeración de las partes",
    "verificadas con la API",
    "jamás",
    "sin cambios",
    "ninguna se omite",
)
SECTION_HEADING = re.compile(r"^#{2,3} (\d+)\.(\d+) ")
PART_TITLES = (
    "# Parte 1 · ",
    "# Parte 2 · ",
    "# Parte 3 · ",
    "# Parte 4 · ",
    "# Parte 5 · ",
    "# Parte 6 · ",
    "# Parte 7 · ",
    "# Parte 8 · ",
)


@pytest.fixture(scope="module")
def notebook() -> dict[str, Any]:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def code_cells(notebook: dict[str, Any]) -> list[str]:
    return [
        "".join(line for line in cell["source"] if not line.lstrip().startswith(SHELL_PREFIXES))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]


def code_text(notebook: dict[str, Any]) -> str:
    return "\n".join(code_cells(notebook))


def cell_index(notebook: dict[str, Any], snippet: str) -> int:
    hits = [
        position
        for position, cell in enumerate(notebook["cells"])
        if cell["cell_type"] == "code" and snippet in "".join(cell["source"])
    ]
    assert hits, snippet
    return hits[0]


def test_there_is_a_single_notebook() -> None:
    assert [path.name for path in sorted(PATHS.notebooks_dir.glob("*.ipynb"))] == [NOTEBOOK_PATH.name]


def test_cells_are_valid_unique_and_clean(notebook: dict[str, Any]) -> None:
    identifiers = [cell["id"] for cell in notebook["cells"]]
    assert len(identifiers) == len(set(identifiers))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
    for number, source in enumerate(code_cells(notebook), start=1):
        ast.parse(source, filename=f"celda-codigo-{number}")


def test_notebook_has_no_private_paths_or_meta_commentary() -> None:
    text = NOTEBOOK_PATH.read_text(encoding="utf-8")
    for pattern in FORBIDDEN_PATTERNS:
        assert not re.search(pattern, text), pattern


def test_parts_appear_in_chronological_order(notebook: dict[str, Any]) -> None:
    titles = [
        "".join(cell["source"]).splitlines()[0]
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    ]
    positions = [next(i for i, title in enumerate(titles) if title.startswith(prefix)) for prefix in PART_TITLES]
    assert positions == sorted(positions)


@pytest.mark.parametrize("artifact", REQUIRED_TABLES + REQUIRED_FIGURES + REQUIRED_EXPORTS)
def test_required_artifacts_are_produced(artifact: str, notebook: dict[str, Any]) -> None:
    assert artifact in code_text(notebook)


def test_execution_order_follows_the_dependencies(notebook: dict[str, Any]) -> None:
    order = [
        cell_index(notebook, "def prepare_field_dataset("),
        cell_index(notebook, "ABLATION_RUNS: dict[tuple[str, int], RunResult] = train_variant_runs"),
        cell_index(notebook, "DEPLOY_VARIANT: str = select_deployed_variant("),
        cell_index(notebook, "RUNS: dict[tuple[str, int], RunResult] = {}"),
        cell_index(notebook, "TEMPERATURE: float = fit_temperature("),
        cell_index(notebook, "GATE_THRESHOLDS: SafetyThresholds = calibrate_safety_thresholds("),
        cell_index(notebook, "COST_TABLE = pd.DataFrame(COST_ROWS)"),
        cell_index(notebook, "BASELINE_ROWS: list"),
        cell_index(notebook, "NEGATIVE_TABLE = pd.DataFrame(NEGATIVE_ROWS)"),
        cell_index(notebook, "FAITHFULNESS_ROWS"),
        cell_index(notebook, "OOD_TABLE = pd.DataFrame(roc_table_rows)"),
        cell_index(notebook, "def export_best_model("),
    ]
    assert order == sorted(order)


def test_benchmark_and_ablation_settings(notebook: dict[str, Any]) -> None:
    namespace = load_notebook_objects(
        ["Config"], {"dataclass": dataclass, "field": field, "Path": Path}
    )
    config = namespace["Config"]()
    assert tuple(config.seeds) == (42, 123, 456, 789, 2026)
    assert tuple(config.ablation_seeds) == (42, 123, 456)
    assert config.ablation_model == "efficientnet_b0"
    assert tuple(config.models) == (
        "mobilenetv2_100",
        "mobilenetv3_small_100",
        "efficientnet_b0",
        "resnet50",
    )
    assert config.alpha_total == pytest.approx(0.05)
    assert config.tau_floor_quantile == pytest.approx(config.alpha_total / 2)
    assert config.use_foliar_gate is False
    assert config.bootstrap_resamples == 5000


def test_variants_use_isotropic_letterbox(notebook: dict[str, Any]) -> None:
    text = code_text(notebook)
    for name in ("crudo_anisotropo", "isotropo_256", "isotropo_exg_256"):
        assert f'"{name}"' in text
    flags = re.search(r"VARIANT_ISOTROPIC: DeconfoundingFlags\((.*?)\n    \),", text, re.DOTALL)
    assert flags is not None
    assert "letterbox_square=True" in flags.group(1)
    assert "suppress_background=False" in flags.group(1)


def test_variant_selection_uses_validation_only(notebook: dict[str, Any]) -> None:
    namespace = load_notebook_objects(
        [
            "VARIANT_CRUDE",
            "VARIANT_ISOTROPIC",
            "VARIANT_ISOTROPIC_EXG",
            "VARIANT_PREFERENCE",
            "VariantSelectionStats",
            "select_deployed_variant",
        ],
        {
            "dataclass": dataclass,
            "Final": object,
            "Mapping": dict,
            "Config": object,
            "logger": __import__("logging").getLogger(),
        },
    )
    select = namespace["select_deployed_variant"]
    stats = namespace["VariantSelectionStats"]
    config = type(
        "Cfg",
        (),
        {
            "ablation_f1_tolerance": 0.01,
            "ablation_recall_tolerance": 0.02,
            "ablation_background_margin": 0.02,
            "ablation_max_foreground_loss": 0.02,
        },
    )()
    crude, isotropic, exg = "crudo_anisotropo", "isotropo_256", "isotropo_exg_256"
    base = {
        crude: stats(0.950, 0.94, 0.20, 0.0),
        isotropic: stats(0.950, 0.94, 0.10, 0.0),
        exg: stats(0.948, 0.94, 0.09, 0.01),
    }
    assert select(base, config) == isotropic, "la ExG no mejora lo suficiente el fondo"
    better = {**base, exg: stats(0.948, 0.94, 0.02, 0.01)}
    assert select(better, config) == exg
    mutilating = {**better, exg: stats(0.948, 0.94, 0.02, 0.30)}
    assert select(mutilating, config) == isotropic, "la ExG mutila el primer plano enfermo"
    weak_recall = {**better, exg: stats(0.948, 0.80, 0.02, 0.01)}
    assert select(weak_recall, config) == isotropic
    source = ast.get_source_segment(
        code_text(notebook), notebook_definition(notebook, "select_deployed_variant")
    )
    assert source is not None and "FIELD" not in source and "field" not in source.lower()


def notebook_definition(notebook: dict[str, Any], name: str) -> ast.FunctionDef:
    tree = ast.parse(code_text(notebook))
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


@pytest.mark.parametrize("module", SHARED_MODULES)
def test_shared_modules_are_embedded_verbatim(module: str, notebook: dict[str, Any]) -> None:
    source = ast.parse((ROOT / module).read_text(encoding="utf-8"))
    embedded = {
        node.name: node
        for node in ast.parse(code_text(notebook)).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    for node in source.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            assert ast.dump(node) == ast.dump(embedded[node.name]), node.name


def test_baselines_report_ood_false_acceptance_and_negative_controls(notebook: dict[str, Any]) -> None:
    text = code_text(notebook)
    for fragment in (
        "probability=True",
        "Falsa aceptación OOD",
        "OOD_SET_NGLD",
        "OOD_SET_FIELD_FOLIAR",
        "OOD_SET_FIELD_NON_FOLIAR",
        "simulate_canvas_pipeline",
        "build_background_only",
        "select_class_thresholds(\n    VAL_PROBS_DEPLOYED, VAL_LABELS, COST_MODEL, COST_GRID, CFG.anomaly_prior",
    ):
        assert fragment in text, fragment


def test_ood_benchmark_reports_every_score_for_every_comparison(notebook: dict[str, Any]) -> None:
    text = code_text(notebook)
    assert "assert scores_present == {SCORE_MSP, SCORE_ENERGY, SCORE_MAHALANOBIS}" in text
    for comparison in ("COMPARISON_NGLD", "COMPARISON_FIELD_FOLIAR", "COMPARISON_FIELD", "COMPARISON_CROSS_DOMAIN"):
        assert comparison in text


def test_field_cells_track_lots_and_channels(notebook: dict[str, Any]) -> None:
    text = code_text(notebook)
    for fragment in ("lote_origen", "FIELD_CHANNELS", "WhatsApp", "iPhone 12 Pro", '"imagenes": 69'):
        assert fragment in text, fragment


def test_gate_calibration_does_not_use_ood_or_field_data(notebook: dict[str, Any]) -> None:
    cell = notebook["cells"][cell_index(notebook, "GATE_THRESHOLDS: SafetyThresholds = calibrate_safety_thresholds(")]
    source = "".join(cell["source"])
    calibration = source[source.index("GATE_THRESHOLDS: SafetyThresholds") : source.index("logger.info(", source.index("GATE_THRESHOLDS: SafetyThresholds"))]
    for forbidden in ("FIELD", "OOD", "NGLD", "test"):
        assert forbidden not in calibration, forbidden
    assert "CFG.alpha_total" in calibration and "CFG.use_foliar_gate" in calibration


def test_export_records_gate_and_preprocessing_metadata(notebook: dict[str, Any]) -> None:
    text = code_text(notebook)
    assert '"preprocessing": DEPLOY_FLAGS.to_metadata()' in text
    assert "GATE_THRESHOLDS.to_dict()" in text
    assert "validation_abstention_target" in text


def markdown_cells(notebook: dict[str, Any]) -> list[str]:
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "markdown"]


def test_parts_4_and_5_have_the_expected_structure(notebook: dict[str, Any]) -> None:
    headings = [text.splitlines()[0] for text in markdown_cells(notebook)]
    for expected in EXPECTED_HEADINGS:
        assert expected in headings, expected
    positions = [headings.index(expected) for expected in EXPECTED_HEADINGS[:10]]
    assert positions == sorted(positions), "la Parte 4 precede a la Parte 5 y sus secciones van en orden"


def test_section_numbers_are_consecutive_within_each_part(notebook: dict[str, Any]) -> None:
    minors: dict[int, list[int]] = {}
    for text in markdown_cells(notebook):
        match = SECTION_HEADING.match(text.splitlines()[0])
        if match:
            minors.setdefault(int(match.group(1)), []).append(int(match.group(2)))
    assert sorted(minors) == list(range(9))
    for part, numbers in minors.items():
        assert numbers == list(range(1, len(numbers) + 1)), (part, numbers)


def test_code_comments_use_the_section_numbering(notebook: dict[str, Any]) -> None:
    text = code_text(notebook)
    assert not re.search(r"^# 1[0-9]\.[0-9]", text, re.MULTILINE)
    for label in ("# 7.1a", "# 7.1b", "# 7.1c"):
        assert label in text, label


def test_classical_baselines_compare_the_deployed_model_under_both_rules(notebook: dict[str, Any]) -> None:
    text = code_text(notebook)
    for fragment in (
        '(solo τ calibrado)',
        'desplegado (puerta dual)',
        "softmax_temperature(logits, TEMPERATURE)",
        "ALL_IMAGES_EQ[index].crop(ALL_EQ_BOXES[index])",
        "equalized.crop(box)",
        "load_equalized(path, CFG.equalized_side_px)",
    ):
        assert fragment in text, fragment
    assert "load_resized(path, CFG.image_size)" not in text.split("def internal_features")[1].split("BASELINES_TABLE")[0]


def test_negative_controls_use_calibrated_probabilities_and_tau(notebook: dict[str, Any]) -> None:
    cell = "".join(notebook["cells"][cell_index(notebook, "NEGATIVE_TABLE = pd.DataFrame(NEGATIVE_ROWS)")]["source"])
    assert "softmax_temperature(condition_logits(set_key, condition), TEMPERATURE)" in cell
    assert ">= TAU" in cell
    assert "REFERENCE_THRESHOLD" not in cell


def test_no_residual_markers_in_notebook_prose_or_source_modules(notebook: dict[str, Any]) -> None:
    prose = "\n".join(markdown_cells(notebook))
    for marker in RESIDUAL_MARKERS:
        assert marker not in prose, marker
    for path in sorted((ROOT / "src").rglob("*.py")):
        content = path.read_text(encoding="utf-8")
        for marker in RESIDUAL_MARKERS:
            assert marker not in content, (path.name, marker)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for marker in RESIDUAL_MARKERS:
        assert marker not in readme, marker
