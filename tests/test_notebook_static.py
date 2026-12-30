"""Validación estática del cuaderno 01 sin ejecutarlo (sintaxis, higiene y contrato)."""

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

REQUIRED_ARTIFACTS = (
    "tabla_comparativa_modelos",
    "tabla_tests_estadisticos_modelos",
    "tabla_fidelidad_xai",
    "tabla_ablacion_mitigacion_dominio",
    "figura_ablacion_mitigacion_dominio",
    "tabla_seguridad_clinica_puerta_dual",
    "tabla_benchmark_ood",
    '"benchmark_ood"',
    "benchmark_ood_estratificado",
)
FORBIDDEN_PATTERNS = (
    r"[A-Za-z]:\\Users",
    r"/home/[a-z]",
    r"/Users/[A-Za-z]",
    r"estef",
    r"@gmail\.",
    r"[Rr]evisor",
    r"[Aa]uditor[ií]a externa",
)
EXPECTED_SEEDS = (42, 123, 456, 789, 2026)


@pytest.fixture(scope="module")
def notebook_config() -> Any:
    """Instancia de ``Config`` del cuaderno con sus valores por defecto."""
    namespace = load_notebook_objects(
        ["Config"], {"dataclass": dataclass, "field": field, "Path": Path}
    )
    return namespace["Config"]()


@pytest.fixture(scope="module")
def notebook() -> dict[str, Any]:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def code_sources(notebook: dict[str, Any]) -> list[str]:
    return [
        "".join(
            line for line in cell["source"] if not line.lstrip().startswith(SHELL_PREFIXES)
        )
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]


def test_every_code_cell_is_valid_python(notebook: dict[str, Any]) -> None:
    for number, source in enumerate(code_sources(notebook), start=1):
        ast.parse(source, filename=f"celda-codigo-{number}")


def test_cells_have_unique_ids_and_no_stored_outputs(notebook: dict[str, Any]) -> None:
    identifiers = [cell["id"] for cell in notebook["cells"]]
    assert len(identifiers) == len(set(identifiers))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None


def test_notebook_has_no_local_paths_or_meta_commentary() -> None:
    text = NOTEBOOK_PATH.read_text(encoding="utf-8")
    for pattern in FORBIDDEN_PATTERNS:
        assert not re.search(pattern, text), f"patrón no permitido en el cuaderno: {pattern}"


@pytest.mark.parametrize("artifact", REQUIRED_ARTIFACTS)
def test_required_tables_and_figures_are_exported(
    artifact: str, notebook: dict[str, Any]
) -> None:
    assert artifact in "\n".join(code_sources(notebook))


def test_five_seeds_and_ablation_settings(notebook_config: Any) -> None:
    assert tuple(notebook_config.seeds) == EXPECTED_SEEDS
    assert notebook_config.ablation_model == "efficientnet_b0"
    assert notebook_config.bootstrap_resamples == 5000
    assert notebook_config.alpha_total == pytest.approx(0.05)


def test_ngld_reference_updated_in_notebook() -> None:
    text = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert "Dharrao, M., Dharrao, D., Sonawane, R." in text


def test_results_directory_keeps_documented_layout() -> None:
    assert Path(PATHS.notebooks_dir).name == "cuadernos"
