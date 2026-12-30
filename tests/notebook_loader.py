"""Carga de funciones del cuaderno de Colab para probarlas sin ejecutarlo entero.

El cuaderno 01 es autocontenido (Colab no clona el repositorio), así que su
código no puede importarse como módulo. Este cargador analiza las celdas con
``ast``, extrae solo las definiciones pedidas y las ejecuta en un espacio de
nombres controlado por la prueba, sin descargar datos ni entrenar nada.
"""

from __future__ import annotations
import __future__

import ast
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from src.config import PATHS

NOTEBOOK_PATH = PATHS.notebooks_dir / "01_entrenamiento_comparativa_xai_colab.ipynb"
SHELL_PREFIXES = ("!", "%")


def notebook_definitions(path: Path = NOTEBOOK_PATH) -> dict[str, ast.stmt]:
    """Devuelve las funciones, clases y asignaciones de nivel superior del cuaderno.

    Args:
        path: Fichero ``.ipynb``.

    Returns:
        Nodo ``ast`` de cada definición, indexado por nombre.
    """
    notebook = json.loads(path.read_text(encoding="utf-8"))
    definitions: dict[str, ast.stmt] = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        lines = [
            line
            for line in cell["source"]
            if not line.lstrip().startswith(SHELL_PREFIXES)
        ]
        for node in ast.parse("".join(lines)).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                definitions[node.name] = node
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                definitions[node.target.id] = node
    return definitions


def load_notebook_objects(
    names: Iterable[str], namespace: dict[str, Any]
) -> dict[str, Any]:
    """Ejecuta las definiciones pedidas del cuaderno dentro de ``namespace``.

    Args:
        names: Nombres de funciones, clases o constantes, en orden de dependencia.
        namespace: Globales disponibles (módulos y dobles de prueba).

    Returns:
        El mismo ``namespace`` con las definiciones añadidas.

    Raises:
        KeyError: Si algún nombre no existe en el cuaderno.
    """
    definitions = notebook_definitions()
    module = ast.Module(body=[definitions[name] for name in names], type_ignores=[])
    code = compile(
        module,
        filename=str(NOTEBOOK_PATH),
        mode="exec",
        flags=__future__.annotations.compiler_flag,
        dont_inherit=True,
    )
    exec(code, namespace)  # noqa: S102 - código propio del repositorio
    return namespace
