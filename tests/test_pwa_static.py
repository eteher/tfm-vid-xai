"""Comprobaciones estáticas de la PWA: cola sin conexión, caché y referencia bibliográfica."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

WEB_DIR = Path(__file__).resolve().parents[1] / "src" / "web"
FORBIDDEN_PATTERNS = (r"console\.log\(.*(?:exif|gps)", r"localStorage\.setItem\(.*imagen")


def read(relative: str) -> str:
    return (WEB_DIR / relative).read_text(encoding="utf-8")


def test_queue_uses_indexeddb_store_cola_campo() -> None:
    queue = read("js/cola.js")
    assert "cola_campo" in queue and "indexedDB" in queue
    for function in ("encolar", "listarCola", "eliminarDeCola", "vaciarCola", "contarCola"):
        assert re.search(rf"export (?:async )?function {function}\b", queue), function


def test_offline_message_and_actions_are_present() -> None:
    assert "Guardada en cola local sin conexión (pendiente de diagnóstico)" in read("app.js")
    html = read("index.html")
    for identifier in ("nota-captura", "cola-procesar", "cola-vaciar", "cola-resultados"):
        assert f'id="{identifier}"' in html


def test_queue_flush_is_guarded_against_concurrent_runs() -> None:
    app = read("app.js")
    guard = app.index("if (procesandoCola || ocupado) return;")
    assert app.index("procesandoCola = true;") > guard
    body = app[guard : app.index("async function vaciarPendientes")]
    assert "await" not in body.split("procesandoCola = true;")[0], "el cerrojo debe activarse antes de await"
    assert "finally" in body and "procesandoCola = false;" in body
    assert "reclamarCaptura(pendiente.id)" in app
    assert app.index("reclamarCaptura(pendiente.id)") < app.index("diagnosticar(captura.blob")
    queue = read("js/cola.js")
    claim = queue[queue.index("export async function reclamarCaptura") : queue.index("export async function liberarCaptura")]
    assert claim.count('transaction(ALMACEN_COLA, "readwrite")') == 1, "get y put en una sola transacción"


def test_service_worker_precaches_queue_module_and_listens_for_sync() -> None:
    worker = read("sw.js")
    assert '"js/cola.js"' in worker
    assert 'addEventListener("sync"' in worker


def test_ui_cites_dharrao_et_al_2025_for_ngld() -> None:
    assert "Dharrao, M., Dharrao, D., Sonawane, R. y Zade, N. (2025)" in read("js/vista.js")


def test_client_side_canvas_sanitization_is_kept() -> None:
    assert 'createElement("canvas")' in read("js/imagen.js")


@pytest.mark.parametrize("pattern", FORBIDDEN_PATTERNS)
def test_web_does_not_log_or_store_raw_payloads(pattern: str) -> None:
    for path in WEB_DIR.rglob("*.js"):
        assert not re.search(pattern, path.read_text(encoding="utf-8"), re.IGNORECASE), path.name


def test_capture_guidance_mentions_adaxial_and_abaxial_protocol() -> None:
    html = read("index.html")
    for fragment in ("haz", "envés", "Plasmopara viticola", "Colomerus vitis", "magnesio", "GLRaV"):
        assert fragment in html, fragment
