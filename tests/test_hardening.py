"""Límite de tasa por IP, telemetría anónima y definición del contenedor."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.middleware import RATE_LIMIT_DETAIL, SlidingWindowRateLimiter
from src.api.telemetry import DriftTelemetry
from src.config import RATE_LIMIT_ENV, InferenceSettings
from tests.conftest import ABSTAINED_SAMPLE, CONCLUSIVE_SAMPLE, field_image

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 3
WINDOW_S = 60.0


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def post(client: TestClient, sample: str = CONCLUSIVE_SAMPLE):
    return client.post(
        "/api/diagnosticar",
        files={"archivo": ("hoja.jpg", field_image(sample), "image/jpeg")},
        data={"incluir_xai": "false"},
    )


@pytest.fixture(scope="module")
def limited_client(settings: InferenceSettings):
    limited = dataclasses.replace(
        settings, rate_limit_requests=LIMIT, rate_limit_window_s=WINDOW_S, pool_size=1
    )
    with TestClient(create_app(limited)) as client:
        yield client


def test_sliding_window_admits_then_blocks_then_recovers() -> None:
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(2, 10.0, 100, clock)
    assert limiter.check("a") is None
    clock.now += 4
    assert limiter.check("a") is None
    assert limiter.check("a") == 6
    assert limiter.check("b") is None, "cada IP tiene su propia ventana"
    clock.now += 6
    assert limiter.check("a") is None


def test_limiter_bounds_tracked_clients() -> None:
    limiter = SlidingWindowRateLimiter(1, 10.0, 3, FakeClock())
    for index in range(10):
        limiter.check(f"ip{index}")
    assert len(limiter._hits) == 3


def test_api_returns_429_with_spanish_detail_and_retry_after(limited_client: TestClient) -> None:
    statuses = [post(limited_client).status_code for _ in range(LIMIT)]
    assert statuses == [200] * LIMIT
    blocked = post(limited_client)
    assert blocked.status_code == 429
    assert blocked.json() == {"detalle": RATE_LIMIT_DETAIL}
    assert 1 <= int(blocked.headers["retry-after"]) <= WINDOW_S
    assert blocked.headers["x-content-type-options"] == "nosniff"


def test_other_routes_are_not_rate_limited(limited_client: TestClient) -> None:
    assert all(limited_client.get("/api/salud").status_code == 200 for _ in range(LIMIT + 3))


def test_rate_limit_environment_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(RATE_LIMIT_ENV, "0")
    assert InferenceSettings.from_environment().rate_limit_requests == 0
    monkeypatch.setenv(RATE_LIMIT_ENV, "-1")
    with pytest.raises(ValueError):
        InferenceSettings.from_environment()


def test_telemetry_counters_and_privacy() -> None:
    telemetry = DriftTelemetry()
    assert telemetry.snapshot().inconclusive_rate == 0.0
    telemetry.record(True, (), 100.0)
    telemetry.record(False, ("baja confianza probabilística", "atipicidad latente o cambio de dominio"), 200.0)
    snapshot = telemetry.snapshot()
    assert (snapshot.total_queries, snapshot.conclusive, snapshot.inconclusive) == (2, 1, 1)
    assert snapshot.inconclusive_rate == pytest.approx(0.5)
    assert snapshot.mean_latency_ms == pytest.approx(150.0)
    assert sum(snapshot.abstentions_by_reason.values()) == 2


def test_health_exposes_drift_telemetry(client: TestClient) -> None:
    before = client.get("/api/salud").json()["telemetria"]
    post(client, CONCLUSIVE_SAMPLE)
    post(client, ABSTAINED_SAMPLE)
    after = client.get("/api/salud").json()["telemetria"]
    assert set(after) == {
        "total_consultas",
        "total_concluyentes",
        "total_no_concluyentes",
        "tasa_no_concluyente",
        "abstenciones_por_motivo",
        "latencia_media_ms",
    }
    assert after["total_consultas"] == before["total_consultas"] + 2
    assert after["total_concluyentes"] + after["total_no_concluyentes"] == after["total_consultas"]
    assert 0.0 <= after["tasa_no_concluyente"] <= 1.0


def test_rejected_images_do_not_count_as_queries(client: TestClient) -> None:
    before = client.get("/api/salud").json()["telemetria"]["total_consultas"]
    client.post("/api/diagnosticar", files={"archivo": ("x.jpg", b"no es una imagen", "image/jpeg")})
    assert client.get("/api/salud").json()["telemetria"]["total_consultas"] == before


def test_dockerfile_follows_the_deployment_contract() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    for fragment in (
        "FROM python:3.11-slim",
        "OMP_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "HEALTHCHECK",
        "/api/salud",
        "USER ",
        "uvicorn",
        "--workers",
    ):
        assert fragment in dockerfile, fragment
    assert "USER root" not in dockerfile
    assert '"--workers", "1"' in dockerfile
    assert "--proxy-headers" not in dockerfile.replace("--no-proxy-headers", "")
    assert "TFM_TRUST_PROXY_HEADERS=false" in dockerfile
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for excluded in ("datos/", "cuadernos/", "tests/", ".git"):
        assert excluded in ignore


def _forwarded_client(trust: bool, forwarded: str) -> TestClient:
    base = InferenceSettings.from_environment()
    settings = dataclasses.replace(
        base, rate_limit_requests=1, rate_limit_window_s=WINDOW_S, trust_proxy_headers=trust
    )
    return TestClient(create_app(settings))


def _post_with_forwarded(client: TestClient, forwarded: str) -> int:
    return client.post(
        "/api/diagnosticar",
        files={"archivo": ("x.jpg", b"no es una imagen", "image/jpeg")},
        headers={"X-Forwarded-For": forwarded},
    ).status_code


def test_forwarded_header_is_ignored_by_default() -> None:
    with _forwarded_client(False, "") as client:
        assert _post_with_forwarded(client, "10.0.0.1") != 429
        assert _post_with_forwarded(client, "10.0.0.2") == 429


def test_forwarded_header_is_used_only_when_trusted() -> None:
    with _forwarded_client(True, "") as client:
        assert _post_with_forwarded(client, "evil, 10.0.0.1") != 429
        assert _post_with_forwarded(client, "other, 10.0.0.2") != 429
        assert _post_with_forwarded(client, "x, 10.0.0.1") == 429


def test_trust_proxy_headers_defaults_to_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TFM_TRUST_PROXY_HEADERS", raising=False)
    assert InferenceSettings.from_environment().trust_proxy_headers is False
    monkeypatch.setenv("TFM_TRUST_PROXY_HEADERS", "true")
    assert InferenceSettings.from_environment().trust_proxy_headers is True


def test_field_guide_is_collapsed_by_default() -> None:
    import re

    html = (ROOT / "src" / "web" / "index.html").read_text(encoding="utf-8")
    guide = re.search(r'<details class="guia"[^>]*>', html)
    assert guide is not None
    assert "open" not in guide.group(0)
    assert "Haz y envés: qué ve el sistema y qué debe comprobar en campo" in html
