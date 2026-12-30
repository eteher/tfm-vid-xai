"""Pruebas del grupo de predictores y del despachador concurrente."""

from __future__ import annotations

import itertools
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import anyio
import pytest
from fastapi.testclient import TestClient

from src.api.concurrency import InferenceDispatcher
from src.inference.pool import PoolExhaustedError, PredictorPool
from tests.conftest import CONCLUSIVE_SAMPLE, field_image

WORK_SECONDS = 0.05


class FakePredictor:
    """Predictor de pega que detecta usos simultáneos de una misma instancia."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.inside = 0
        self.max_inside = 0
        self.calls = 0
        self._lock = threading.Lock()

    def predict(self, data: bytes, include_xai: bool = True) -> str:
        with self._lock:
            self.inside += 1
            self.max_inside = max(self.max_inside, self.inside)
            self.calls += 1
        time.sleep(WORK_SECONDS)
        with self._lock:
            self.inside -= 1
        return self.name


def make_pool(size: int, timeout_s: float = 5.0) -> tuple[PredictorPool, list[FakePredictor]]:
    fakes = [FakePredictor(f"p{index}") for index in range(size)]
    pool: Any = PredictorPool(fakes, timeout_s)  # type: ignore[arg-type]
    return pool, fakes


def test_pool_requires_at_least_one_predictor() -> None:
    with pytest.raises(ValueError):
        PredictorPool([], 1.0)


def test_concurrent_checkouts_never_share_an_instance() -> None:
    pool, fakes = make_pool(3)
    with ThreadPoolExecutor(max_workers=12) as executor:
        list(executor.map(lambda _: pool.predict(b"x"), range(60)))
    assert all(fake.max_inside == 1 for fake in fakes)
    assert sum(fake.calls for fake in fakes) == 60
    assert pool.idle == pool.size == 3


def test_instance_is_returned_after_an_error() -> None:
    pool, _ = make_pool(1)
    with pytest.raises(RuntimeError, match="fallo"), pool.checkout():
        raise RuntimeError("fallo")
    assert pool.idle == 1


def test_exhausted_pool_raises_after_timeout() -> None:
    pool, _ = make_pool(1, timeout_s=0.05)
    with pool.checkout(), pytest.raises(PoolExhaustedError), pool.checkout():
        pass


def test_dispatcher_runs_in_parallel_without_blocking_the_event_loop() -> None:
    pool, fakes = make_pool(2)
    dispatcher = InferenceDispatcher(pool, wait_timeout_s=5.0)
    ticks: list[float] = []

    async def heartbeat(stop: anyio.Event) -> None:
        while not stop.is_set():
            ticks.append(time.perf_counter())
            await anyio.sleep(0.005)

    async def scenario() -> float:
        stop = anyio.Event()
        started = time.perf_counter()
        async with anyio.create_task_group() as group:
            group.start_soon(heartbeat, stop)
            async with anyio.create_task_group() as workers:
                for _ in range(8):
                    workers.start_soon(dispatcher.predict, b"x", False)
            stop.set()
        return time.perf_counter() - started

    elapsed = anyio.run(scenario)
    assert all(fake.max_inside == 1 for fake in fakes)
    assert sum(fake.calls for fake in fakes) == 8
    assert elapsed < 8 * WORK_SECONDS * 0.8, "con dos instancias debe haber paralelismo"
    gaps = [later - earlier for earlier, later in itertools.pairwise(ticks)]
    assert max(gaps) < 4 * WORK_SECONDS, "el bucle de eventos no debe bloquearse"


def test_dispatcher_rejects_when_saturated() -> None:
    pool, _ = make_pool(1)
    dispatcher = InferenceDispatcher(pool, wait_timeout_s=0.02)

    async def scenario() -> int:
        rejected = 0

        async def call() -> None:
            nonlocal rejected
            try:
                await dispatcher.predict(b"x", False)
            except PoolExhaustedError:
                rejected += 1

        async with anyio.create_task_group() as group:
            for _ in range(6):
                group.start_soon(call)
        return rejected

    assert anyio.run(scenario) >= 1


def test_api_serves_parallel_requests_consistently(client: TestClient) -> None:
    data = field_image(CONCLUSIVE_SAMPLE)

    def post(_: int) -> dict[str, Any]:
        response = client.post("/api/diagnosticar", files={"archivo": ("hoja.jpg", data, "image/jpeg")})
        assert response.status_code == 200
        return response.json()

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(post, range(6)))
    assert len({round(result["confianza"], 6) for result in results}) == 1
    health = client.get("/api/salud").json()
    assert health["instancias"] >= 1
