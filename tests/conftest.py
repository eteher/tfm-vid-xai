"""Fixtures compartidas por las pruebas de inferencia y de la API."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import PATHS, InferenceSettings
from src.inference.predictor import Predictor

# Fotografías de campo de referencia (test externo; solo inferencia).
CONCLUSIVE_SAMPLE = "sana/sana_lote3_01.jpg"
# Imagen OOD que la puerta dual rechaza por baja confianza y por atipicidad latente.
ABSTAINED_SAMPLE = "ood_no_foliar/granizo/granizo_lote3_03.jpg"
YESCA_SAMPLE = "yesca/Yesca_5.jpeg"


def field_image(relative_path: str) -> bytes:
    """Lee los bytes de una fotografía de ``datos/campo_espana_2026/``."""
    return (PATHS.field_data_dir / relative_path).read_bytes()


def field_image_path(relative_path: str) -> Path:
    """Ruta de una fotografía de ``datos/campo_espana_2026/``."""
    return PATHS.field_data_dir / relative_path


@pytest.fixture(scope="session")
def settings() -> InferenceSettings:
    """Configuración de inferencia con el modelo exportado real."""
    return dataclasses.replace(InferenceSettings.from_environment(), rate_limit_requests=0)


@pytest.fixture(scope="session")
def predictor(settings: InferenceSettings) -> Predictor:
    """Predictor con el punto de control real, cargado una sola vez."""
    return Predictor.load(settings)


@pytest.fixture(scope="session")
def client(settings: InferenceSettings) -> Iterator[TestClient]:
    """Cliente de pruebas con el ciclo de vida (lifespan) activo."""
    with TestClient(create_app(settings)) as test_client:
        yield test_client
