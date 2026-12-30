"""Pruebas de los endpoints de FastAPI con ``TestClient`` y el modelo real."""

from __future__ import annotations

import base64
import io
import json
import tempfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.config import CALIBRATION_FILENAME, PATHS, InferenceSettings
from tests.conftest import (
    ABSTAINED_SAMPLE,
    CONCLUSIVE_SAMPLE,
    YESCA_SAMPLE,
    field_image,
)

DIAGNOSE_URL = "/api/diagnosticar"
PROBABILITY_SUM_TOLERANCE = 1e-9
OVERSIZED_BODY_EXTRA_BYTES = 2 * 1024 * 1024
FORM_PADDING_BYTE = b"\x00"
MULTIPART_DEFAULT_SPOOL_BYTES = 1024 * 1024


def post_image(
    client: TestClient,
    payload: bytes,
    content_type: str = "image/jpeg",
    **extra: object,
):
    """Envía una imagen como ``multipart/form-data`` en el campo ``archivo``."""
    return client.post(
        DIAGNOSE_URL, files={"archivo": ("hoja", payload, content_type)}, **extra
    )


def test_health_reports_ready_model(client: TestClient) -> None:
    body = client.get("/api/salud").json()
    assert body["listo"] is True
    assert body["estado"] == "operativo"
    assert body["arquitectura"] == "efficientnet_b0"
    assert body["dispositivo"] in {"cpu", "cuda"}
    calibration = json.loads(
        (PATHS.model_dir / CALIBRATION_FILENAME).read_text(encoding="utf-8")
    )
    assert body["temperatura"] == pytest.approx(calibration["temperature"])
    assert body["umbral_rechazo"] == pytest.approx(calibration["tau"])


def test_model_card_exposes_metadata(client: TestClient) -> None:
    body = client.get("/api/modelo").json()
    assert body["arquitectura"] == "efficientnet_b0"
    assert body["clases"] == ["sana", "mildiu", "oidio", "yesca"]
    assert {"accuracy", "macro_f1", "ece_calibrated"} <= set(body["metricas_test"])
    assert {"auroc_ood", "fpr_at_95_tpr", "rejection_rate_at_tau"} <= set(
        body["benchmark_ood_agregado"]
    )
    assert "parameters" in body["eficiencia"]
    assert "enfermedad vascular de la madera" in body["aviso_agronomico"]
    assert all(
        source["license"] == "CC BY 4.0" for source in body["datos_entrenamiento"]
    )


def test_conclusive_diagnosis_with_xai(client: TestClient) -> None:
    response = post_image(client, field_image(CONCLUSIVE_SAMPLE))
    assert response.status_code == 200
    body = response.json()
    assert body["es_concluyente"] is True
    assert body["diagnostico"] == "Hoja sana"
    assert body["es_concluyente"] == (body["confianza"] >= body["umbral_rechazo"])
    total = sum(item["probabilidad"] for item in body["probabilidades"])
    assert total == pytest.approx(1.0, abs=PROBABILITY_SUM_TOLERANCE)
    assert [item["clase"] for item in body["probabilidades"]] == [
        "sana",
        "mildiu",
        "oidio",
        "yesca",
    ]
    for key in ("imagen_original", "imagen_superpuesta"):
        payload = body["xai"][key].removeprefix("data:image/png;base64,")
        with Image.open(io.BytesIO(base64.b64decode(payload, validate=True))) as image:
            assert image.format == "PNG"
            assert image.size == (224, 224)
    assert body["xai"]["clase_explicada"] == body["clase_candidata"]
    assert body["latencia_ms"]["total"] >= body["latencia_ms"]["inferencia"] > 0


def test_abstention_is_reported_as_inconclusive(client: TestClient) -> None:
    body = post_image(client, field_image(ABSTAINED_SAMPLE)).json()
    assert body["es_concluyente"] is False
    assert body["diagnostico"] == "No concluyente"
    assert body["confianza"] < body["umbral_rechazo"]
    assert body["clase_candidata"] in {"sana", "mildiu", "oidio", "yesca"}
    assert body["motivos_abstencion"] == [
        "baja confianza probabilística",
        "atipicidad latente o cambio de dominio",
    ]
    assert any("atípica" in aviso for aviso in body["avisos"])


def test_yesca_result_includes_vascular_disease_notice(client: TestClient) -> None:
    body = post_image(client, field_image(YESCA_SAMPLE)).json()
    assert body["clase_candidata"] == "yesca"
    assert any("enfermedad vascular de la madera" in aviso for aviso in body["avisos"])


def test_xai_can_be_disabled_by_form_field(client: TestClient) -> None:
    response = post_image(
        client, field_image(CONCLUSIVE_SAMPLE), data={"incluir_xai": "false"}
    )
    assert response.status_code == 200
    assert response.json()["xai"] is None
    assert response.json()["latencia_ms"]["xai"] == pytest.approx(0.0, abs=5.0)


def test_xai_can_be_disabled_by_query_parameter(client: TestClient) -> None:
    response = post_image(
        client, field_image(CONCLUSIVE_SAMPLE), params={"incluir_xai": "false"}
    )
    assert response.status_code == 200
    assert response.json()["xai"] is None


def test_empty_file_is_bad_request(client: TestClient) -> None:
    response = post_image(client, b"")
    assert response.status_code == 400
    assert response.json() == {"detalle": "El fichero está vacío."}


def test_non_image_bytes_are_unprocessable(client: TestClient) -> None:
    response = post_image(client, b"no es una imagen" * 64)
    assert response.status_code == 422
    assert "imagen válida" in response.json()["detalle"]


def test_unsupported_mime_type_is_rejected(client: TestClient) -> None:
    response = post_image(client, field_image(CONCLUSIVE_SAMPLE), "application/pdf")
    assert response.status_code == 415
    assert "no admitido" in response.json()["detalle"]


def test_oversized_file_is_payload_too_large(
    client: TestClient, settings: InferenceSettings
) -> None:
    response = post_image(client, FORM_PADDING_BYTE * (settings.max_upload_bytes + 1))
    assert response.status_code == 413
    assert "tamaño máximo" in response.json()["detalle"]


def test_oversized_body_is_rejected_before_parsing(
    client: TestClient, settings: InferenceSettings
) -> None:
    huge = FORM_PADDING_BYTE * (settings.max_upload_bytes + OVERSIZED_BODY_EXTRA_BYTES)
    response = post_image(client, huge)
    assert response.status_code == 413
    assert "detalle" in response.json()


def test_missing_file_field_is_unprocessable(client: TestClient) -> None:
    response = client.post(DIAGNOSE_URL, data={"incluir_xai": "true"})
    assert response.status_code == 422
    assert "archivo" in response.json()["detalle"]


def test_uploads_are_never_written_to_disk(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    rollovers: list[object] = []
    original = tempfile.SpooledTemporaryFile.rollover

    def recording_rollover(self: tempfile.SpooledTemporaryFile) -> None:
        rollovers.append(self)
        original(self)

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", recording_rollover)
    big_png = io.BytesIO()
    Image.effect_noise((1600, 1200), 60).convert("RGB").save(big_png, format="PNG")
    assert len(big_png.getvalue()) > MULTIPART_DEFAULT_SPOOL_BYTES
    response = post_image(client, big_png.getvalue(), "image/png")
    assert response.status_code == 200
    assert rollovers == []


def test_web_app_is_served_with_security_headers(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert 'lang="es"' in response.text
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == "no-cache"
    assert "default-src 'self'" in response.headers["content-security-policy"]


def test_api_responses_are_not_cacheable(client: TestClient) -> None:
    response = client.get("/api/salud")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize(
    "path",
    [
        "/manifest.webmanifest",
        "/sw.js",
        "/estilos.css",
        "/app.js",
        "/icono-192.svg",
        "/icono-512.svg",
    ],
)
def test_pwa_assets_are_available(client: TestClient, path: str) -> None:
    assert client.get(path).status_code == 200


def test_unknown_route_returns_spanish_json_error(client: TestClient) -> None:
    response = client.get("/api/inexistente")
    assert response.status_code == 404
    assert response.json() == {"detalle": "Recurso no encontrado."}


def test_abstention_response_carries_reasons(client: TestClient) -> None:
    data = field_image(ABSTAINED_SAMPLE)
    body = client.post(
        "/api/diagnosticar", files={"archivo": ("hoja.jpg", data, "image/jpeg")}
    ).json()
    assert not body["es_concluyente"]
    assert body["motivo_abstencion"] == body["motivos_abstencion"][0]


def test_conclusive_response_has_no_abstention_reason(client: TestClient) -> None:
    data = field_image(CONCLUSIVE_SAMPLE)
    body = client.post(
        "/api/diagnosticar", files={"archivo": ("hoja.jpg", data, "image/jpeg")}
    ).json()
    assert body["es_concluyente"]
    assert body["motivo_abstencion"] is None and body["motivos_abstencion"] == []


def test_health_reports_pool_size(client: TestClient) -> None:
    body = client.get("/api/salud").json()
    assert body["instancias"] >= 1
    assert isinstance(body["puerta_latente"], bool)
