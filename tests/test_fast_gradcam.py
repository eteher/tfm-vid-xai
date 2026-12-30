"""Equivalencia numérica y latencia del Grad-CAM nativo de una sola pasada."""

from __future__ import annotations

import copy
import time

import numpy as np
import pytest
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import scale_cam_image, show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.inference.predictor import Predictor
from src.xai.gradcam import FastGradCam, find_terminal_layer, normalize_and_upsample
from tests.conftest import CONCLUSIVE_SAMPLE, YESCA_SAMPLE, field_image

# Holgura para la variabilidad habitual de una CPU de sobremesa con Windows:
# la mediana en régimen estacionario ronda los 80 ms y el primer arranque en frío
# puede triplicarla.
LATENCY_BUDGET_MS = 350.0
WARMUP_RUNS = 3
TIMED_RUNS = 7


def reference_cam(
    predictor: Predictor, tensor: torch.Tensor, class_index: int
) -> tuple[np.ndarray, np.ndarray]:
    """Mapa 7×7 bruto y mapa final 224×224 de ``pytorch_grad_cam`` sobre un modelo aparte."""
    with predictor._lock, predictor._cam.suspended():
        model = copy.deepcopy(predictor._model)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    layer = find_terminal_layer(model, predictor._input_size)
    targets = [ClassifierOutputTarget(class_index)]
    with GradCAM(model=model, target_layers=[layer]) as cam:
        final = cam(input_tensor=tensor, targets=targets)[0]
        recorder = cam.activations_and_grads
        raw = cam.get_cam_image(
            tensor, layer, targets,
            recorder.activations[0].cpu().numpy(), recorder.gradients[0].cpu().numpy(), False,
        )
    return np.maximum(raw[0], 0.0), final


@pytest.mark.parametrize("sample", [CONCLUSIVE_SAMPLE, YESCA_SAMPLE])
def test_fast_cam_matches_pytorch_grad_cam(predictor: Predictor, sample: str) -> None:
    tensor, preview = predictor.preprocess(predictor.decode(field_image(sample)))
    with torch.no_grad():
        top_index = int(predictor._model(tensor).argmax(dim=1))
    reference_map, reference_final = reference_cam(predictor, tensor, top_index)
    logits, _, raw_map = predictor._forward(tensor, True)
    assert int(logits.argmax(dim=1)) == top_index
    reference_norm = scale_cam_image(reference_map[None])[0]
    fast_norm = (raw_map - raw_map.min()) / (1e-7 + (raw_map - raw_map.min()).max())
    cosine = float(
        (reference_norm * fast_norm).sum()
        / (np.linalg.norm(reference_norm) * np.linalg.norm(fast_norm))
    )
    assert cosine > 0.999
    assert float(np.abs(reference_map - raw_map).max()) < 1e-5
    assert float(np.abs(reference_norm - fast_norm).max()) < 1e-5

    expected_overlay = show_cam_on_image(
        preview.astype(np.float32) / 255.0,
        reference_final,
        use_rgb=True,
        image_weight=predictor._settings.xai_image_weight,
    )
    fast_overlay = predictor._cam.overlay(preview, raw_map, predictor._settings.xai_image_weight)
    assert fast_overlay.shape == expected_overlay.shape
    difference = np.abs(fast_overlay.astype(int) - expected_overlay.astype(int))
    # La paleta Jet analítica y la interpolación de torch difieren de las de
    # OpenCV en pocos niveles de 8 bits; la diferencia media debe ser mínima.
    assert difference.max() <= 12
    assert float(difference.mean()) < 1.0


def test_normalize_and_upsample_range() -> None:
    cam = normalize_and_upsample(np.random.default_rng(0).random((7, 7)).astype(np.float32), 224)
    assert cam.shape == (224, 224)
    assert 0.0 <= cam.min() and cam.max() <= 1.0


def test_logits_and_embedding_come_from_a_single_pass(predictor: Predictor) -> None:
    tensor, _ = predictor.preprocess(predictor.decode(field_image(CONCLUSIVE_SAMPLE)))
    with_xai = predictor._forward(tensor, True)
    without = predictor._forward(tensor, False)
    assert torch.allclose(with_xai[0], without[0], atol=1e-5)
    assert with_xai[1] is not None and with_xai[1].shape[-1] == 1280
    if without[1] is not None:
        assert torch.allclose(with_xai[1], without[1], atol=1e-5)
    assert without[2] is None
    with torch.no_grad():
        assert torch.allclose(with_xai[0], predictor._model(tensor), atol=1e-5)


def test_repeated_calls_do_not_leak_state(predictor: Predictor) -> None:
    data = field_image(CONCLUSIVE_SAMPLE)
    first = predictor.predict(data, True)
    second = predictor.predict(data, True)
    assert first.overlay_data_url == second.overlay_data_url
    assert predictor._cam._activation is None
    assert not predictor._cam._capturing


def test_clone_has_independent_hook(predictor: Predictor) -> None:
    clone = predictor.clone()
    assert clone._cam is not predictor._cam
    data = field_image(CONCLUSIVE_SAMPLE)
    assert clone.predict(data, True).overlay_data_url == predictor.predict(data, True).overlay_data_url
    assert isinstance(clone._cam, FastGradCam)


def test_total_latency_with_xai_is_within_budget(predictor: Predictor) -> None:
    data = field_image(CONCLUSIVE_SAMPLE)
    for _ in range(WARMUP_RUNS):
        predictor.predict(data, True)
    timings = []
    for _ in range(TIMED_RUNS):
        started = time.perf_counter()
        predictor.predict(data, True)
        timings.append((time.perf_counter() - started) * 1000.0)
    assert float(np.median(timings)) < LATENCY_BUDGET_MS


def test_production_xai_does_not_import_reference_libraries() -> None:
    import ast
    from pathlib import Path

    for name in ("gradcam.py",):
        tree = ast.parse((Path("src/xai") / name).read_text(encoding="utf-8"))
        imported = {
            alias.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        } | {
            (node.module or "").split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
        }
        assert not imported & {"cv2", "pytorch_grad_cam"}
