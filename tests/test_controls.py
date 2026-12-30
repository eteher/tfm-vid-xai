"""Pruebas de las funciones de los controles adicionales (sin entrenar ni cargar datos)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from sklearn.calibration import calibration_curve  # noqa: F401  (disponibilidad de sklearn)
from sklearn.preprocessing import StandardScaler  # noqa: F401

from src.calibration.metrics import compute_ece
from src.calibration.temperature import fit_temperature
from src.evaluation.controls import (
    GLCM_PROPERTY_NAMES,
    HISTOGRAM_BINS,
    CostModel,
    binned_ece,
    class_threshold_outcome,
    classical_features,
    color_histogram_features,
    crop_to_foliage,
    default_cost_model,
    false_negative_rate,
    fit_weighted_temperature,
    foliar_bbox,
    glcm_features,
    inverse_frequency_weights,
    mask_out_foliage,
    per_class_calibration,
    prediction_agreement,
    rgb_to_lab,
    select_class_thresholds,
    simulate_canvas_pipeline,
    softmax_temperature,
)

CLASSES = ("sana", "mildiu", "oidio", "yesca")
SEED = 3


def noisy_logits(count: int = 400, accuracy: float = 0.85) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    labels = rng.choice(4, size=count, p=[0.5, 0.2, 0.2, 0.1])
    logits = rng.normal(0.0, 1.0, size=(count, 4))
    correct = rng.random(count) < accuracy
    boost = np.where(correct, 4.0, 1.5)
    logits[np.arange(count), np.where(correct, labels, (labels + 1) % 4)] += boost
    return logits, labels


def test_lab_conversion_reference_colours() -> None:
    white = rgb_to_lab(np.full((1, 1, 3), 255, dtype=np.uint8))[0, 0]
    black = rgb_to_lab(np.zeros((1, 1, 3), dtype=np.uint8))[0, 0]
    red = rgb_to_lab(np.array([[[255, 0, 0]]], dtype=np.uint8))[0, 0]
    assert white == pytest.approx([100.0, 0.0, 0.0], abs=0.05)
    assert black == pytest.approx([0.0, 0.0, 0.0], abs=0.05)
    assert red == pytest.approx([53.24, 80.09, 67.20], abs=0.1)


def test_feature_vector_has_expected_length_and_histograms_sum_to_one() -> None:
    image = Image.fromarray(np.random.default_rng(SEED).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    histograms = color_histogram_features(image)
    assert histograms.shape == (6 * HISTOGRAM_BINS,)
    assert histograms.reshape(6, HISTOGRAM_BINS).sum(axis=1) == pytest.approx(np.ones(6))
    assert classical_features(image).shape == (6 * HISTOGRAM_BINS + len(GLCM_PROPERTY_NAMES),)


def test_glcm_of_flat_and_noisy_images() -> None:
    flat = glcm_features(np.full((32, 32), 100, dtype=np.uint8))
    assert flat[0] == 0.0 and flat[1] == 0.0
    assert flat[2] == pytest.approx(1.0) and flat[3] == pytest.approx(1.0)
    noisy = glcm_features(np.random.default_rng(SEED).integers(0, 255, (64, 64), dtype=np.uint8))
    assert noisy[0] > 10.0 and noisy[3] < 0.1 and abs(noisy[4]) < 0.1


def test_canvas_simulation_limits_size_and_changes_pixels_slightly() -> None:
    rng = np.random.default_rng(SEED)
    image = Image.fromarray(rng.integers(0, 255, (1500, 2000, 3), dtype=np.uint8))
    result = simulate_canvas_pipeline(image)
    assert max(result.size) == 1024 and result.size == (1024, 768)
    small = Image.new("RGB", (256, 256), (10, 120, 10))
    same_size = simulate_canvas_pipeline(small)
    assert same_size.size == (256, 256)
    assert np.abs(np.asarray(same_size).astype(int) - np.asarray(small).astype(int)).max() <= 4


def test_background_only_removes_leaf_pixels() -> None:
    image = Image.new("RGB", (40, 40), (110, 85, 60))
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:30, 10:30] = True
    ImageDraw.Draw(image).rectangle((10, 10, 29, 29), fill=(40, 150, 40))
    result = np.asarray(mask_out_foliage(image, mask))
    assert tuple(result[20, 20]) == (128, 128, 128) and tuple(result[2, 2]) == (110, 85, 60)


def test_foliar_bbox_and_crop() -> None:
    mask = np.zeros((50, 60), dtype=bool)
    mask[10:20, 30:45] = True
    assert foliar_bbox(mask) == (30, 10, 45, 20)
    assert foliar_bbox(mask, 5) == (25, 5, 50, 25)
    assert foliar_bbox(np.zeros((5, 5), dtype=bool)) is None
    image = Image.new("RGB", (60, 50))
    assert crop_to_foliage(image, lambda _: mask).size == (15, 10)
    assert crop_to_foliage(image, lambda _: np.zeros((50, 60), dtype=bool)).size == (60, 50)


def test_prediction_agreement() -> None:
    first = np.array([[0.9, 0.1], [0.2, 0.8]])
    second = np.array([[0.7, 0.3], [0.6, 0.4]])
    result = prediction_agreement(first, second)
    assert result["agreement"] == 0.5
    assert result["max_delta"] == pytest.approx(0.4)
    with pytest.raises(ValueError):
        prediction_agreement(first, second[:1])


def test_unweighted_temperature_matches_project_implementation() -> None:
    logits, labels = noisy_logits()
    reference = fit_temperature(logits, labels, 0.05, 10.0)
    assert fit_weighted_temperature(logits, labels, None, 0.05, 10.0) == pytest.approx(
        reference, rel=1e-3
    )
    uniform = np.ones(4)
    assert fit_weighted_temperature(logits, labels, uniform, 0.05, 10.0) == pytest.approx(
        reference, rel=1e-3
    )


def test_inverse_frequency_weights_balance_classes() -> None:
    labels = np.array([0] * 70 + [1] * 20 + [2] * 5 + [3] * 5)
    weights = inverse_frequency_weights(labels, 4)
    assert (weights[labels].reshape(-1)[:0].size) == 0
    totals = [weights[index] * (labels == index).sum() for index in range(4)]
    assert totals == pytest.approx([25.0] * 4)


def test_weighted_temperature_differs_when_minorities_are_worse() -> None:
    logits, labels = noisy_logits(2000)
    minority = labels != 0
    logits[minority] = logits[minority] * 0.5
    plain = fit_weighted_temperature(logits, labels, None, 0.05, 10.0)
    weighted = fit_weighted_temperature(logits, labels, inverse_frequency_weights(labels, 4), 0.05, 10.0)
    assert weighted != pytest.approx(plain, rel=1e-3)
    assert 0.05 <= weighted <= 10.0


def test_binned_ece_matches_project_implementation() -> None:
    logits, labels = noisy_logits()
    probs = softmax_temperature(logits, 1.3)
    expected = compute_ece(probs, labels, 15)
    value = binned_ece(probs.max(axis=1), probs.argmax(axis=1) == labels, 15)
    assert value == pytest.approx(expected)
    assert math.isnan(binned_ece(np.array([]), np.array([], dtype=bool)))


def test_per_class_profile_counts_and_ranges() -> None:
    logits, labels = noisy_logits()
    probs = softmax_temperature(logits, 1.0)
    rows = per_class_calibration(probs, labels, CLASSES, tau=0.9)
    assert [row["clase"] for row in rows] == list(CLASSES)
    assert sum(row["n_verdaderas"] for row in rows) == len(labels)
    assert sum(row["n_predichas"] for row in rows) == len(labels)
    for row in rows:
        assert 0.0 <= row["ece_predichas"] <= 1.0
        assert 0.0 <= row["cobertura_selectiva"] <= 1.0
        assert 0.0 <= row["exactitud_selectiva"] <= 1.0


def test_cost_model_is_asymmetric_toward_missed_disease() -> None:
    cost = default_cost_model(CLASSES)
    healthy = CLASSES.index("sana")
    assert cost.error_cost[CLASSES.index("mildiu"), healthy] > cost.error_cost[healthy, CLASSES.index("mildiu")]
    assert cost.error_cost[CLASSES.index("oidio"), healthy] > cost.error_cost[CLASSES.index("yesca"), healthy]
    assert np.allclose(np.diag(cost.error_cost), 0.0)


def test_class_thresholds_do_not_increase_expected_cost() -> None:
    logits, labels = noisy_logits(3000, accuracy=0.88)
    probs = softmax_temperature(logits, 1.6)
    cost = default_cost_model(CLASSES)
    grid = np.linspace(0.3, 0.99, 70)
    thresholds = select_class_thresholds(probs, labels, cost, grid)
    assert thresholds.shape == (4,)
    healthy = CLASSES.index("sana")
    assert ((thresholds >= grid[0]) & (thresholds <= grid[-1])).all()
    global_tau = np.full(4, 0.9)
    tuned = class_threshold_outcome(probs, labels, thresholds, cost)
    baseline = class_threshold_outcome(probs, labels, global_tau, cost)
    assert tuned["mean_cost"] <= baseline["mean_cost"] + 1e-9
    assert false_negative_rate(probs, labels, thresholds, healthy) <= false_negative_rate(
        probs, labels, np.full(4, 0.3), healthy
    )


def test_threshold_selection_is_minimal_on_toy_case() -> None:
    probs = np.array([[0.9, 0.1], [0.6, 0.4], [0.55, 0.45]])
    labels = np.array([0, 1, 1])
    cost = CostModel(error_cost=np.array([[0.0, 1.0], [10.0, 0.0]]), abstention_cost=np.array([0.5, 0.5]))
    thresholds = select_class_thresholds(probs, labels, cost, np.array([0.5, 0.7, 0.95]))
    assert thresholds[0] == 0.7, "aceptar solo la predicción segura evita pagar 10 dos veces"


def test_controls_module_is_embedded_verbatim_in_notebooks() -> None:
    from tests.notebook_loader import NOTEBOOK_PATH, notebook_definitions

    source = ast.parse(Path("src/evaluation/controls.py").read_text(encoding="utf-8"))
    definitions = notebook_definitions(NOTEBOOK_PATH)
    for node in source.body:
        if isinstance(node, ast.FunctionDef):
            assert ast.dump(node) == ast.dump(definitions[node.name]), node.name


def test_anomaly_prior_keeps_thresholds_off_the_grid_edge() -> None:
    rng = np.random.default_rng(3)
    size = 600
    labels = rng.integers(0, 4, size)
    logits = rng.normal(size=(size, 4))
    logits[np.arange(size), labels] += 6.0
    probs = softmax_temperature(logits, 1.0)
    cost = default_cost_model(CLASSES)
    grid = np.linspace(0.3, 0.99, 70)
    plain = select_class_thresholds(probs, labels, cost, grid)
    regularised = select_class_thresholds(probs, labels, cost, grid, anomaly_prior=0.05)
    assert (plain == grid[0]).all(), "sin prior, la validación pura degenera al borde de la rejilla"
    assert (regularised > grid[0] + 0.1).all()
    assert (regularised < grid[-1]).all()
    assert regularised[CLASSES.index("sana")] >= regularised[CLASSES.index("mildiu")] - 1e-9


def test_anomaly_prior_is_validated() -> None:
    cost = default_cost_model(CLASSES)
    probs = np.array([[0.9, 0.1, 0.0, 0.0]])
    with pytest.raises(ValueError):
        select_class_thresholds(probs, np.array([0]), cost, np.array([0.5]), anomaly_prior=1.0)
