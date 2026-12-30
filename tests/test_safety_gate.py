"""Pruebas de la puerta de abstención dual (confianza, energía, Mahalanobis, lámina foliar)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import logsumexp
from sklearn.covariance import ledoit_wolf

from src.calibration.safety_gate import (
    REASON_LATENT_SHIFT,
    REASON_LOW_CONFIDENCE,
    REASON_LOW_FOLIAGE,
    SafetyThresholds,
    calibrate_safety_thresholds,
    evaluate_safety_gate,
    fit_latent_statistics,
    free_energy,
    ledoit_wolf_shrinkage,
    mahalanobis_min_distance,
    validation_joint_coverage,
)
from src.inference.predictor import Predictor
from tests.conftest import CONCLUSIVE_SAMPLE, field_image

SEED = 11
NUM_CLASSES = 3
DIMENSION = 8


def clustered_embeddings(per_class: int = 200) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    centres = rng.normal(0.0, 4.0, size=(NUM_CLASSES, DIMENSION))
    labels = np.repeat(np.arange(NUM_CLASSES), per_class)
    return centres[labels] + rng.normal(size=(len(labels), DIMENSION)), labels


def test_free_energy_matches_logsumexp_definition() -> None:
    logits = np.random.default_rng(SEED).normal(size=(10, 4)) * 5.0
    temperature = 1.7
    expected = -temperature * logsumexp(logits / temperature, axis=1)
    assert np.allclose(free_energy(logits, temperature), expected)


def test_free_energy_is_lower_for_larger_logits() -> None:
    assert free_energy(np.array([[10.0, 0.0]]), 1.0)[0] < free_energy(np.array([[1.0, 0.0]]), 1.0)[0]


def test_ledoit_wolf_matches_scikit_learn() -> None:
    centered = np.random.default_rng(SEED).normal(size=(120, 6))
    centered -= centered.mean(axis=0)
    assert ledoit_wolf_shrinkage(centered) == pytest.approx(ledoit_wolf(centered, assume_centered=True)[1])


def test_mahalanobis_separates_far_points() -> None:
    embeddings, labels = clustered_embeddings()
    statistics = fit_latent_statistics(embeddings, labels, NUM_CLASSES)
    inside = mahalanobis_min_distance(embeddings, statistics)
    outside = mahalanobis_min_distance(embeddings.mean(axis=0, keepdims=True) + 40.0, statistics)
    assert (inside >= 0).all()
    assert outside[0] > np.quantile(inside, 0.99)


def test_fit_rejects_missing_class() -> None:
    embeddings, labels = clustered_embeddings(20)
    with pytest.raises(ValueError):
        fit_latent_statistics(embeddings, labels, NUM_CLASSES + 1)


def test_thresholds_apply_bonferroni_split_and_roundtrip() -> None:
    rng = np.random.default_rng(SEED)
    energy, distance = rng.normal(size=4000), rng.random(4000) * 10
    thresholds = calibrate_safety_thresholds(0.9, energy, distance)
    assert thresholds.alpha_total == pytest.approx(0.05)
    assert thresholds.alpha_barrier == pytest.approx(0.025)
    assert not thresholds.use_foliar_gate
    # la barrera latente reparte su cola a partes iguales entre las dos puntuaciones
    assert np.mean(energy > thresholds.max_energy) == pytest.approx(0.0125, abs=0.004)
    assert np.mean(distance > thresholds.max_mahalanobis) == pytest.approx(0.0125, abs=0.004)
    assert SafetyThresholds.from_dict(thresholds.to_dict()) == thresholds


def test_joint_abstention_is_bounded_by_alpha_total() -> None:
    rng = np.random.default_rng(SEED)
    size = 5000
    confidence = np.clip(1.0 - rng.exponential(0.05, size), 0.0, 1.0)
    energy, distance = rng.normal(size=size), rng.random(size) * 10
    tau = float(np.quantile(confidence, 0.025))
    thresholds = calibrate_safety_thresholds(tau, energy, distance)
    outcome = evaluate_safety_gate(confidence, energy, distance, None, thresholds)
    assert 1.0 - validation_joint_coverage(outcome) <= 0.05 + 1e-9
    assert validation_joint_coverage(outcome) > 0.93


def test_foliar_fraction_is_informative_unless_gate_is_enabled() -> None:
    rng = np.random.default_rng(SEED)
    energy, distance, fraction = rng.normal(size=500), rng.random(500) * 10, rng.random(500)
    informative = calibrate_safety_thresholds(0.0, energy, distance, fraction)
    assert informative.min_foliar_fraction is not None
    assert not informative.use_foliar_gate
    tiny = np.full(500, 0.0)
    outcome = evaluate_safety_gate(np.ones(500), None, None, tiny, informative)
    assert outcome.accepted.all()
    enabled = calibrate_safety_thresholds(0.0, energy, distance, fraction, use_foliar_gate=True)
    assert enabled.alpha_barrier == pytest.approx(0.05 / 3)
    assert not evaluate_safety_gate(np.ones(500), None, None, tiny, enabled).accepted.any()
    with pytest.raises(ValueError):
        calibrate_safety_thresholds(0.0, energy, distance, None, use_foliar_gate=True)


def test_json_without_flag_activates_foliar_gate_when_minimum_is_present() -> None:
    with_minimum = SafetyThresholds.from_dict(
        {"tau": 0.9, "max_energy": -1.0, "max_mahalanobis": 5.0, "min_foliar_fraction": 0.2}
    )
    assert with_minimum.use_foliar_gate
    without_minimum = SafetyThresholds.from_dict({"tau": 0.9, "min_foliar_fraction": None})
    assert not without_minimum.use_foliar_gate


def test_mahalanobis_uses_one_tied_covariance() -> None:
    rng = np.random.default_rng(SEED)
    per_class = 400
    labels = np.repeat(np.arange(2), per_class)
    scales = np.array([1.0, 6.0])[labels, None]
    embeddings = rng.normal(size=(len(labels), DIMENSION)) * scales + labels[:, None] * 30.0
    statistics = fit_latent_statistics(embeddings, labels, 2)
    centred = embeddings - statistics.class_means[labels]
    pooled = centred.T @ centred / len(centred)
    shrunk = (1 - statistics.shrinkage) * pooled + statistics.shrinkage * np.trace(pooled) / DIMENSION * np.eye(DIMENSION)
    assert statistics.precision == pytest.approx(np.linalg.inv(shrunk))
    probe = embeddings[:5]
    manual = np.sqrt(
        np.min(
            [
                np.einsum("nd,de,ne->n", probe - mean, statistics.precision, probe - mean)
                for mean in statistics.class_means
            ],
            axis=0,
        )
    )
    assert mahalanobis_min_distance(probe, statistics) == pytest.approx(manual)


def test_gate_reports_reasons_in_canonical_order() -> None:
    thresholds = SafetyThresholds(
        tau=0.9, max_energy=-1.0, max_mahalanobis=5.0, min_foliar_fraction=0.2, use_foliar_gate=True
    )
    outcome = evaluate_safety_gate(
        np.array([0.95, 0.5, 0.95, 0.5]),
        np.array([-3.0, -3.0, 0.0, 0.0]),
        np.array([1.0, 1.0, 1.0, 9.0]),
        np.array([0.5, 0.5, 0.5, 0.05]),
        thresholds,
    )
    assert outcome.accepted.tolist() == [True, False, False, False]
    assert outcome.reasons(0) == ()
    assert outcome.reasons(1) == (REASON_LOW_CONFIDENCE,)
    assert outcome.reasons(2) == (REASON_LATENT_SHIFT,)
    assert outcome.reasons(3) == (REASON_LOW_CONFIDENCE, REASON_LATENT_SHIFT, REASON_LOW_FOLIAGE)


def test_gate_without_latent_scores_only_uses_tau() -> None:
    outcome = evaluate_safety_gate(
        np.array([0.95, 0.5]), None, None, None, SafetyThresholds(tau=0.9)
    )
    assert outcome.accepted.tolist() == [True, False]


def test_forward_head_logits_equal_model_output(predictor: Predictor) -> None:
    import torch

    tensor, _ = predictor.preprocess(predictor.decode(field_image(CONCLUSIVE_SAMPLE)))
    with torch.inference_mode():
        direct = predictor._model(tensor)
        features = predictor._model.forward_features(tensor)
        via_head = predictor._model.forward_head(features)
    assert torch.allclose(direct, via_head, atol=1e-5)
