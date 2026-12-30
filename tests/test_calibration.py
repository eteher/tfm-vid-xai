"""Pruebas de la calibración: Temperature Scaling, ECE, MCE y paridad con el cuaderno."""

from __future__ import annotations

import ast
import inspect
import logging

import numpy as np
import pytest
from numpy.typing import NDArray

from src.calibration import metrics, temperature
from src.calibration.metrics import (
    calibration_bins,
    compute_ece,
    compute_mce,
    negative_log_likelihood,
    softmax_with_temperature,
)
from src.calibration.temperature import fit_temperature
from src.config import CALIBRATION_SETTINGS
from tests.notebook_loader import notebook_definitions

T_MIN = CALIBRATION_SETTINGS.temperature_min
T_MAX = CALIBRATION_SETTINGS.temperature_max
N_BINS = CALIBRATION_SETTINGS.ece_bins
NUM_CLASSES = 4


def _synthetic_logits(
    true_temperature: float, samples: int, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Genera logits cuyas etiquetas siguen ``softmax(logits / true_temperature)``.

    Con etiquetas muestreadas del propio modelo, el estimador de máxima
    verosimilitud de T es consistente: debe recuperar ``true_temperature``.
    """
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 4.0, size=(samples, NUM_CLASSES))
    probs = softmax_with_temperature(logits, true_temperature)
    labels = np.array([rng.choice(NUM_CLASSES, p=row) for row in probs], dtype=np.int64)
    return logits, labels


@pytest.mark.parametrize("true_temperature", [0.5, 1.0, 2.5])
def test_fit_temperature_recovers_known_temperature(true_temperature: float) -> None:
    """El ajuste L-BFGS-B recupera la temperatura que generó los datos."""
    logits, labels = _synthetic_logits(true_temperature, samples=20_000, seed=7)
    fitted = fit_temperature(logits, labels, T_MIN, T_MAX)
    assert fitted == pytest.approx(true_temperature, rel=0.05)


def test_fit_temperature_keeps_identity_on_separable_validation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Con validación separable (100 % de acierto) T no se agudiza: se devuelve 1 y se avisa.

    La NLL decrece sin límite al reducir T, de modo que cualquier T < 1 que
    devolviera el optimizador sería un artefacto de su tolerancia y saturaría
    las probabilidades, anulando la puerta de abstención.
    """
    rng = np.random.default_rng(3)
    labels = rng.integers(0, NUM_CLASSES, size=500).astype(np.int64)
    logits = rng.normal(0.0, 0.5, size=(500, NUM_CLASSES))
    logits[np.arange(500), labels] += 6.0
    with caplog.at_level(logging.WARNING, logger=temperature.__name__):
        fitted = fit_temperature(logits, labels, T_MIN, T_MAX)
    assert fitted == 1.0
    assert any("separable" in record.getMessage() for record in caplog.records)


def test_fit_temperature_is_clamped_to_upper_bound(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Si el óptimo de máxima verosimilitud supera ``t_max``, T se queda en la cota y avisa."""
    logits, labels = _synthetic_logits(40.0, samples=4_000, seed=13)
    with caplog.at_level(logging.WARNING, logger=temperature.__name__):
        fitted = fit_temperature(logits, labels, T_MIN, T_MAX)
    assert fitted == pytest.approx(T_MAX, rel=1e-6)
    assert any("cota" in record.getMessage() for record in caplog.records)


def test_fit_temperature_preserves_argmax_and_improves_nll() -> None:
    """Escalar por T no cambia la clase predicha y no empeora la NLL de validación."""
    logits, labels = _synthetic_logits(0.4, samples=3_000, seed=11)
    fitted = fit_temperature(logits, labels, T_MIN, T_MAX)
    raw = softmax_with_temperature(logits)
    calibrated = softmax_with_temperature(logits, fitted)
    assert fitted > 0.0
    assert np.array_equal(raw.argmax(axis=1), calibrated.argmax(axis=1))
    assert negative_log_likelihood(calibrated, labels) <= negative_log_likelihood(
        raw, labels
    )


@pytest.mark.parametrize(("t_min", "t_max"), [(0.0, 10.0), (1.5, 10.0), (0.05, 0.9)])
def test_fit_temperature_rejects_invalid_bounds(t_min: float, t_max: float) -> None:
    """Las cotas deben cumplir ``0 < t_min < 1 < t_max``."""
    logits, labels = _synthetic_logits(1.0, samples=50, seed=0)
    with pytest.raises(ValueError):
        fit_temperature(logits, labels, t_min, t_max)


def test_ece_is_zero_for_perfectly_calibrated_bins() -> None:
    """Si la exactitud de cada intervalo iguala su confianza, ECE y MCE valen 0."""
    probs = np.array([[0.75, 0.25]] * 4)
    labels = np.array([0, 0, 0, 1], dtype=np.int64)
    assert compute_ece(probs, labels, N_BINS) == pytest.approx(0.0)
    assert compute_mce(probs, labels, N_BINS) == pytest.approx(0.0)


def test_ece_matches_hand_computed_value() -> None:
    """Dos intervalos ocupados: ECE es la media ponderada de |exactitud − confianza|."""
    probs = np.array([[0.95, 0.05], [0.95, 0.05], [0.55, 0.45], [0.55, 0.45]])
    labels = np.array([0, 1, 0, 0], dtype=np.int64)
    expected = 0.5 * abs(0.5 - 0.95) + 0.5 * abs(1.0 - 0.55)
    assert compute_ece(probs, labels, n_bins=10) == pytest.approx(expected)
    assert compute_mce(probs, labels, n_bins=10) == pytest.approx(0.45)


def test_calibration_bins_handle_edge_confidences() -> None:
    """Las confianzas en los bordes (1/K, aristas internas y 1.0) no se pierden."""
    n_bins = 4
    probs = np.array([[0.5, 0.5], [0.75, 0.25], [1.0, 0.0], [0.5000001, 0.4999999]])
    labels = np.zeros(4, dtype=np.int64)
    accuracy, mean_conf, weight = calibration_bins(probs, labels, n_bins)
    assert weight.sum() == pytest.approx(1.0)
    assert weight[-1] == pytest.approx(0.25)
    assert np.isnan(accuracy[0]) and np.isnan(mean_conf[0])
    assert weight[1] == pytest.approx(0.25)
    assert weight[2] == pytest.approx(0.5)


def test_calibration_bins_reject_empty_input() -> None:
    """Un subconjunto vacío no produce un ECE silenciosamente erróneo."""
    with pytest.raises(ValueError):
        calibration_bins(
            np.empty((0, NUM_CLASSES)), np.empty(0, dtype=np.int64), N_BINS
        )


def test_softmax_with_temperature_is_stable_for_large_logits() -> None:
    """Logits enormes no producen desbordamientos ni NaN."""
    probs = softmax_with_temperature(np.array([[1e4, 0.0, -1e4]]), temperature=0.05)
    assert np.isfinite(probs).all()
    assert probs.sum() == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("module", "name"),
    [
        (metrics, "softmax_with_temperature"),
        (metrics, "calibration_bins"),
        (metrics, "compute_ece"),
        (metrics, "compute_mce"),
        (metrics, "negative_log_likelihood"),
        (temperature, "fit_temperature"),
    ],
)
def test_notebook_calibration_matches_src(module: object, name: str) -> None:
    """La copia del cuaderno (autocontenido) es idéntica a la de ``src/calibration``."""
    source_node = ast.parse(inspect.getsource(getattr(module, name))).body[0]
    notebook_node = notebook_definitions()[name]
    assert ast.dump(notebook_node) == ast.dump(source_node)
