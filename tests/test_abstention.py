"""Pruebas de la puerta de abstención: curva, punto de operación y suelo de τ."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from src.calibration.abstention import abstention_curve, operating_point, optimize_tau
from src.config import CALIBRATION_SETTINGS

TAUS: NDArray[np.float64] = np.linspace(
    CALIBRATION_SETTINGS.tau_grid_min,
    CALIBRATION_SETTINGS.tau_grid_max,
    CALIBRATION_SETTINGS.tau_grid_points,
)


def _validation(
    seed: int = 0, size: int = 1000
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Validación casi perfecta: confianza alta y casi todo acertado."""
    rng = np.random.default_rng(seed)
    confidence = 1.0 - rng.exponential(0.05, size).clip(0.0, 0.69)
    return confidence, rng.random(size) < 0.995


def test_operating_point_is_exact_and_handles_empty_acceptance() -> None:
    """La cobertura se calcula en el umbral exacto, sin redondear a la rejilla."""
    confidence = np.array([0.5, 0.8, 0.9, 0.99])
    correct = np.array([True, False, True, True])
    assert operating_point(confidence, correct, 0.85) == (0.5, 1.0)
    coverage, accuracy = operating_point(confidence, correct, 1.0)
    assert coverage == 0.0 and np.isnan(accuracy)


def test_tau_is_never_below_the_five_percent_quantile() -> None:
    """Con una validación casi perfecta la política base daría τ mínimo; el suelo lo impide."""
    confidence, correct = _validation()
    curve = abstention_curve(confidence, correct, TAUS)
    assert curve.coverage[0] == 1.0
    tau = optimize_tau(curve, confidence)
    floor = float(np.quantile(confidence, CALIBRATION_SETTINGS.tau_floor_quantile))
    assert tau >= floor > CALIBRATION_SETTINGS.tau_grid_min
    coverage, _ = operating_point(confidence, correct, tau)
    assert coverage == pytest.approx(0.975, abs=0.01)


def test_policy_tau_above_the_floor_is_kept() -> None:
    """Si el objetivo de exactitud exige más que el suelo, manda el objetivo."""
    rng = np.random.default_rng(1)
    confidence = rng.uniform(0.3, 1.0, 2000)
    correct = rng.random(2000) < np.clip((confidence - 0.3) / 0.6, 0.0, 1.0)
    curve = abstention_curve(confidence, correct, TAUS)
    tau = optimize_tau(curve, confidence)
    assert tau > float(np.quantile(confidence, CALIBRATION_SETTINGS.tau_floor_quantile))
    _, accuracy = operating_point(confidence, correct, tau)
    assert accuracy >= CALIBRATION_SETTINGS.target_selective_accuracy - 0.02


def test_fallback_policy_still_respects_the_floor() -> None:
    """Si ningún τ alcanza el objetivo, se usa la reserva y también se aplica el suelo."""
    rng = np.random.default_rng(2)
    confidence = rng.uniform(0.3, 1.0, 500)
    correct = rng.random(500) < 0.2
    tau = optimize_tau(abstention_curve(confidence, correct, TAUS), confidence)
    assert tau >= float(
        np.quantile(confidence, CALIBRATION_SETTINGS.tau_floor_quantile)
    )
