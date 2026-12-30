"""Puerta de abstención: umbral de rechazo τ y salida «No concluyente».

El umbral se elige exclusivamente con la confianza calibrada de validación;
ningún dato OOD ni del conjunto externo interviene en su elección.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.config import CALIBRATION_SETTINGS, CalibrationSettings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AbstentionCurve:
    """Cobertura y exactitud selectiva para una rejilla de umbrales.

    Attributes:
        taus: Umbrales evaluados.
        coverage: Fracción de muestras aceptadas con cada umbral.
        selective_accuracy: Exactitud de las muestras aceptadas (NaN si no se acepta ninguna).
    """

    taus: NDArray[np.float64]
    coverage: NDArray[np.float64]
    selective_accuracy: NDArray[np.float64]


def operating_point(
    confidence: NDArray[np.float64], correct: NDArray[np.bool_], tau: float
) -> tuple[float, float]:
    """Calcula la cobertura y la exactitud selectiva con un umbral concreto.

    Args:
        confidence: Probabilidad calibrada máxima de cada muestra.
        correct: Acierto de la clase predicha en cada muestra.
        tau: Umbral de rechazo.

    Returns:
        Tupla ``(cobertura, exactitud_selectiva)``; la exactitud es NaN si no
        se acepta ninguna muestra.
    """
    accepted = confidence >= tau
    selective = float(correct[accepted].mean()) if accepted.any() else float("nan")
    return float(accepted.mean()), selective


def abstention_curve(
    confidence: NDArray[np.float64],
    correct: NDArray[np.bool_],
    taus: NDArray[np.float64],
) -> AbstentionCurve:
    """Evalúa la cobertura y la exactitud selectiva en cada umbral de la rejilla.

    Args:
        confidence: Probabilidad calibrada máxima de cada muestra.
        correct: Acierto de la clase predicha en cada muestra.
        taus: Umbrales a evaluar.

    Returns:
        Curva de abstención.
    """
    points = [operating_point(confidence, correct, float(tau)) for tau in taus]
    return AbstentionCurve(
        taus=np.asarray(taus, dtype=np.float64),
        coverage=np.array([coverage for coverage, _ in points], dtype=np.float64),
        selective_accuracy=np.array(
            [accuracy for _, accuracy in points], dtype=np.float64
        ),
    )


def optimize_tau(
    curve: AbstentionCurve,
    validation_confidence: NDArray[np.float64],
    settings: CalibrationSettings = CALIBRATION_SETTINGS,
) -> float:
    """Elige τ con datos de validación, con un suelo de cobertura.

    La política base toma, de entre los umbrales que alcanzan la exactitud
    selectiva objetivo, el de mayor cobertura. Si ninguno la alcanza, usa el de
    mayor exactitud selectiva con una cobertura mínima. Sobre el resultado se
    impone que τ no sea inferior al cuantil ``tau_floor_quantile`` de la
    confianza de validación (por defecto 0,025, la cola de Bonferroni de la barrera de confianza, es decir, una
    cobertura de validación del 97,5 %): una validación casi perfecta haría que la política
    base aceptase prácticamente todo y la puerta no rechazaría nada.

    Args:
        curve: Curva de abstención calculada sobre validación.
        validation_confidence: Confianza calibrada máxima de validación.
        settings: Parámetros de la política.

    Returns:
        Umbral de rechazo τ.
    """
    feasible = curve.selective_accuracy >= settings.target_selective_accuracy
    if feasible.any():
        candidates = np.flatnonzero(feasible)
        best = candidates[np.argmax(curve.coverage[candidates])]
        base = float(curve.taus[best])
    else:
        logger.warning(
            "Ningún τ alcanza la exactitud selectiva objetivo %.2f; se usa la política de reserva",
            settings.target_selective_accuracy,
        )
        candidates = np.flatnonzero(curve.coverage >= settings.fallback_min_coverage)
        if candidates.size == 0:
            candidates = np.arange(len(curve.taus))
        accuracy = np.nan_to_num(curve.selective_accuracy[candidates], nan=-1.0)
        base = float(curve.taus[candidates[np.argmax(accuracy)]])
    floor = float(np.quantile(validation_confidence, settings.tau_floor_quantile))
    return max(base, floor)
