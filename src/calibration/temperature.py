"""Calibración posterior por *Temperature Scaling* con L-BFGS acotado.

Se optimiza ``log T`` (no ``T``) con L-BFGS-B y cotas explícitas: la
parametrización logarítmica garantiza ``T > 0`` y las cotas acotan los casos
casi separables. Si la validación es separable (exactitud del 100 %), la NLL
decrece monótonamente al reducir ``T``: el óptimo es ``T → 0`` y el valor que
devuelve el optimizador solo depende de su tolerancia. Agudizar así las
probabilidades las saturaría en 1 y anularía la puerta de abstención
«No concluyente», de modo que en ese caso se conserva ``T = 1`` y se avisa.

La función se replica literalmente en el cuaderno de Colab;
``tests/test_calibration.py`` comprueba que ambas copias no divergen.
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


def fit_temperature(
    logits: NDArray[np.floating], labels: NDArray[np.int64], t_min: float, t_max: float
) -> float:
    """Ajusta la temperatura T minimizando la NLL de validación (L-BFGS-B sobre log T).

    Args:
        logits: Logits de validación ``(N, C)``.
        labels: Etiquetas de validación ``(N,)``.
        t_min: Cota inferior de T (``0 < t_min < 1``).
        t_max: Cota superior de T (``t_max > 1``).

    Returns:
        Temperatura óptima dentro de ``[t_min, t_max]``; ``1.0`` si la
        validación es separable (T no identificable) o si el ajuste no mejora
        la NLL sin calibrar.

    Raises:
        ValueError: Si las cotas o las formas de las matrices no son válidas.
    """
    if not 0.0 < t_min < 1.0 < t_max:
        raise ValueError(f"Cotas de temperatura inválidas: [{t_min}, {t_max}]")
    scores = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(labels, dtype=np.int64)
    if scores.ndim != 2 or len(scores) != len(targets) or len(targets) == 0:
        raise ValueError("Se esperan logits (N, C) y etiquetas (N,) con N > 0")
    if np.array_equal(scores.argmax(axis=1), targets):
        logger.warning(
            "Validación separable (exactitud del 100 %%): T no es identificable por NLL; "
            "se conserva T = 1 y la puerta de abstención depende solo de τ"
        )
        return 1.0
    rows = np.arange(len(targets))

    def objective(log_t: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        temperature = float(np.exp(log_t[0]))
        shifted = scores / temperature
        shifted = shifted - shifted.max(axis=1, keepdims=True)
        log_norm = np.log(np.exp(shifted).sum(axis=1))
        probs = np.exp(shifted - log_norm[:, None])
        nll = float(np.mean(log_norm - shifted[rows, targets]))
        expected_logit = (probs * scores).sum(axis=1)
        gradient = float(np.mean(scores[rows, targets] - expected_logit)) / temperature
        return nll, np.array([gradient])

    bounds = (float(np.log(t_min)), float(np.log(t_max)))
    result = minimize(
        objective, x0=np.zeros(1), jac=True, method="L-BFGS-B", bounds=[bounds]
    )
    if not result.success:
        logger.warning("L-BFGS-B no convergió al ajustar T: %s", result.message)
    nll_fitted = objective(result.x)[0]
    nll_identity = objective(np.zeros(1))[0]
    if not np.isfinite(nll_fitted) or nll_fitted > nll_identity:
        logger.warning(
            "El ajuste de T no mejora la NLL (%.4f > %.4f); se usa T = 1",
            nll_fitted,
            nll_identity,
        )
        return 1.0
    if np.isclose(result.x[0], bounds[0]) or np.isclose(result.x[0], bounds[1]):
        logger.warning(
            "T quedó en la cota [%.3f, %.3f]: la temperatura no está bien "
            "identificada por la validación; la calibración en test debe interpretarse con cautela",
            t_min,
            t_max,
        )
    return float(np.exp(result.x[0]))
