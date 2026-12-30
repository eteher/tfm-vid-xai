"""Métricas de calibración: *softmax* con temperatura, ECE, MCE y NLL.

Las funciones de este módulo se replican literalmente en el cuaderno de Colab
(que es autocontenido); ``tests/test_calibration.py`` comprueba que ambas
copias no divergen.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray

PROBABILITY_FLOOR: Final[float] = 1e-12


def softmax_with_temperature(
    logits: NDArray[np.floating], temperature: float = 1.0
) -> NDArray[np.float64]:
    """Softmax numéricamente estable con temperatura.

    Args:
        logits: Logits ``(N, C)``.
        temperature: Temperatura ``T > 0``; dividir por ``T`` no altera el orden
            de los logits y, por tanto, tampoco la clase predicha.

    Returns:
        Probabilidades ``(N, C)`` en doble precisión.
    """
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def calibration_bins(
    probs: NDArray[np.float64], labels: NDArray[np.int64], n_bins: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Agrupa las predicciones por confianza en intervalos ``(a, b]`` uniformes.

    El primer intervalo es cerrado por la izquierda y una confianza exactamente
    igual a ``1.0`` cae en el último, de modo que ninguna muestra se pierde.

    Args:
        probs: Probabilidades ``(N, C)``.
        labels: Etiquetas verdaderas ``(N,)``.
        n_bins: Número de intervalos.

    Returns:
        Exactitud, confianza media (``NaN`` en intervalos vacíos) y peso
        (fracción de muestras) de cada intervalo.

    Raises:
        ValueError: Si no hay muestras o ``n_bins`` no es positivo.
    """
    if len(labels) == 0 or n_bins < 1:
        raise ValueError("Se necesitan muestras y al menos un intervalo de confianza")
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    index = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)
    accuracy = np.full(n_bins, np.nan)
    mean_conf = np.full(n_bins, np.nan)
    weight = np.zeros(n_bins)
    for b in range(n_bins):
        selected = index == b
        if selected.any():
            accuracy[b] = correct[selected].mean()
            mean_conf[b] = confidence[selected].mean()
            weight[b] = selected.mean()
    return accuracy, mean_conf, weight


def compute_ece(
    probs: NDArray[np.float64], labels: NDArray[np.int64], n_bins: int
) -> float:
    """Error de calibración esperado (ECE), ponderado por la ocupación de cada intervalo.

    Args:
        probs: Probabilidades ``(N, C)``.
        labels: Etiquetas verdaderas ``(N,)``.
        n_bins: Número de intervalos.

    Returns:
        ECE en ``[0, 1]``.
    """
    accuracy, mean_conf, weight = calibration_bins(probs, labels, n_bins)
    valid = weight > 0
    return float(np.sum(weight[valid] * np.abs(accuracy[valid] - mean_conf[valid])))


def compute_mce(
    probs: NDArray[np.float64], labels: NDArray[np.int64], n_bins: int
) -> float:
    """Error de calibración máximo (MCE) entre los intervalos no vacíos.

    Args:
        probs: Probabilidades ``(N, C)``.
        labels: Etiquetas verdaderas ``(N,)``.
        n_bins: Número de intervalos.

    Returns:
        MCE en ``[0, 1]``.
    """
    accuracy, mean_conf, weight = calibration_bins(probs, labels, n_bins)
    valid = weight > 0
    return float(np.max(np.abs(accuracy[valid] - mean_conf[valid])))


def negative_log_likelihood(
    probs: NDArray[np.float64], labels: NDArray[np.int64]
) -> float:
    """Log-verosimilitud negativa media, acotando las probabilidades nulas.

    Args:
        probs: Probabilidades ``(N, C)``.
        labels: Etiquetas verdaderas ``(N,)``.

    Returns:
        NLL media en nats.
    """
    chosen = probs[np.arange(len(labels)), labels]
    return float(-np.log(np.clip(chosen, PROBABILITY_FLOOR, 1.0)).mean())
