"""Telemetría agregada y anónima para vigilar la deriva de dominio en producción.

Solo se acumulan contadores en memoria: ni imágenes, ni direcciones IP, ni
marcas de tiempo por consulta, ni metadatos. Cada proceso de ``uvicorn`` lleva
sus propios contadores, que se reinician al arrancar.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Instantánea inmutable de los contadores.

    Attributes:
        total_queries: Diagnósticos emitidos.
        conclusive: Diagnósticos concluyentes.
        inconclusive: Diagnósticos «No concluyente».
        inconclusive_rate: Fracción de «No concluyente» (0 si no hay consultas).
        abstentions_by_reason: Recuento de cada motivo de abstención; una
            consulta con varios motivos suma en cada uno.
        mean_latency_ms: Latencia media del servidor por diagnóstico.
    """

    total_queries: int
    conclusive: int
    inconclusive: int
    inconclusive_rate: float
    abstentions_by_reason: dict[str, int]
    mean_latency_ms: float


@dataclass
class DriftTelemetry:
    """Contadores agregados, seguros entre hilos."""

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _total: int = 0
    _conclusive: int = 0
    _reasons: dict[str, int] = field(default_factory=dict)
    _latency_sum_ms: float = 0.0

    def record(
        self, is_conclusive: bool, reasons: tuple[str, ...], total_ms: float
    ) -> None:
        """Registra un diagnóstico emitido.

        Args:
            is_conclusive: Si la puerta dual aceptó la imagen.
            reasons: Motivos de abstención (vacío si es concluyente).
            total_ms: Latencia total del servidor.
        """
        with self._lock:
            self._total += 1
            self._latency_sum_ms += total_ms
            if is_conclusive:
                self._conclusive += 1
            for reason in reasons:
                self._reasons[reason] = self._reasons.get(reason, 0) + 1

    def snapshot(self) -> TelemetrySnapshot:
        """Copia coherente de los contadores."""
        with self._lock:
            total = self._total
            return TelemetrySnapshot(
                total_queries=total,
                conclusive=self._conclusive,
                inconclusive=total - self._conclusive,
                inconclusive_rate=(total - self._conclusive) / total if total else 0.0,
                abstentions_by_reason=dict(self._reasons),
                mean_latency_ms=self._latency_sum_ms / total if total else 0.0,
            )
