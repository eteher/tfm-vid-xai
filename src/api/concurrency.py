"""Despacho asíncrono de la inferencia sin bloquear el bucle de eventos.

La inferencia y Grad-CAM son trabajo de CPU o GPU: se ejecutan en hilos
(``anyio.to_thread.run_sync``) y, para que las peticiones sobrantes no ocupen
hilos esperando una instancia libre, un semáforo asíncrono con tantas fichas como
instancias del grupo las mantiene en espera sin consumir hilos del servidor.
"""

from __future__ import annotations

import logging

import anyio
import anyio.to_thread

from src.inference.pool import PoolExhaustedError, PredictorPool
from src.inference.predictor import Prediction

logger = logging.getLogger(__name__)


class InferenceDispatcher:
    """Reparte las peticiones entre las instancias del grupo.

    Args:
        pool: Grupo de predictores independientes.
        wait_timeout_s: Espera máxima de una petición por una ficha libre.
    """

    def __init__(self, pool: PredictorPool, wait_timeout_s: float) -> None:
        self._pool = pool
        self._wait_timeout_s = wait_timeout_s
        self._tokens = anyio.Semaphore(pool.size)

    @property
    def pool(self) -> PredictorPool:
        """Grupo de predictores gestionado."""
        return self._pool

    async def predict(self, data: bytes, include_xai: bool) -> Prediction:
        """Diagnostica una imagen en un hilo, con paralelismo acotado por el grupo.

        Args:
            data: Contenido del fichero subido.
            include_xai: Si es ``True``, calcula y devuelve Grad-CAM.

        Returns:
            Predicción completa.

        Raises:
            PoolExhaustedError: Si la petición espera más de ``wait_timeout_s``.
            ImageRejectedError: Si la imagen no es admisible.
        """
        try:
            with anyio.fail_after(self._wait_timeout_s):
                await self._tokens.acquire()
        except TimeoutError as error:
            logger.warning("Petición rechazada: el grupo de predictores está saturado")
            raise PoolExhaustedError(
                "El servicio está saturado; inténtelo de nuevo en unos segundos."
            ) from error
        try:
            return await anyio.to_thread.run_sync(self._pool.predict, data, include_xai)
        finally:
            self._tokens.release()
