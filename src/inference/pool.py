"""Grupo de predictores independientes para atender peticiones en paralelo.

Un único modelo con un cerrojo global serializa todas las peticiones, porque los
*hooks* de Grad-CAM guardan activaciones y gradientes en el propio objeto. Aquí
se mantienen ``pool_size`` instancias independientes (modelo, explicador y
cerrojo propios) en una cola: cada petición toma una, la usa en exclusiva y la
devuelve, de modo que varias inferencias y mapas de activación progresan a la vez
sin interferirse.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch

from src.config import InferenceSettings
from src.inference.predictor import Prediction, Predictor

logger = logging.getLogger(__name__)


class PoolExhaustedError(RuntimeError):
    """Ninguna instancia quedó libre dentro del tiempo de espera."""


class PredictorPool:
    """Cola de predictores con préstamo y devolución en exclusiva.

    Args:
        predictors: Instancias independientes (no comparten modelo ni *hooks*).
        wait_timeout_s: Espera máxima por una instancia libre.

    Raises:
        ValueError: Si no se facilita ninguna instancia.
    """

    def __init__(self, predictors: Sequence[Predictor], wait_timeout_s: float) -> None:
        if not predictors:
            raise ValueError("El grupo necesita al menos un predictor")
        self._instances: tuple[Predictor, ...] = tuple(predictors)
        self._wait_timeout_s = wait_timeout_s
        self._idle: queue.Queue[Predictor] = queue.Queue()
        self._busy_ids: set[int] = set()
        self._busy_lock = threading.Lock()
        for predictor in self._instances:
            self._idle.put(predictor)

    @classmethod
    def load(cls, settings: InferenceSettings) -> PredictorPool:
        """Carga el modelo una vez y lo clona hasta alcanzar ``pool_size`` instancias.

        Args:
            settings: Configuración con el directorio del modelo y el tamaño del grupo.

        Returns:
            Grupo listo, con todas las instancias calentadas.
        """
        if settings.torch_threads is not None:
            torch.set_num_threads(settings.torch_threads)
        first = Predictor.load(settings)
        predictors = [first, *(first.clone() for _ in range(settings.pool_size - 1))]
        logger.info(
            "Grupo de predictores listo: %d instancias independientes", len(predictors)
        )
        return cls(predictors, settings.pool_wait_timeout_s)

    @property
    def size(self) -> int:
        """Número total de instancias."""
        return len(self._instances)

    @property
    def idle(self) -> int:
        """Instancias libres en este momento (aproximado bajo concurrencia)."""
        return self._idle.qsize()

    @property
    def reference(self) -> Predictor:
        """Instancia de referencia para leer metadatos inmutables del modelo."""
        return self._instances[0]

    @contextmanager
    def checkout(self) -> Iterator[Predictor]:
        """Toma una instancia en exclusiva y la devuelve al salir, aunque haya error.

        Yields:
            Predictor que ninguna otra petición está usando.

        Raises:
            PoolExhaustedError: Si no queda ninguna libre en ``wait_timeout_s``.
        """
        try:
            predictor = self._idle.get(timeout=self._wait_timeout_s)
        except queue.Empty as error:
            raise PoolExhaustedError(
                "No hay ninguna instancia del modelo libre; inténtelo de nuevo."
            ) from error
        with self._busy_lock:
            if id(predictor) in self._busy_ids:
                raise RuntimeError("Una instancia se entregó dos veces a la vez")
            self._busy_ids.add(id(predictor))
        try:
            yield predictor
        finally:
            with self._busy_lock:
                self._busy_ids.discard(id(predictor))
            self._idle.put(predictor)

    def predict(self, data: bytes, include_xai: bool = True) -> Prediction:
        """Diagnostica una imagen con la primera instancia libre.

        Args:
            data: Contenido del fichero subido.
            include_xai: Si es ``True``, calcula y devuelve Grad-CAM.

        Returns:
            Predicción completa.

        Raises:
            PoolExhaustedError: Si no hay instancia libre a tiempo.
            ImageRejectedError: Si la imagen no es admisible.
        """
        with self.checkout() as predictor:
            return predictor.predict(data, include_xai)
