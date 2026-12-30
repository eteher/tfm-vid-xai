"""Implementación de referencia fuera de línea de Grad-CAM con ``pytorch_grad_cam``.

El servicio usa únicamente :class:`src.xai.gradcam.FastGradCam`. Este módulo
conserva la biblioteca ``grad-cam`` como referencia independiente para dos
usos que nunca están en la ruta de inferencia: los tests de paridad del mapa
nativo y el *benchmark* de latencia, además de las variantes Grad-CAM++ y de
capa intermedia 14×14 que se evalúan en el cuaderno.
"""

from __future__ import annotations

import threading

import numpy as np
import torch
from numpy.typing import NDArray
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import nn


class GradCamExplainer:
    """Calcula Grad-CAM serializando el acceso a los *hooks* del modelo.

    ``pytorch_grad_cam`` registra *hooks* sobre la capa objetivo y guarda
    activaciones y gradientes en el propio objeto: dos peticiones concurrentes
    sobre el mismo modelo mezclarían esos tensores. El cerrojo recibido se
    comparte con la pasada hacia delante normal para que tampoco esta dispare
    *hooks* ajenos.
    """

    def __init__(
        self, model: nn.Module, layer: nn.Module, lock: threading.Lock
    ) -> None:
        """Inicializa el explicador.

        Args:
            model: Modelo en modo de evaluación.
            layer: Capa espacial terminal sobre la que se calcula el mapa.
            lock: Cerrojo que protege el modelo frente al acceso concurrente.
        """
        self._model = model
        self._layer = layer
        self._lock = lock

    def explain(self, batch: torch.Tensor, class_index: int) -> NDArray[np.float32]:
        """Calcula el mapa de activación de una imagen para una clase.

        Args:
            batch: Tensor normalizado ``(1, 3, H, W)``.
            class_index: Índice de la clase explicada.

        Returns:
            Mapa ``(H, W)`` normalizado a ``[0, 1]`` y reescalado a la entrada.
        """
        targets = [ClassifierOutputTarget(int(class_index))]
        with self._lock:
            try:
                with GradCAM(model=self._model, target_layers=[self._layer]) as cam:
                    maps = cam(input_tensor=batch, targets=targets)
            finally:
                # Grad-CAM retropropaga hasta los parámetros; se descartan esos
                # gradientes para que no se acumulen entre peticiones.
                self._model.zero_grad(set_to_none=True)
        return np.asarray(maps[0], dtype=np.float32)
