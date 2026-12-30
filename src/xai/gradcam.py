"""Localización de la capa terminal y Grad-CAM nativo de producción.

Es el único motor XAI del servicio: no depende de OpenCV ni de
``pytorch_grad_cam`` (esa biblioteca queda como referencia de paridad y de
*benchmark* fuera de línea en ``src/xai/reference.py``). La lógica de selección de capa replica la del cuaderno de Colab para que el
mapa 7×7 de la API sea el mismo que el evaluado en la memoria, con cualquiera
de los cuatro *backbones* comparados.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.utils.hooks import RemovableHandle

logger = logging.getLogger(__name__)

# El mapa terminal de una entrada de 224 px tiene 224 / 32 = 7 celdas por lado.
TERMINAL_STRIDE: int = 32
# Épsilon del reescalado min-max, igual que ``pytorch_grad_cam`` para que los
# mapas de ambas implementaciones coincidan.
NORMALIZATION_EPSILON: Final[float] = 1e-7
LUT_LEVELS: Final[int] = 256
RGB_CHANNELS: Final[int] = 3
UINT8_MAX: Final[int] = 255
# Rampas triangulares del mapa Jet: canal = 1,5 − |4·x − desplazamiento| con
# desplazamientos 3, 2 y 1 para rojo, verde y azul.
JET_RAMP_PEAK: Final[float] = 1.5
JET_RAMP_SLOPE: Final[float] = 4.0
JET_OFFSETS: Final[tuple[float, float, float]] = (3.0, 2.0, 1.0)


class UnsupportedArchitectureError(RuntimeError):
    """La arquitectura no expone etapas reconocibles para Grad-CAM."""


def stage_modules(model: nn.Module) -> list[nn.Module]:
    """Devuelve, en orden, los módulos con salida espacial candidatos a capa objetivo.

    En la familia ``EfficientNet`` de ``timm`` (``mobilenetv2_100``,
    ``efficientnet_b0``) la última convolución real es ``conv_head`` + ``bn2``,
    posterior a ``blocks``: se añade ``bn2`` para usar el mapa terminal con
    activación y no la proyección lineal del último bloque. En ``MobileNetV3``
    ``conv_head`` actúa tras el *pooling* global y no existe ``bn2``.

    Args:
        model: Modelo de ``timm``.

    Returns:
        Etapas candidatas, de la más superficial a la más profunda.

    Raises:
        UnsupportedArchitectureError: Si no expone ``blocks`` ni ``layer1..4``.
    """
    if hasattr(model, "blocks"):
        stages = list(model.blocks.children())
        if hasattr(model, "conv_head") and hasattr(model, "bn2"):
            stages.append(model.bn2)
        return stages
    if hasattr(model, "layer4"):
        return [getattr(model, f"layer{i}") for i in range(1, 5)]
    raise UnsupportedArchitectureError(
        "Arquitectura sin etapas reconocibles para Grad-CAM"
    )


@torch.inference_mode()
def find_terminal_layer(model: nn.Module, input_size: int) -> nn.Module:
    """Localiza la etapa más profunda cuya salida es el mapa terminal 7×7.

    Se mide la resolución real de cada etapa con *hooks* en una pasada de
    prueba, en lugar de fijar un nombre de capa, para que sirva con cualquier
    arquitectura soportada.

    Args:
        model: Modelo en modo de evaluación.
        input_size: Lado de la imagen de entrada.

    Returns:
        Módulo cuya salida tiene ``input_size // 32`` celdas por lado.

    Raises:
        UnsupportedArchitectureError: Si ninguna etapa produce esa resolución.
    """
    side = input_size // TERMINAL_STRIDE
    stages = stage_modules(model)
    shapes: dict[int, int] = {}
    handles = [
        stage.register_forward_hook(
            lambda _module, _inputs, output, position=position: shapes.__setitem__(
                position, output.shape[-1]
            )
        )
        for position, stage in enumerate(stages)
    ]
    try:
        device = next(model.parameters()).device
        model(torch.zeros(1, 3, input_size, input_size, device=device))
    finally:
        for handle in handles:
            handle.remove()
    candidates = [position for position, size in shapes.items() if size == side]
    if not candidates:
        raise UnsupportedArchitectureError(
            f"Ninguna etapa produce un mapa terminal de {side}×{side}"
        )
    return stages[max(candidates)]


def build_jet_lut() -> NDArray[np.float32]:
    """Tabla de consulta ``(256, 3)`` RGB en ``[0, 1]`` del mapa de color Jet.

    Se construye una sola vez con la definición analítica de tres rampas
    triangulares (la paleta clásica de MATLAB y OpenCV) y en línea solo se
    indexa con NumPy. Coincide con la tabla de OpenCV salvo por unos pocos
    niveles de 8 bits en las transiciones, imperceptibles en la superposición.
    """
    position = np.linspace(0.0, 1.0, LUT_LEVELS, dtype=np.float64)
    ramps = np.stack(
        [JET_RAMP_PEAK - np.abs(JET_RAMP_SLOPE * position - offset) for offset in JET_OFFSETS],
        axis=-1,
    )
    return np.clip(ramps, 0.0, 1.0).astype(np.float32)


def weighted_activation_map(
    activation: torch.Tensor, gradient: torch.Tensor
) -> NDArray[np.float32]:
    """Mapa Grad-CAM bruto: ReLU de la suma de activaciones ponderadas por el gradiente medio.

    Args:
        activation: Activaciones de la capa terminal ``(1, K, h, w)``.
        gradient: Gradiente de la puntuación de clase respecto a ellas.

    Returns:
        Mapa ``(h, w)`` en ``float32``, sin normalizar.
    """
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activation).sum(dim=1))
    return cam[0].detach().cpu().numpy().astype(np.float32)


def _min_max(values: NDArray[np.float32]) -> NDArray[np.float32]:
    shifted = values - values.min()
    return (shifted / (NORMALIZATION_EPSILON + shifted.max())).astype(np.float32)


def normalize_and_upsample(raw_map: NDArray[np.float32], side_px: int) -> NDArray[np.float32]:
    """Reescala a ``[0, 1]``, amplía bilinealmente a ``side_px`` y vuelve a reescalar.

    La interpolación bilineal no alcanza los extremos de la rejilla gruesa, de
    ahí el segundo reescalado: reproduce exactamente la agregación final de
    ``pytorch_grad_cam`` y mantiene idénticas las superposiciones ya publicadas.
    """
    grid = torch.from_numpy(_min_max(raw_map))[None, None]
    resized = torch.nn.functional.interpolate(
        grid, size=(side_px, side_px), mode="bilinear", align_corners=False
    )
    return _min_max(resized[0, 0].numpy())


def overlay_with_lut(
    rgb: NDArray[np.uint8],
    cam: NDArray[np.float32],
    lut: NDArray[np.float32],
    image_weight: float,
) -> NDArray[np.uint8]:
    """Superpone el mapa sobre la imagen con la tabla de color, solo con NumPy.

    Args:
        rgb: Imagen ``(H, W, 3)`` ``uint8`` que ve el modelo.
        cam: Mapa ``(H, W)`` en ``[0, 1]``.
        lut: Tabla ``(256, 3)`` de :func:`build_jet_lut`.
        image_weight: Peso de la imagen original en la mezcla.

    Returns:
        Imagen RGB ``uint8`` con el mapa de calor superpuesto.
    """
    heatmap = lut[(UINT8_MAX * cam).astype(np.uint8)]
    blended = (1.0 - image_weight) * heatmap + image_weight * (
        rgb.astype(np.float32) / UINT8_MAX
    )
    blended = blended / np.max(blended)
    return (UINT8_MAX * blended).astype(np.uint8)


class FastGradCam:
    """Grad-CAM de una sola pasada, con un *hook* instalado una vez por modelo.

    A diferencia de ``pytorch_grad_cam``, no instancia objetos ni repite la
    pasada por petición. El *hook* de la capa terminal sustituye su salida por
    una hoja del grafo de autograd; así el gradiente de la puntuación de clase
    solo atraviesa la cabeza (activación, *pooling* y clasificador) y no el
    *backbone*. Los parámetros se congelan porque el modelo solo infiere.

    El objeto no es seguro entre hilos: lo protege el cerrojo del predictor.
    """

    def __init__(self, model: nn.Module, layer: nn.Module) -> None:
        """Instala el *hook* y congela los parámetros.

        Args:
            model: Modelo en modo de evaluación.
            layer: Capa espacial terminal (7×7 con entrada de 224 px).
        """
        self._layer = layer
        self._capturing = False
        self._activation: torch.Tensor | None = None
        self._handle: RemovableHandle | None = None
        self._lut = build_jet_lut()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self.attach()

    def attach(self) -> None:
        """Registra el *hook* si no lo estaba."""
        if self._handle is None:
            self._handle = self._layer.register_forward_hook(self._capture_activation)

    def detach(self) -> None:
        """Retira el *hook* (necesario antes de copiar el modelo)."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    @contextmanager
    def suspended(self) -> Iterator[None]:
        """Retira el *hook* durante el bloque y lo restituye al salir."""
        self.detach()
        try:
            yield
        finally:
            self.attach()

    def _capture_activation(
        self, _module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> torch.Tensor | None:
        if not self._capturing:
            return None
        self._activation = output.detach().requires_grad_(True)
        return self._activation

    @contextmanager
    def capture(self) -> Iterator[None]:
        """Activa la captura de la activación terminal durante una pasada."""
        self._capturing = True
        try:
            yield
        finally:
            self._capturing = False

    def raw_map(self, class_score: torch.Tensor) -> NDArray[np.float32]:
        """Retropropaga la puntuación de clase y devuelve el mapa 7×7 bruto.

        Args:
            class_score: Logit escalar de la clase explicada, calculado dentro
                de :meth:`capture`.

        Returns:
            Mapa ``(h, w)`` sin normalizar.

        Raises:
            RuntimeError: Si la pasada no se hizo dentro de :meth:`capture`.
        """
        if self._activation is None:
            raise RuntimeError("No hay activación capturada: use capture() en la pasada")
        (gradient,) = torch.autograd.grad(class_score, self._activation)
        raw = weighted_activation_map(self._activation, gradient)
        self._activation = None
        return raw

    def overlay(
        self, rgb: NDArray[np.uint8], raw_map: NDArray[np.float32], image_weight: float
    ) -> NDArray[np.uint8]:
        """Mapa bruto -> normalizado -> ampliado -> superpuesto sobre ``rgb``."""
        cam = normalize_and_upsample(raw_map, rgb.shape[0])
        return overlay_with_lut(rgb, cam, self._lut, image_weight)
