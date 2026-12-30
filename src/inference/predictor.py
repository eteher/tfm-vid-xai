"""Servicio de inferencia: decodificación segura, calibración y Grad-CAM.

El preprocesado replica el del cuaderno de entrenamiento: las transformaciones
deterministas de ``src.preprocessing.deconfounding`` que los metadatos del modelo
declaran activas (igualación de resolución efectiva y neutralización del fondo),
la reducción bicúbica a 224 px y la normalización de ImageNet en FP32. Lo único
añadido es la corrección de orientación EXIF, necesaria con fotografías de móvil,
que se aplica antes de redimensionar.

La decisión «No concluyente» combina la confianza calibrada con la puerta de
seguridad latente (energía libre, distancia de Mahalanobis y lámina foliar) si
el modelo exportado la incluye.

Las imágenes se procesan exclusivamente en memoria: nunca se escriben en disco
ni se registran sus bytes ni sus metadatos.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn
from torchvision import transforms as T

from src.calibration.metrics import softmax_with_temperature
from src.calibration.safety_gate import (
    LatentStatistics,
    SafetyThresholds,
    evaluate_safety_gate,
    free_energy,
    mahalanobis_min_distance,
)
from src.config import (
    CALIBRATION_FILENAME,
    CHECKPOINT_FILENAME,
    CLASS_DISPLAY_NAMES,
    LATENT_STATISTICS_FILENAME,
    METADATA_FILENAME,
    SAFETY_GATE_FILENAME,
    InferenceSettings,
)
from src.inference.messages import (
    ADAXIAL_ABAXIAL_NOTE,
    GENERAL_NOTICE,
    LOW_FOLIAGE_NOTE,
    NEAR_ZERO_FOLIAGE_FRACTION,
    XAI_NOTICE,
    YESCA_DIFFERENTIAL_NOTE,
    abstention_notes,
)
from src.preprocessing.deconfounding import (
    DeconfoundingFlags,
    foliar_fraction_exg,
    prepare_model_input,
)
from src.xai.gradcam import FastGradCam, find_terminal_layer

logger = logging.getLogger(__name__)

PNG_MIME: str = "image/png"
RGB_CHANNELS: int = 3
UINT8_MAX: float = 255.0
TAU_CONSISTENCY_TOLERANCE: float = 1e-9


class ImageRejectedError(Exception):
    """Una imagen no es admisible; ``message`` está redactado para el usuario."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class EmptyUploadError(ImageRejectedError):
    """El fichero recibido está vacío."""


class PayloadTooLargeError(ImageRejectedError):
    """El fichero supera el tamaño máximo permitido."""


class InvalidImageError(ImageRejectedError):
    """El contenido no es una imagen válida, o sus dimensiones no son admisibles."""


@dataclass(frozen=True)
class ClassProbability:
    """Probabilidad calibrada de una clase.

    Attributes:
        class_name: Identificador interno de la clase.
        label: Etiqueta legible en español.
        probability: Probabilidad calibrada en ``[0, 1]``.
    """

    class_name: str
    label: str
    probability: float


@dataclass(frozen=True)
class Prediction:
    """Resultado completo de un diagnóstico.

    Attributes:
        diagnosis: Etiqueta del diagnóstico o la etiqueta de abstención.
        top_class: Clase candidata (la de mayor probabilidad calibrada).
        top_label: Etiqueta legible de la clase candidata.
        confidence: Confianza máxima calibrada.
        is_conclusive: ``True`` si la puerta dual acepta la imagen (confianza
            calibrada ``>= τ`` y puntuación latente dentro del dominio).
        probabilities: Probabilidades de todas las clases, en orden fijo.
        notes: Avisos agronómicos y de uso en español.
        original_data_url: Imagen de entrada 224×224 como ``data:`` PNG.
        overlay_data_url: Mapa Grad-CAM superpuesto como ``data:`` PNG.
        inference_ms: Latencia de la inferencia del modelo.
        xai_ms: Latencia del cálculo y la codificación de Grad-CAM.
        total_ms: Latencia total en el servidor.
        abstention_reasons: Motivos por los que no es concluyente (vacío si lo es).
        foliar_fraction: Fracción de lámina foliar del encuadre, si se midió.
        energy: Energía libre calibrada, si la puerta latente está activa.
        mahalanobis: Distancia de Mahalanobis, si la puerta latente está activa.
    """

    diagnosis: str
    top_class: str
    top_label: str
    confidence: float
    is_conclusive: bool
    probabilities: tuple[ClassProbability, ...]
    notes: tuple[str, ...]
    original_data_url: str | None
    overlay_data_url: str | None
    inference_ms: float
    xai_ms: float
    total_ms: float
    abstention_reasons: tuple[str, ...] = ()
    foliar_fraction: float | None = None
    energy: float | None = None
    mahalanobis: float | None = None

    @property
    def abstention_reason(self) -> str | None:
        """Motivo principal de la abstención, o ``None`` si es concluyente."""
        return self.abstention_reasons[0] if self.abstention_reasons else None


@dataclass(frozen=True)
class SafetyComponents:
    """Puerta latente exportada junto al modelo.

    Attributes:
        thresholds: Umbrales de la puerta dual fijados con validación.
        statistics: Medias de clase y precisión del entrenamiento.
    """

    thresholds: SafetyThresholds
    statistics: LatentStatistics


def _to_data_url(array: NDArray[np.uint8], compress_level: int) -> str:
    """Codifica un array RGB como ``data:image/png;base64,...`` sin pasar por disco."""
    buffer = io.BytesIO()
    Image.fromarray(array, mode="RGB").save(
        buffer, format="PNG", compress_level=compress_level
    )
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:{PNG_MIME};base64,{encoded}"


def _read_json(path_text: str) -> dict[str, Any]:
    """Lee un fichero JSON UTF-8."""
    with open(path_text, encoding="utf-8") as handle:
        return json.load(handle)


class Predictor:
    """Modelo calibrado con puerta de abstención y explicación Grad-CAM.

    Cada instancia posee su propio modelo y su propio explicador, y un cerrojo
    interno serializa su uso porque los *hooks* de Grad-CAM modifican el estado
    del modelo. El paralelismo entre peticiones se obtiene con varias instancias
    independientes (:class:`src.inference.pool.PredictorPool`), no con un
    cerrojo global.
    """

    def __init__(
        self,
        settings: InferenceSettings,
        model: nn.Module,
        class_names: tuple[str, ...],
        metadata: dict[str, Any],
        temperature: float,
        tau: float,
        inconclusive_label: str,
        device: torch.device,
        safety: SafetyComponents | None = None,
    ) -> None:
        """Inicializa el predictor con el modelo ya cargado (usar :meth:`load`)."""
        self._settings = settings
        self._model = model
        self._class_names = class_names
        self._metadata = metadata
        self._temperature = temperature
        self._tau = tau
        self._inconclusive_label = inconclusive_label
        self._device = device
        self._input_size = int(metadata["input_size"])
        self._flags = DeconfoundingFlags.from_metadata(metadata.get("preprocessing"))
        self._safety = safety
        self._thresholds = safety.thresholds if safety else SafetyThresholds(tau=tau)
        normalization = metadata["normalization"]
        self._transform = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=normalization["mean"], std=normalization["std"]),
            ]
        )
        self._lock = threading.Lock()
        self._cam = FastGradCam(model, find_terminal_layer(model, self._input_size))

    @classmethod
    def load(cls, settings: InferenceSettings) -> Predictor:
        """Carga el modelo exportado, su calibración y sus metadatos.

        Args:
            settings: Configuración con el directorio del modelo.

        Returns:
            Predictor listo para inferir, con una pasada de calentamiento hecha.

        Raises:
            FileNotFoundError: Si falta alguno de los tres ficheros exportados.
        """
        model_dir = settings.model_dir
        paths = {
            name: model_dir / name
            for name in (CHECKPOINT_FILENAME, CALIBRATION_FILENAME, METADATA_FILENAME)
        }
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(f"Falta el fichero del modelo: {path}")
        Image.MAX_IMAGE_PIXELS = settings.max_image_pixels
        calibration = _read_json(str(paths[CALIBRATION_FILENAME]))
        metadata = _read_json(str(paths[METADATA_FILENAME]))
        checkpoint = torch.load(
            paths[CHECKPOINT_FILENAME], map_location="cpu", weights_only=True
        )
        class_names = tuple(checkpoint["class_names"])
        model = timm.create_model(
            checkpoint["arch"], pretrained=False, num_classes=len(class_names)
        )
        model.load_state_dict(checkpoint["state_dict"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device).eval()
        predictor = cls(
            settings=settings,
            model=model,
            class_names=class_names,
            metadata=metadata,
            temperature=float(calibration["temperature"]),
            tau=float(calibration["tau"]),
            inconclusive_label=str(calibration["inconclusive_label"]),
            device=device,
            safety=_load_safety(model_dir, float(calibration["tau"])),
        )
        predictor._warm_up()
        logger.info(
            "Modelo %s cargado en %s (T=%.4f, τ=%.4f, puerta latente=%s, preprocesado=%s)",
            checkpoint["arch"],
            device.type,
            predictor.temperature,
            predictor.tau,
            "activa" if predictor.has_latent_gate else "inactiva",
            predictor.preprocessing,
        )
        return predictor

    def clone(self) -> Predictor:
        """Crea una instancia independiente con una copia propia del modelo.

        Comparte los datos inmutables (umbrales, estadísticos latentes y
        metadatos) pero no el modelo, los *hooks* ni el cerrojo, de modo que dos
        clones pueden inferir y calcular Grad-CAM a la vez sin interferirse.

        Returns:
            Predictor nuevo, con su pasada de calentamiento hecha.
        """
        with self._lock, self._cam.suspended():
            model_copy = copy.deepcopy(self._model)
        clone = Predictor(
            settings=self._settings,
            model=model_copy,
            class_names=self._class_names,
            metadata=self._metadata,
            temperature=self._temperature,
            tau=self._tau,
            inconclusive_label=self._inconclusive_label,
            device=self._device,
            safety=self._safety,
        )
        clone._warm_up()
        return clone

    @property
    def has_latent_gate(self) -> bool:
        """Indica si el modelo incluye la puerta de seguridad latente."""
        return self._safety is not None

    @property
    def preprocessing(self) -> dict[str, Any]:
        """Preprocesado determinista activo del modelo."""
        return self._flags.to_metadata()

    @property
    def safety_thresholds(self) -> SafetyThresholds:
        """Umbrales de la puerta dual en uso."""
        return self._thresholds

    @property
    def architecture(self) -> str:
        """Nombre de la arquitectura de ``timm``."""
        return str(self._metadata["arch"])

    @property
    def device(self) -> str:
        """Dispositivo de cómputo (``cpu`` o ``cuda``)."""
        return self._device.type

    @property
    def temperature(self) -> float:
        """Temperatura T de la calibración."""
        return self._temperature

    @property
    def tau(self) -> float:
        """Umbral de rechazo τ."""
        return self._tau

    @property
    def class_names(self) -> tuple[str, ...]:
        """Clases supervisadas, en el orden de los logits."""
        return self._class_names

    @property
    def metadata(self) -> dict[str, Any]:
        """Metadatos exportados junto al modelo."""
        return self._metadata

    def _warm_up(self) -> None:
        """Ejecuta una pasada de inferencia y de Grad-CAM para evitar la latencia en frío."""
        blank = Image.new("RGB", (self._input_size, self._input_size))
        self.predict_image(blank, include_xai=True)

    def decode(self, data: bytes) -> Image.Image:
        """Decodifica y valida los bytes de una imagen, orientándola en vertical.

        La orientación EXIF se aplica antes de redimensionar para que las
        fotografías de móvil rotadas lleguen derechas al modelo; el resto de
        metadatos se descarta porque solo se conservan los píxeles.

        Args:
            data: Contenido del fichero subido.

        Returns:
            Imagen RGB orientada.

        Raises:
            EmptyUploadError: Si no hay contenido.
            PayloadTooLargeError: Si supera el tamaño máximo.
            InvalidImageError: Si no es una imagen válida o admisible.
        """
        settings = self._settings
        if not data:
            raise EmptyUploadError("El fichero está vacío.")
        if len(data) > settings.max_upload_bytes:
            limit_mb = settings.max_upload_bytes // (1024 * 1024)
            raise PayloadTooLargeError(
                f"El fichero supera el tamaño máximo permitido de {limit_mb} MB."
            )
        try:
            with Image.open(io.BytesIO(data)) as probe:
                probe.verify()
            with Image.open(io.BytesIO(data)) as image:
                self._check_header(image)
                image.load()
                return ImageOps.exif_transpose(image).convert("RGB")
        except InvalidImageError:
            raise
        except (
            UnidentifiedImageError,
            Image.DecompressionBombError,
            OSError,
            SyntaxError,
            ValueError,
            EOFError,
        ) as error:
            logger.warning(
                "Imagen rechazada por ser ilegible: %s", type(error).__name__
            )
            raise InvalidImageError(
                "El fichero no es una imagen válida o está dañado."
            ) from error

    def _check_header(self, image: Image.Image) -> None:
        """Valida formato real y dimensiones a partir de la cabecera.

        Raises:
            InvalidImageError: Si el formato, el tamaño o la proporción no son admisibles.
        """
        settings = self._settings
        if image.format not in settings.allowed_formats:
            raise InvalidImageError(
                "Formato de imagen no admitido; se aceptan JPEG, PNG y WebP."
            )
        width, height = image.size
        if min(width, height) < settings.min_side_px:
            raise InvalidImageError("La imagen es demasiado pequeña para analizarla.")
        if width * height > settings.max_image_pixels:
            raise InvalidImageError("La imagen tiene demasiados píxeles.")
        if max(width, height) / min(width, height) > settings.max_aspect_ratio:
            raise InvalidImageError(
                "La proporción de la imagen es excesiva; encuadre una hoja."
            )

    def preprocess(self, image: Image.Image) -> tuple[torch.Tensor, NDArray[np.uint8]]:
        """Aplica el preprocesado idéntico al del cuaderno de entrenamiento.

        Returns:
            Tensor normalizado ``(1, 3, S, S)`` en FP32 y la vista RGB ``uint8``
            ``(S, S, 3)`` que ve el modelo y sobre la que se dibuja el mapa.
        """
        resized = prepare_model_input(image, self._flags, self._input_size)
        tensor = self._transform(resized).unsqueeze(0).to(self._device)
        return tensor, np.asarray(resized, dtype=np.uint8)

    def predict(self, data: bytes, include_xai: bool = True) -> Prediction:
        """Diagnostica una imagen a partir de sus bytes.

        Args:
            data: Contenido del fichero subido.
            include_xai: Si es ``True``, calcula y devuelve Grad-CAM.

        Returns:
            Predicción completa.

        Raises:
            ImageRejectedError: Si la imagen no es admisible.
        """
        return self.predict_image(self.decode(data), include_xai)

    def predict_image(self, image: Image.Image, include_xai: bool = True) -> Prediction:
        """Diagnostica una imagen PIL ya decodificada y orientada.

        Args:
            image: Imagen RGB.
            include_xai: Si es ``True``, calcula y devuelve Grad-CAM.

        Returns:
            Predicción completa.
        """
        started = time.perf_counter()
        tensor, preview = self.preprocess(image)
        with self._lock:
            logits_tensor, embedding_tensor, raw_map = self._forward(tensor, include_xai)
        logits = logits_tensor.float().cpu().numpy()
        probabilities = softmax_with_temperature(logits, self._temperature)[0]
        top_index = int(np.argmax(probabilities))
        confidence = float(probabilities[top_index])
        top_class = self._class_names[top_index]
        energy, mahalanobis, foliar = self._safety_scores(
            image, logits, embedding_tensor
        )
        outcome = evaluate_safety_gate(
            np.array([confidence]), energy, mahalanobis, foliar, self._thresholds
        )
        reasons = outcome.reasons(0)
        is_conclusive = not reasons
        inference_done = time.perf_counter()

        original_url: str | None = None
        overlay_url: str | None = None
        if include_xai:
            if raw_map is None:
                raise RuntimeError("La pasada con XAI no devolvió el mapa de activación")
            overlay = self._cam.overlay(
                preview, raw_map, self._settings.xai_image_weight
            )
            level = self._settings.png_compress_level
            original_url = _to_data_url(preview, level)
            overlay_url = _to_data_url(overlay, level)
        finished = time.perf_counter()

        class_probabilities = tuple(
            ClassProbability(
                class_name=name,
                label=CLASS_DISPLAY_NAMES.get(name, name),
                probability=float(probability),
            )
            for name, probability in zip(self._class_names, probabilities, strict=True)
        )
        notes = self._build_notes(
            class_probabilities,
            top_class,
            confidence,
            reasons,
            include_xai,
            None if foliar is None else float(foliar[0]),
        )
        top_label = CLASS_DISPLAY_NAMES.get(top_class, top_class)
        logger.info(
            "Diagnóstico emitido: concluyente=%s, motivos de abstención=%d, latencia=%.1f ms",
            is_conclusive,
            len(reasons),
            (finished - started) * 1000.0,
        )
        return Prediction(
            diagnosis=top_label if is_conclusive else self._inconclusive_label,
            top_class=top_class,
            top_label=top_label,
            confidence=confidence,
            is_conclusive=is_conclusive,
            probabilities=class_probabilities,
            notes=notes,
            original_data_url=original_url,
            overlay_data_url=overlay_url,
            inference_ms=(inference_done - started) * 1000.0,
            xai_ms=(finished - inference_done) * 1000.0,
            total_ms=(finished - started) * 1000.0,
            abstention_reasons=reasons,
            foliar_fraction=None if foliar is None else float(foliar[0]),
            energy=None if energy is None else float(energy[0]),
            mahalanobis=None if mahalanobis is None else float(mahalanobis[0]),
        )

    def _forward(
        self, tensor: torch.Tensor, include_xai: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None, NDArray[np.float32] | None]:
        """Pasada única que entrega logits, *embedding* y, si se pide, el mapa Grad-CAM bruto.

        El *embedding* es el vector global previo a la capa lineal (1280-D en
        ``efficientnet_b0``); los logits salen de él con el clasificador, de modo
        que la parte convolucional se ejecuta una sola vez. Con ``include_xai``
        se habilita autograd solo para esa pasada y se retropropaga una única
        vez la puntuación de la clase candidata; sin él se usa ``inference_mode``.

        Returns:
            Logits ``(1, C)``, *embedding* ``(1, D)`` o ``None`` si la puerta
            latente no lo necesita y no hay XAI, y mapa 7×7 bruto o ``None``.
        """
        needs_embedding = (
            self._safety is not None and self._thresholds.max_mahalanobis is not None
        )
        if include_xai:
            with torch.enable_grad(), self._cam.capture():
                features = self._model.forward_features(tensor)
                embedding = self._model.forward_head(features, pre_logits=True)
                logits = self._model.get_classifier()(embedding)
                top_index = int(logits.argmax(dim=1).item())
                raw_map = self._cam.raw_map(logits[0, top_index])
            return logits.detach(), embedding.detach(), raw_map
        with torch.inference_mode():
            if not needs_embedding:
                return self._model(tensor), None, None
            features = self._model.forward_features(tensor)
            embedding = self._model.forward_head(features, pre_logits=True)
            return self._model.get_classifier()(embedding), embedding, None

    def _safety_scores(
        self,
        image: Image.Image,
        logits: NDArray[np.float32],
        embedding: torch.Tensor | None,
    ) -> tuple[
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
    ]:
        """Puntuaciones de la puerta latente; ``None`` si el modelo no la incluye."""
        if self._safety is None:
            return None, None, None
        thresholds = self._thresholds
        energy = (
            free_energy(logits, self._temperature)
            if thresholds.max_energy is not None
            else None
        )
        mahalanobis = (
            mahalanobis_min_distance(
                embedding.float().cpu().numpy(), self._safety.statistics
            )
            if embedding is not None
            else None
        )
        foliar = np.array([foliar_fraction_exg(image)])
        return energy, mahalanobis, foliar

    def _build_notes(
        self,
        probabilities: tuple[ClassProbability, ...],
        top_class: str,
        confidence: float,
        reasons: tuple[str, ...],
        include_xai: bool,
        foliar_fraction: float | None,
    ) -> tuple[str, ...]:
        """Compone los avisos agronómicos adecuados al resultado.

        La fracción foliar es informativa: solo cuando es prácticamente nula (no
        hay textura ni estructura de hoja) se añade el aviso de encuadre, sin
        forzar la abstención si el resto de comprobaciones la superan.
        """
        notes: list[str] = []
        yesca_probability = max(
            (p.probability for p in probabilities if p.class_name == "yesca"),
            default=0.0,
        )
        if (
            top_class == "yesca"
            or yesca_probability >= self._settings.yesca_note_probability
        ):
            notes.append(str(self._metadata["agronomic_disclaimer"]))
            notes.append(YESCA_DIFFERENTIAL_NOTE)
        if top_class == "mildiu" or reasons:
            notes.append(ADAXIAL_ABAXIAL_NOTE)
        notes.extend(abstention_notes(reasons, confidence, self._tau))
        if (
            foliar_fraction is not None
            and foliar_fraction < NEAR_ZERO_FOLIAGE_FRACTION
            and LOW_FOLIAGE_NOTE not in notes
        ):
            notes.append(LOW_FOLIAGE_NOTE)
        if include_xai:
            notes.append(XAI_NOTICE)
        notes.append(GENERAL_NOTICE)
        return tuple(notes)


def _load_safety(model_dir: Path, tau: float) -> SafetyComponents | None:
    """Carga la puerta latente si el modelo exportado la incluye.

    Args:
        model_dir: Directorio del modelo.
        tau: Umbral de confianza de la calibración.

    Returns:
        Componentes de seguridad, o ``None`` en modelos sin puerta latente
        (la decisión depende entonces solo de τ).

    Raises:
        FileNotFoundError: Si falta uno de los dos ficheros de la puerta.
    """
    gate_path = model_dir / SAFETY_GATE_FILENAME
    statistics_path = model_dir / LATENT_STATISTICS_FILENAME
    if not gate_path.is_file() and not statistics_path.is_file():
        return None
    for path in (gate_path, statistics_path):
        if not path.is_file():
            raise FileNotFoundError(f"Falta el fichero de la puerta de seguridad: {path}")
    thresholds = SafetyThresholds.from_dict(_read_json(str(gate_path)))
    with np.load(statistics_path) as archive:
        statistics = LatentStatistics(
            class_means=archive["class_means"].astype(np.float64),
            precision=archive["precision"].astype(np.float64),
            shrinkage=float(archive["shrinkage"]),
        )
    if abs(thresholds.tau - tau) > TAU_CONSISTENCY_TOLERANCE:
        raise ValueError("El τ de la puerta de seguridad no coincide con el de la calibración")
    return SafetyComponents(thresholds=thresholds, statistics=statistics)
