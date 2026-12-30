"""Esquemas Pydantic v2 de petición y respuesta de la API (es-ES)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ErrorRespuesta(BaseModel):
    """Cuerpo de las respuestas de error."""

    detalle: str = Field(
        description="Descripción del error, redactada para la persona usuaria."
    )


class TelemetriaRespuesta(BaseModel):
    """Contadores agregados y anónimos para vigilar la deriva de dominio."""

    total_consultas: int = Field(description="Diagnósticos emitidos desde el arranque.")
    total_concluyentes: int = Field(description="Diagnósticos concluyentes.")
    total_no_concluyentes: int = Field(description="Diagnósticos «No concluyente».")
    tasa_no_concluyente: float = Field(
        ge=0.0, le=1.0, description="Fracción de diagnósticos «No concluyente»."
    )
    abstenciones_por_motivo: dict[str, int] = Field(
        description="Recuento de cada motivo de abstención."
    )
    latencia_media_ms: float = Field(
        description="Latencia media del servidor por diagnóstico (ms)."
    )


class SaludRespuesta(BaseModel):
    """Estado del servicio."""

    estado: str = Field(
        description="Estado general del servicio («operativo» o «no disponible»)."
    )
    listo: bool = Field(
        description="Indica si el modelo está cargado y admite diagnósticos."
    )
    arquitectura: str | None = Field(description="Arquitectura de la red cargada.")
    dispositivo: str | None = Field(
        description="Dispositivo de cómputo: «cpu» o «cuda»."
    )
    temperatura: float | None = Field(
        description="Temperatura T de la calibración posterior."
    )
    umbral_rechazo: float | None = Field(
        description="Umbral de rechazo τ de la puerta de abstención."
    )
    instancias: int | None = Field(
        default=None,
        description="Instancias independientes del modelo que atienden peticiones en paralelo.",
    )
    puerta_latente: bool | None = Field(
        default=None,
        description="Indica si la puerta dual incluye la comprobación latente de dominio.",
    )
    telemetria: TelemetriaRespuesta | None = Field(
        default=None,
        description=(
            "Contadores agregados y anónimos de este proceso (sin imágenes ni "
            "datos personales) para vigilar la deriva de dominio."
        ),
    )


class PuertaSeguridadRespuesta(BaseModel):
    """Configuración de la puerta dual de abstención del modelo."""

    activa: bool = Field(
        description="Indica si el modelo incluye la comprobación latente de dominio."
    )
    energia_maxima: float | None = Field(
        description="Energía libre máxima aceptada (cola de validación con corrección de Bonferroni)."
    )
    mahalanobis_maxima: float | None = Field(
        description="Distancia de Mahalanobis máxima aceptada (covarianza compartida; cola de validación con corrección de Bonferroni)."
    )
    fraccion_foliar_minima: float | None = Field(
        description="Fracción mínima de lámina foliar de referencia; solo bloquea si el modelo activa la barrera foliar, y en otro caso es informativa."
    )


class ModeloRespuesta(BaseModel):
    """Ficha técnica del modelo en servicio."""

    model_config = ConfigDict(extra="forbid")

    arquitectura: str = Field(
        description="Arquitectura de la red (identificador de timm)."
    )
    clases: list[str] = Field(
        description="Clases supervisadas, en el orden de los logits."
    )
    tamano_entrada: int = Field(description="Lado de la imagen de entrada, en píxeles.")
    temperatura: float = Field(
        description="Temperatura T ajustada sobre la validación."
    )
    umbral_rechazo: float = Field(description="Umbral τ de la confianza calibrada.")
    metricas_test: dict[str, float] = Field(
        description="Métricas sobre la partición interna de test."
    )
    eficiencia: dict[str, Any] = Field(
        description="Parámetros, tamaño, GMACs y latencias de referencia."
    )
    benchmark_ood_agregado: dict[str, float] = Field(
        description="AUROC OOD, FPR@95TPR y tasa de rechazo agregados."
    )
    datos_entrenamiento: list[dict[str, str]] = Field(
        description="Fuentes de datos de entrenamiento con su referencia, DOI y licencia."
    )
    aviso_agronomico: str = Field(
        description="Salvedad agronómica sobre los síntomas foliares de la yesca."
    )
    preprocesado: dict[str, Any] = Field(
        description="Transformaciones deterministas de desacoplamiento que aplica el modelo."
    )
    puerta_seguridad: PuertaSeguridadRespuesta = Field(
        description="Umbrales de la puerta dual de abstención."
    )
    benchmark_ood_intradominio: list[dict[str, Any]] = Field(
        description="Comparaciones OOD intradominio (NGLD y campo) y referencia entre dominios."
    )


class ProbabilidadClase(BaseModel):
    """Probabilidad calibrada de una clase."""

    clase: str = Field(description="Identificador de la clase.")
    etiqueta: str = Field(description="Nombre de la clase para mostrar.")
    probabilidad: float = Field(ge=0.0, le=1.0, description="Probabilidad calibrada.")


class ExplicacionXAI(BaseModel):
    """Vistas del mapa de activación Grad-CAM."""

    capa: str = Field(description="Resolución de la capa explicada.")
    clase_explicada: str = Field(
        description="Clase respecto a la que se calcula el mapa."
    )
    imagen_original: str = Field(
        description="Imagen de entrada 224×224 como data URL PNG."
    )
    imagen_superpuesta: str = Field(
        description="Mapa Grad-CAM sobre la imagen, como data URL PNG."
    )


class LatenciasMs(BaseModel):
    """Latencias medidas en el servidor, en milisegundos."""

    inferencia: float = Field(ge=0.0, description="Pasada del modelo y calibración.")
    xai: float = Field(ge=0.0, description="Cálculo y codificación de Grad-CAM.")
    total: float = Field(ge=0.0, description="Total en el servidor.")


class DiagnosticoRespuesta(BaseModel):
    """Resultado de un diagnóstico."""

    diagnostico: str = Field(
        description="Diagnóstico final o «No concluyente» si se abstiene."
    )
    es_concluyente: bool = Field(
        description=(
            "Verdadero si la confianza calibrada alcanza el umbral τ y la "
            "puntuación latente está dentro del dominio de entrenamiento."
        )
    )
    clase_candidata: str = Field(
        description="Clase de mayor probabilidad, aunque no sea concluyente."
    )
    etiqueta_candidata: str = Field(
        description="Nombre para mostrar de la clase candidata."
    )
    confianza: float = Field(ge=0.0, le=1.0, description="Confianza máxima calibrada.")
    motivo_abstencion: str | None = Field(
        default=None,
        description=(
            "Motivo principal de la abstención: baja confianza probabilística, "
            "atipicidad latente o cambio de dominio, o encuadre con insuficiente "
            "lámina foliar; nulo si el resultado es concluyente."
        ),
    )
    motivos_abstencion: list[str] = Field(
        default_factory=list,
        description="Todos los motivos por los que la puerta dual rechaza la imagen.",
    )
    fraccion_foliar: float | None = Field(
        default=None, description="Fracción de lámina foliar del encuadre."
    )
    umbral_rechazo: float = Field(description="Umbral τ aplicado.")
    temperatura: float = Field(description="Temperatura T aplicada.")
    probabilidades: list[ProbabilidadClase] = Field(
        description="Probabilidades calibradas de todas las clases."
    )
    avisos: list[str] = Field(
        description="Avisos agronómicos y de uso asociados al resultado."
    )
    xai: ExplicacionXAI | None = Field(
        description="Explicación Grad-CAM; nula si no se solicitó."
    )
    latencia_ms: LatenciasMs = Field(description="Latencias del servidor.")
