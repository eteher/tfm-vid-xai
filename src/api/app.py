"""Aplicación FastAPI: diagnóstico foliar calibrado con explicación Grad-CAM.

Las imágenes se procesan solo en memoria. Ni los bytes ni los metadatos de las
fotografías se escriben en disco o en el registro de eventos.

La inferencia y Grad-CAM se ejecutan en hilos, sobre un grupo de instancias
independientes del modelo, de modo que el bucle de eventos nunca se bloquea y
varias peticiones avanzan en paralelo.

Arranque local: ``uvicorn src.api.app:app --reload``. Para escalar a varios
procesos, véase ``--workers`` en el ``README.md``.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartParser

from src.api.concurrency import InferenceDispatcher
from src.api.middleware import (
    BodyLimitMiddleware,
    RateLimitMiddleware,
    SecurityHeadersMiddleware,
)
from src.api.schemas import (
    DiagnosticoRespuesta,
    ErrorRespuesta,
    ExplicacionXAI,
    LatenciasMs,
    ModeloRespuesta,
    ProbabilidadClase,
    PuertaSeguridadRespuesta,
    SaludRespuesta,
    TelemetriaRespuesta,
)
from src.api.telemetry import DriftTelemetry
from src.config import InferenceSettings
from src.inference.pool import PoolExhaustedError, PredictorPool
from src.inference.predictor import (
    EmptyUploadError,
    ImageRejectedError,
    PayloadTooLargeError,
    Prediction,
    Predictor,
)
from src.logging_utils import configure_logging

logger = logging.getLogger(__name__)

API_TITLE: str = "Diagnóstico foliar de la vid"
API_VERSION: str = "1.0.0"
API_DESCRIPTION: str = (
    "Clasificación de hojas de vid (hoja sana, mildiu, oídio y yesca) con "
    "probabilidades calibradas por escalado de temperatura, puerta dual de "
    "abstención («No concluyente» si la confianza calibrada no alcanza el umbral τ "
    "o la imagen es atípica respecto al dominio de entrenamiento) y mapa de "
    "activación Grad-CAM.\n\n"
    "**Aviso agronómico.** Los síntomas foliares de la yesca (raya de tigre) "
    "son una manifestación tardía e interanual de una enfermedad vascular de "
    "la madera; no constituyen un diagnóstico temprano de la madera. El "
    "resultado es orientativo y no sustituye la inspección de un técnico.\n\n"
    "**Privacidad.** Las fotografías se procesan en memoria y no se guardan."
)
XAI_LAYER_LABEL: str = "Grad-CAM 7×7 (capa terminal)"
NOT_READY_DETAIL: str = "El modelo aún no está disponible."
HTTP_STATUS_DETAILS: dict[int, str] = {
    404: "Recurso no encontrado.",
    405: "Método no permitido.",
}
FIELD_REQUIRED_DETAIL: str = "Falta el campo «archivo» con la imagen a diagnosticar."
INVALID_FIELD_DETAIL: str = "La petición contiene un valor no válido."
ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    400: {"model": ErrorRespuesta, "description": "Fichero vacío."},
    413: {"model": ErrorRespuesta, "description": "Fichero demasiado grande."},
    415: {"model": ErrorRespuesta, "description": "Tipo de contenido no admitido."},
    422: {"model": ErrorRespuesta, "description": "Imagen corrupta o no válida."},
    503: {
        "model": ErrorRespuesta,
        "description": "Modelo no disponible o servicio saturado.",
    },
}


def _telemetry_response(telemetry: DriftTelemetry) -> TelemetriaRespuesta:
    """Convierte la instantánea de contadores al esquema de la API."""
    snapshot = telemetry.snapshot()
    return TelemetriaRespuesta(
        total_consultas=snapshot.total_queries,
        total_concluyentes=snapshot.conclusive,
        total_no_concluyentes=snapshot.inconclusive,
        tasa_no_concluyente=snapshot.inconclusive_rate,
        abstenciones_por_motivo=snapshot.abstentions_by_reason,
        latencia_media_ms=snapshot.mean_latency_ms,
    )


def _to_response(prediction: Prediction, predictor: Predictor) -> DiagnosticoRespuesta:
    """Convierte la predicción interna en el esquema público de la API."""
    xai: ExplicacionXAI | None = None
    if prediction.original_data_url and prediction.overlay_data_url:
        xai = ExplicacionXAI(
            capa=XAI_LAYER_LABEL,
            clase_explicada=prediction.top_class,
            imagen_original=prediction.original_data_url,
            imagen_superpuesta=prediction.overlay_data_url,
        )
    return DiagnosticoRespuesta(
        diagnostico=prediction.diagnosis,
        es_concluyente=prediction.is_conclusive,
        clase_candidata=prediction.top_class,
        etiqueta_candidata=prediction.top_label,
        confianza=prediction.confidence,
        motivo_abstencion=prediction.abstention_reason,
        motivos_abstencion=list(prediction.abstention_reasons),
        fraccion_foliar=prediction.foliar_fraction,
        umbral_rechazo=predictor.tau,
        temperatura=predictor.temperature,
        probabilidades=[
            ProbabilidadClase(
                clase=item.class_name,
                etiqueta=item.label,
                probabilidad=item.probability,
            )
            for item in prediction.probabilities
        ],
        avisos=list(prediction.notes),
        xai=xai,
        latencia_ms=LatenciasMs(
            inferencia=prediction.inference_ms,
            xai=prediction.xai_ms,
            total=prediction.total_ms,
        ),
    )


def _model_card(predictor: Predictor) -> ModeloRespuesta:
    """Compone la ficha técnica a partir de los metadatos exportados."""
    metadata = predictor.metadata
    thresholds = predictor.safety_thresholds
    return ModeloRespuesta(
        arquitectura=predictor.architecture,
        clases=list(predictor.class_names),
        tamano_entrada=int(metadata["input_size"]),
        temperatura=predictor.temperature,
        umbral_rechazo=predictor.tau,
        metricas_test=metadata["test_metrics"],
        eficiencia=metadata["efficiency"],
        benchmark_ood_agregado=metadata["ood_benchmark_aggregate"],
        datos_entrenamiento=metadata["training_data"],
        aviso_agronomico=str(metadata["agronomic_disclaimer"]),
        preprocesado=predictor.preprocessing,
        puerta_seguridad=PuertaSeguridadRespuesta(
            activa=predictor.has_latent_gate,
            energia_maxima=thresholds.max_energy,
            mahalanobis_maxima=thresholds.max_mahalanobis,
            fraccion_foliar_minima=thresholds.min_foliar_fraction,
        ),
        benchmark_ood_intradominio=list(metadata.get("ood_benchmark_intradomain", [])),
    )


def create_app(settings: InferenceSettings | None = None) -> FastAPI:
    """Construye la aplicación FastAPI.

    Args:
        settings: Configuración; si es ``None`` se lee del entorno
            (``TFM_MODEL_DIR`` sustituye al directorio del modelo).

    Returns:
        Aplicación con la API, los middleware y la PWA estática montada en ``/``.
    """
    resolved = settings or InferenceSettings.from_environment()
    # Starlette vuelca a un fichero temporal en disco los ficheros subidos que
    # superan este tamaño (1 MB por defecto). Se amplía hasta el límite del
    # cuerpo para que las fotografías permanezcan siempre en memoria.
    MultiPartParser.spool_max_size = (
        resolved.max_upload_bytes + resolved.multipart_overhead_bytes
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """Carga el grupo de predictores una sola vez y lo libera al apagar."""
        configure_logging()
        pool = await run_in_threadpool(PredictorPool.load, resolved)
        application.state.dispatcher = InferenceDispatcher(
            pool, resolved.pool_wait_timeout_s
        )
        application.state.telemetry = DriftTelemetry()
        try:
            yield
        finally:
            application.state.dispatcher = None

    app = FastAPI(
        title=API_TITLE,
        version=API_VERSION,
        description=API_DESCRIPTION,
        lifespan=lifespan,
    )
    app.add_middleware(
        BodyLimitMiddleware,
        max_body_bytes=resolved.max_upload_bytes + resolved.multipart_overhead_bytes,
    )
    app.add_middleware(
        RateLimitMiddleware,
        max_requests=resolved.rate_limit_requests,
        window_s=resolved.rate_limit_window_s,
        max_tracked=resolved.rate_limit_max_tracked,
        trust_proxy_headers=resolved.trust_proxy_headers,
    )
    app.add_middleware(SecurityHeadersMiddleware)

    def get_dispatcher(request: Request) -> InferenceDispatcher:
        dispatcher: InferenceDispatcher | None = getattr(
            request.app.state, "dispatcher", None
        )
        if dispatcher is None:
            raise HTTPException(status_code=503, detail=NOT_READY_DETAIL)
        return dispatcher

    def get_predictor(request: Request) -> Predictor:
        return get_dispatcher(request).pool.reference

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        _request: Request, error: StarletteHTTPException
    ) -> JSONResponse:
        detail = HTTP_STATUS_DETAILS.get(error.status_code, str(error.detail))
        return JSONResponse(
            {"detalle": detail},
            status_code=error.status_code,
            headers=getattr(error, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request, error: RequestValidationError
    ) -> JSONResponse:
        missing_file = any(
            item.get("loc", ())[-1:] == ("archivo",) for item in error.errors()
        )
        detail = FIELD_REQUIRED_DETAIL if missing_file else INVALID_FIELD_DETAIL
        return JSONResponse({"detalle": detail}, status_code=422)

    @app.get("/api/salud", response_model=SaludRespuesta, tags=["Servicio"])
    async def health(request: Request) -> SaludRespuesta:
        """Estado del servicio y parámetros de calibración en uso."""
        dispatcher: InferenceDispatcher | None = getattr(
            request.app.state, "dispatcher", None
        )
        if dispatcher is None:
            return SaludRespuesta(
                estado="no disponible",
                listo=False,
                arquitectura=None,
                dispositivo=None,
                temperatura=None,
                umbral_rechazo=None,
            )
        predictor = dispatcher.pool.reference
        return SaludRespuesta(
            estado="operativo",
            listo=True,
            arquitectura=predictor.architecture,
            dispositivo=predictor.device,
            temperatura=predictor.temperature,
            umbral_rechazo=predictor.tau,
            instancias=dispatcher.pool.size,
            puerta_latente=predictor.has_latent_gate,
            telemetria=_telemetry_response(request.app.state.telemetry),
        )

    @app.get(
        "/api/modelo",
        response_model=ModeloRespuesta,
        responses={503: ERROR_RESPONSES[503]},
        tags=["Servicio"],
    )
    async def model_info(request: Request) -> ModeloRespuesta:
        """Ficha técnica del modelo: métricas, eficiencia, OOD y aviso agronómico."""
        return _model_card(get_predictor(request))

    @app.post(
        "/api/diagnosticar",
        response_model=DiagnosticoRespuesta,
        responses=ERROR_RESPONSES,
        tags=["Diagnóstico"],
    )
    async def diagnose(
        request: Request,
        archivo: Annotated[
            UploadFile, File(description="Fotografía de una hoja (JPEG, PNG o WebP).")
        ],
        incluir_xai_formulario: Annotated[
            bool | None,
            Form(alias="incluir_xai", description="Incluir el mapa Grad-CAM."),
        ] = None,
        incluir_xai: Annotated[
            bool | None, Query(description="Incluir el mapa Grad-CAM.")
        ] = None,
    ) -> DiagnosticoRespuesta:
        """Diagnostica una fotografía y, si se pide, devuelve su explicación Grad-CAM."""
        dispatcher = get_dispatcher(request)
        predictor = dispatcher.pool.reference
        content_type = (archivo.content_type or "").split(";")[0].strip().lower()
        if content_type not in resolved.allowed_mime_types:
            raise HTTPException(
                status_code=415,
                detail="Tipo de fichero no admitido; se aceptan JPEG, PNG y WebP.",
            )
        data = await archivo.read(resolved.max_upload_bytes + 1)
        include_xai = next(
            (
                flag
                for flag in (incluir_xai_formulario, incluir_xai)
                if flag is not None
            ),
            True,
        )
        try:
            prediction = await dispatcher.predict(data, include_xai)
        except PoolExhaustedError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except EmptyUploadError as error:
            raise HTTPException(status_code=400, detail=error.message) from error
        except PayloadTooLargeError as error:
            raise HTTPException(status_code=413, detail=error.message) from error
        except ImageRejectedError as error:
            raise HTTPException(status_code=422, detail=error.message) from error
        request.app.state.telemetry.record(
            prediction.is_conclusive, prediction.abstention_reasons, prediction.total_ms
        )
        return _to_response(prediction, predictor)

    if resolved.web_dir.is_dir():
        app.mount("/", StaticFiles(directory=resolved.web_dir, html=True), name="web")
    else:
        logger.warning("No existe el directorio de la web: %s", resolved.web_dir)
    return app


app = create_app()
