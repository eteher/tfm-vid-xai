# Imagen de CPU para servir la API y la PWA. Construcción desde la raíz:
#   docker build -t diagnostico-foliar-vid .
#   docker run --rm -p 8000:8000 diagnostico-foliar-vid
FROM python:3.11-slim

# Un único proceso de uvicorn: el grupo de predictores es seguro entre hilos y el
# limitador de tasa y la telemetría viven en memoria del proceso, de modo que con
# varios procesos los contadores quedarían repartidos y el límite se diluiría.
# El paralelismo lo aportan las instancias del grupo (TFM_POOL_SIZE), con un hilo
# de BLAS/OpenMP cada una.
# TFM_TRUST_PROXY_HEADERS=false: X-Forwarded-For se ignora salvo que se active
# de forma explícita detrás de un proxy inverso de confianza.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TFM_POOL_SIZE=2 \
    TFM_TRUST_PROXY_HEADERS=false \
    TFM_TORCH_THREADS=1

WORKDIR /app

COPY requirements.txt ./
# grad-cam (y con él OpenCV) es solo referencia offline: la imagen de producción
# usa el Grad-CAM nativo y no la instala.
RUN grep -v '^grad-cam' requirements.txt > requirements-runtime.txt \
    && pip install -r requirements-runtime.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY src ./src
COPY resultados/modelo ./resultados/modelo

# El contenedor no se ejecuta como superusuario y no necesita escribir en disco:
# las imágenes subidas solo se procesan en memoria.
RUN useradd --system --no-create-home --uid 10001 vid
USER vid

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/salud', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-proxy-headers"]
