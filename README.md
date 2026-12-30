# Diagnóstico foliar de la vid con explicabilidad

Clasificación de hojas de vid en cuatro clases (hoja sana, mildiu, oídio y
yesca) con una red `EfficientNet-B0` calibrada por escalado de temperatura, una
puerta de abstención («No concluyente») y mapas de activación Grad-CAM. Incluye
una API en FastAPI y una aplicación web progresiva (PWA) pensada para el móvil.

Los resultados de entrenamiento y evaluación, así como el modelo exportado
(`resultados/modelo/`), se generan con el cuaderno
`cuadernos/01_entrenamiento_comparativa_xai_colab.ipynb`.

## Estado congelado del modelo desplegado

Valores de `resultados/modelo/` (`metadatos_modelo.json`,
`calibracion_temperatura.json` y `puerta_seguridad.json`) y de las tablas de
`resultados/tablas/`.

### Arquitectura y canalización

- Arquitectura `efficientnet_b0` con la canalización `crudo_anisotropo`, elegida
  en la ablación del preprocesado **solo con la partición de validación**
  (`tabla_ablacion_mitigacion_dominio.md`).
- Cinco semillas (42, 123, 456, 789 y 2026): exactitud media en el test interno
  del 99,27 % (mediana del 99,21 %), 15,58 MB en disco y 21,88 ms de latencia
  p50 en CPU (`tabla_comparativa_modelos.md`).
- Modelo desplegado (semilla 42): exactitud en el test interno del 99,52 % y
  Macro-F1 de 0,9958.

### Calibración y puerta dual de abstención

- *Temperature Scaling* ajustado en validación: T = 1,7884. En el test interno,
  ECE = 0,0066 y NLL de 0,0319 a 0,0242 (`tabla_calibracion.md`).
- Puerta dual con corrección de Bonferroni (`alpha_total` = 0,05):
  - confianza calibrada τ = 0,9053;
  - energía libre E(x; T) ≤ −4,5899;
  - distancia de Mahalanobis con covarianza compartida d_M(x) ≤ 98,61
    (contracción de Ledoit-Wolf de 0,0128).
- La fracción foliar es solo informativa (`use_foliar_gate: false`).
- En el test interno, la puerta dual da una cobertura del 96,99 % con una
  exactitud selectiva del 99,67 % (`tabla_puerta_dual_cobertura.md`).
- *Benchmark* OOD intradominio (NGLD *Bacterial Leaf Spot*, nunca usada en el
  entrenamiento): AUROC_OOD = 0,9368 (`tabla_benchmark_ood.md`).

### Explicabilidad y servicio

- `FastGradCam` vectorizado: añade de 7 a 12 ms en CPU por imagen. La ida y
  vuelta completa de `POST /api/diagnosticar` con Grad-CAM incluido es de
  104 a 178 ms.
- Despliegue con `uvicorn --workers 1` y un grupo de predictores
  (`PredictorPool`); véase «Concurrencia».
- Resultados: 28 figuras PNG en `resultados/figuras/` y 34 tablas, cada una en
  CSV y en Markdown, en `resultados/tablas/`.
- Pruebas: 312 automatizadas con `pytest`.

### Datos de entrenamiento (CC BY 4.0)

- Dharrao *et al.* (2025), *Niphad Grape Leaf Disease Dataset* (NGLD), DOI
  [10.17632/8nnd2ypcv3.5](https://doi.org/10.17632/8nnd2ypcv3.5).
- Alessandrini *et al.* (2021b), *ESCA-dataset*, DOI
  [10.17632/89cnxc58kj.1](https://doi.org/10.17632/89cnxc58kj.1).

## Requisitos

- Python 3.11 o superior.
- Dependencias de `requirements.txt`. La inferencia funciona en CPU.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

En Linux o macOS, la activación es `source .venv/bin/activate`.

`timm==1.0.11` exige una versión de PyTorch que todavía incluya
`torch.jit.interface`; por eso `torch` y `torchvision` están fijados.

## Lanzar la aplicación web en local

Desde la raíz del repositorio:

```powershell
uvicorn src.api.app:app --reload
```

La interfaz queda disponible en <http://127.0.0.1:8000/> y la documentación
interactiva de la API en <http://127.0.0.1:8000/docs>. El modelo se carga una
sola vez al arrancar, con una pasada de calentamiento.

Por defecto se usa el modelo de `resultados/modelo/`. Para probar otro
directorio con los mismos tres ficheros (`mejor_modelo.pth`,
`calibracion_temperatura.json` y `metadatos_modelo.json`), defina la variable de
entorno `TFM_MODEL_DIR`:

```powershell
$env:TFM_MODEL_DIR = "C:\ruta\al\modelo"
uvicorn src.api.app:app
```

### Concurrencia

El servidor mantiene un grupo de instancias independientes del predictor (cada
una con su propio modelo y su propio Grad-CAM, de modo que no comparten
*hooks* ni estado). Cada petición toma una instancia libre de una cola y la
ejecuta en un hilo (`anyio.to_thread`), sin bloquear el bucle de eventos. Si
ninguna queda libre en `pool_wait_timeout_s` (30 s), responde `503`.

| Variable de entorno | Efecto | Valor por defecto |
|---|---|---|
| `TFM_POOL_SIZE` | Número de instancias por proceso. | `min(2, núcleos de CPU)` |
| `TFM_TORCH_THREADS` | Hilos intraoperador de PyTorch por proceso. | Valor de PyTorch |

El servicio se ejecuta en **un único proceso** de `uvicorn`: el grupo de
predictores es seguro entre hilos, y el limitador de tasa y la telemetría viven
en la memoria de ese proceso, de modo que con varios procesos los contadores
quedarían repartidos y el límite se diluiría. Para aprovechar más núcleos
aumente `TFM_POOL_SIZE` (instancias concurrentes) y `TFM_TORCH_THREADS`:

```powershell
$env:TFM_POOL_SIZE = "2"
$env:TFM_TORCH_THREADS = "2"
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --workers 1
```

Si en algún despliegue se usaran varios procesos, el límite de tasa y la
telemetría pasarían a ser por proceso; para un límite global debe aplicarse en el
proxy inverso.

### Explicaciones: Grad-CAM nativo

Las explicaciones de la API las calcula `FastGradCam` (`src/xai/gradcam.py`):
una sola pasada con un *hook* en la capa terminal 7×7, sin OpenCV ni
`pytorch_grad_cam`. La biblioteca `grad-cam` figura en `requirements.txt` solo
como **referencia fuera de línea** (pruebas de paridad, *benchmark* de latencia y
las variantes Grad-CAM 14×14 y Grad-CAM++ del cuaderno); la imagen de contenedor
no la instala.

### Límite de tasa y telemetría anónima

`POST /api/diagnosticar` admite por defecto 30 peticiones por minuto y dirección
IP (ventana deslizante en memoria). Al superarlo responde `429` con el detalle en
español y la cabecera `Retry-After`. Se ajusta con `TFM_RATE_LIMIT_REQUESTS`
(`0` lo desactiva). El límite identifica al cliente por la dirección del socket:
la cabecera `X-Forwarded-For` **se ignora por defecto** porque un cliente puede
falsificarla y rotar direcciones inventadas para eludir el límite. Solo detrás de
un proxy inverso de confianza que sobrescriba esa cabecera, active
`TFM_TRUST_PROXY_HEADERS=true`: entonces se usa su último valor (el añadido por
ese proxy).

`GET /api/salud` incluye `telemetria`, con contadores agregados de ese proceso
(`total_consultas`, `total_concluyentes`, `total_no_concluyentes`,
`tasa_no_concluyente`, `abstenciones_por_motivo` y `latencia_media_ms`) para
vigilar la deriva de dominio: un aumento sostenido de «No concluyente» sugiere
fotografías fuera de lo habitual. Solo son contadores en memoria: no se guardan
imágenes, direcciones IP ni marcas de tiempo por consulta. Los contadores
son los de un único proceso (véase «Concurrencia»).

### Contenedor

```powershell
docker build -t diagnostico-foliar-vid .
docker run --rm -p 8000:8000 diagnostico-foliar-vid
```

La imagen (CPU, Python 3.11, usuario sin privilegios) ejecuta `uvicorn` con
`--workers 1` y sin `--proxy-headers`, con `TFM_TRUST_PROXY_HEADERS=false`, dos
instancias del modelo en el grupo y un hilo de BLAS/OpenMP, y comprueba su estado
contra `/api/salud`. Incluye solo `src/` y `resultados/modelo/`, y no instala
`grad-cam` ni OpenCV.

### Abrirla desde un teléfono móvil en la misma red Wi-Fi

1. Arranque el servidor escuchando en todas las interfaces:

   ```powershell
   uvicorn src.api.app:app --host 0.0.0.0 --port 8000
   ```

2. Averigüe la dirección IP del ordenador en la red local (`ipconfig` en
   Windows; `ip addr` en Linux), por ejemplo `192.168.1.20`.
3. Compruebe que el cortafuegos del ordenador permite conexiones entrantes al
   puerto 8000 en redes privadas.
4. Con el teléfono conectado a la misma red Wi-Fi, abra en el navegador
   `http://192.168.1.20:8000/`.
5. Pulse «Hacer fotografía» para usar la cámara trasera o «Elegir de la
   galería» para seleccionar una imagen existente.

La aplicación funciona por HTTP en la red local, pero los navegadores solo
permiten registrar el *service worker* (modo sin conexión e instalación como
aplicación) en contextos seguros: `localhost` o HTTPS. Sin él, el diagnóstico
funciona igual, pero el cascarón de la aplicación no se guarda en el
dispositivo. Para instalarla como PWA, sírvala tras un proxy con HTTPS.

## Capturas sin conexión

Si no hay conexión al hacer una fotografía en el campo, la aplicación la
sanea en el `<canvas>` (sin EXIF ni GPS) y guarda el JPEG limpio, la marca de
tiempo y una nota opcional (140 caracteres como máximo) en IndexedDB, en el
almacén `cola_campo`. La tarjeta muestra «Guardada en cola local sin conexión
(pendiente de diagnóstico)». Al recuperarse la conexión, la cola se procesa por
lotes de forma automática; también puede lanzarse con «Procesar cola» y
vaciarse con «Vaciar cola». Las imágenes de la cola solo existen en el
dispositivo hasta que se diagnostican o se vacía la cola.

## Privacidad

- En el dispositivo, la fotografía se orienta, se reduce a un lado máximo de
  1024 px y se recodifica como JPEG (calidad 0,88) en un `<canvas>`. El
  resultado no contiene metadatos EXIF ni coordenadas GPS.
- En el servidor, la imagen se procesa solo en memoria (`io.BytesIO`): no se
  escribe en disco ni se registran sus bytes ni sus metadatos. Los ficheros
  subidos que superan 1 MB tampoco se vuelcan a ficheros temporales.
- Las imágenes recibidas directamente por la API, sin pasar por la web, se
  orientan según su etiqueta EXIF antes de redimensionarlas y el resto de
  metadatos se ignora.

## API

| Método y ruta | Descripción |
|---|---|
| `GET /api/salud` | Estado del servicio, arquitectura, dispositivo, T, τ y disponibilidad. |
| `GET /api/modelo` | Ficha técnica: clases, métricas de test, eficiencia, benchmark OOD y aviso agronómico. |
| `POST /api/diagnosticar` | Diagnóstico de una imagen (`archivo`, `multipart/form-data`); `incluir_xai` opcional (formulario o parámetro de consulta, `true` por defecto). |

Códigos de error de `/api/diagnosticar`, con cuerpo `{"detalle": "..."}` en
español: `400` fichero vacío, `413` fichero o petición demasiado grandes
(máximo 10 MB), `415` tipo de contenido no admitido (JPEG, PNG o WebP), `422`
imagen corrupta, demasiado pequeña, con proporción excesiva o campo ausente, y
`503` modelo no disponible.

La puerta de abstención es dual. Una imagen es concluyente solo si la confianza
máxima calibrada alcanza τ **y**, cuando el modelo exportado incluye
`puerta_seguridad.json` y `estadisticos_latentes.npz`, su energía libre y su
distancia de Mahalanobis a las medias de clase (en el espacio de *embeddings*)
no superan los umbrales fijados con la validación en dominio. La distancia de
Mahalanobis usa una covarianza compartida por todas las clases (Lee *et al.*,
2018) y la corrección de Bonferroni reparte entre las barreras una abstención
total de validación de 0,05 (`alpha_total` en `puerta_seguridad.json`). La
fracción foliar del encuadre es informativa y solo bloquea si el modelo exportado
declara `use_foliar_gate: true` (si el fichero no declara esa clave, la barrera
se activa cuando incluye un mínimo foliar); con una fracción prácticamente nula
se añade un aviso sin forzar la abstención. En caso contrario la respuesta tiene
`es_concluyente: false` y
`diagnostico: "No concluyente"`, conserva la clase candidata y el vector de
probabilidades, e incluye `motivo_abstencion` (el principal), `motivos_abstencion`
(todos) y `fraccion_foliar`. Los motivos posibles son «baja confianza
probabilística», «atipicidad latente o cambio de dominio» y, solo con la barrera
foliar activa, «encuadre con insuficiente lámina foliar». Un modelo exportado
sin esos ficheros funciona solo con τ. `GET /api/salud` informa de `instancias` y de si la
puerta latente está activa.

## Pruebas y comprobaciones

```powershell
ruff check src tests
pytest
```

Las pruebas de inferencia y de la API usan el modelo exportado real y
fotografías de `datos/campo_espana_2026/` (solo inferencia).

## Ejecutar el cuaderno de entrenamiento y evaluación en Colab

El cuaderno `cuadernos/01_entrenamiento_comparativa_xai_colab.ipynb` contiene
todo el flujo: datos y partición sin fugas (Parte 1), ablación del preprocesado
y elección de la canalización solo con validación (Parte 2), *benchmark* de
arquitecturas con cinco semillas (Parte 3), calibración, puerta dual y análisis
de costes (Parte 4), referencias clásicas y controles de preprocesado (Parte 5),
fidelidad XAI y fondo en `sana` (Parte 6), campo y *benchmark* OOD (Parte 7) y
exportación (Parte 8).

1. Suba a `MyDrive/TFM_Vid_Datasets/` los ficheros
   `Niphad Grape Leaf Disease Dataset (NGLD).zip`, `89cnxc58kj-1.zip` y
   `campo_espana_2026.zip`.
2. Abra el cuaderno en Colab y seleccione «Entorno de ejecución > Cambiar tipo >
   GPU T4».
3. Ejecute todas las celdas en orden («Entorno de ejecución > Ejecutar todo»).
   El cuaderno es autocontenido: incluye los módulos de preprocesado, puerta de
   seguridad, estadística y controles de `src/`. Entrena 26
   modelos (9 de la ablación y 17 adicionales del *benchmark*; las tres semillas
   de `efficientnet_b0` con la canalización elegida se reutilizan), de modo que la
   duración depende de la GPU asignada.
4. Descargue `resultados_tfm.zip` al terminar.
5. Copie el contenido de `resultados/modelo/` (incluidos `mejor_modelo.pth`,
   `calibracion_temperatura.json`, `metadatos_modelo.json`,
   `puerta_seguridad.json` y `estadisticos_latentes.npz`) a `resultados/modelo/`
   del repositorio, y las tablas y figuras a `resultados/tablas/` y
   `resultados/figuras/`.

## Advertencia agronómica

Los síntomas foliares de la yesca (raya de tigre) son una manifestación tardía
e interanual de una enfermedad vascular de la madera; no constituyen un
diagnóstico temprano de la madera. Los resultados son orientativos y no
sustituyen la inspección de un técnico de campo. En la evaluación externa en
campo (`resultados/tablas/tabla_evaluacion_campo_dominio.md`) el rendimiento
fuera del dominio de entrenamiento es claramente inferior al de la partición
interna de test.
