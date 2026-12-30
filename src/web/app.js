/* Punto de entrada de la PWA: conecta la captura, el saneado, la API, la cola sin conexión y la vista. */

import { ErrorApi, diagnosticar, obtenerModelo } from "./js/api.js";
import {
  contarCola,
  eliminarDeCola,
  encolar,
  liberarCaptura,
  listarCola,
  reclamarCaptura,
  vaciarCola,
} from "./js/cola.js";
import { sanearImagen } from "./js/imagen.js";
import {
  establecerModo,
  establecerOpacidad,
  marcarFichaNoDisponible,
  mostrarEstado,
  mostrarResultado,
  pintarCola,
  pintarFicha,
  pintarResultadosCola,
} from "./js/vista.js";

const MENSAJE_PREPARANDO = "Preparando la imagen en el dispositivo…";
const MENSAJE_ANALIZANDO = "Analizando la hoja…";
const MENSAJE_FICHA_ERROR = "No se pudo cargar la ficha técnica del modelo.";
const MENSAJE_GUARDADA = "Guardada en cola local sin conexión (pendiente de diagnóstico)";
const MENSAJE_SIN_RED_COLA = "Sin conexión: las capturas pendientes se enviarán cuando vuelva la señal.";
const MENSAJE_COLA_ERROR = "No se pudo guardar la captura en el dispositivo.";
const MENSAJE_COLA_VACIADA = "Cola local vaciada.";
const RUTA_SERVICE_WORKER = "sw.js";
const ETIQUETA_SINCRONIZACION = "procesar-cola-campo";
const ESTADO_SIN_RED = 0;
const ESTADO_ERROR_SERVIDOR_MINIMO = 500;

const estado = document.getElementById("estado");
const entradas = [document.getElementById("entrada-camara"), document.getElementById("entrada-galeria")];
const casillaXai = document.getElementById("opcion-xai");
const campoNota = document.getElementById("nota-captura");
const botonProcesarCola = document.getElementById("cola-procesar");
const botonVaciarCola = document.getElementById("cola-vaciar");
const botones = document.querySelectorAll(".boton");
const resultadosCola = [];
let ocupado = false;

function bloquear(bloqueado) {
  ocupado = bloqueado;
  for (const entrada of entradas) entrada.disabled = bloqueado;
  for (const boton of botones) boton.setAttribute("aria-disabled", String(bloqueado));
  botonProcesarCola.disabled = bloqueado;
  botonVaciarCola.disabled = bloqueado;
}

async function refrescarCola() {
  try {
    pintarCola(await listarCola(), navigator.onLine);
  } catch (error) {
    mostrarEstado(estado, error.message, "error");
  }
}

async function solicitarSincronizacion() {
  if (!("serviceWorker" in navigator)) return;
  const registro = await navigator.serviceWorker.ready;
  if ("sync" in registro) {
    await registro.sync.register(ETIQUETA_SINCRONIZACION);
  }
}

async function guardarEnCola(imagen) {
  try {
    await encolar(imagen, campoNota.value);
  } catch {
    mostrarEstado(estado, MENSAJE_COLA_ERROR, "error");
    return;
  }
  campoNota.value = "";
  mostrarEstado(estado, MENSAJE_GUARDADA, "cola");
  await refrescarCola();
  solicitarSincronizacion().catch(() => {
    /* Sin sincronización en segundo plano, la cola se procesa al volver la conexión con la página abierta. */
  });
}

async function procesar(fichero) {
  if (!fichero || ocupado) return;
  bloquear(true);
  try {
    mostrarEstado(estado, MENSAJE_PREPARANDO);
    const imagen = await sanearImagen(fichero);
    if (!navigator.onLine) {
      await guardarEnCola(imagen);
      return;
    }
    mostrarEstado(estado, MENSAJE_ANALIZANDO);
    try {
      const { datos, idaVueltaMs } = await diagnosticar(imagen, casillaXai.checked);
      mostrarEstado(estado, "");
      mostrarResultado(datos, idaVueltaMs);
    } catch (error) {
      if (error instanceof ErrorApi && error.estado === ESTADO_SIN_RED) {
        await guardarEnCola(imagen);
        return;
      }
      throw error;
    }
  } catch (error) {
    mostrarEstado(estado, error.message, "error");
  } finally {
    bloquear(false);
  }
}

/* Cerrojo síncrono: se activa antes de cualquier `await` para que dos disparos
   casi simultáneos (evento `online`, botón, mensaje del service worker) no
   lancen dos vaciados a la vez. */
let procesandoCola = false;

/** Envía las capturas pendientes, de una en una; se detiene si vuelve a faltar la red. */
async function procesarCola() {
  if (procesandoCola || ocupado) return;
  procesandoCola = true;
  try {
    await vaciarPendientes();
  } finally {
    procesandoCola = false;
  }
}

async function vaciarPendientes() {
  if (!navigator.onLine) {
    mostrarEstado(estado, MENSAJE_SIN_RED_COLA);
    return;
  }
  const pendientes = await listarCola();
  if (pendientes.length === 0) return;
  bloquear(true);
  try {
    for (const [posicion, pendiente] of pendientes.entries()) {
      /* La reserva es atómica en IndexedDB: si otra pestaña o llamada ya tiene
         esta captura, se omite y no se envía dos veces. */
      const captura = await reclamarCaptura(pendiente.id);
      if (!captura) continue;
      mostrarEstado(estado, `Diagnosticando la cola local (${posicion + 1} de ${pendientes.length})…`);
      try {
        const { datos, idaVueltaMs } = await diagnosticar(captura.blob, casillaXai.checked);
        resultadosCola.unshift({ captura, datos, idaVueltaMs, error: null });
      } catch (error) {
        const reintentable =
          error instanceof ErrorApi &&
          (error.estado === ESTADO_SIN_RED || error.estado >= ESTADO_ERROR_SERVIDOR_MINIMO);
        if (reintentable) {
          await liberarCaptura(captura.id);
          mostrarEstado(estado, `${error.message} Las capturas restantes siguen en la cola local.`, "error");
          break;
        }
        resultadosCola.unshift({ captura, datos: null, idaVueltaMs: 0, error: error.message });
      }
      await eliminarDeCola(captura.id);
    }
    if (!estado.dataset.tipo || estado.dataset.tipo !== "error") mostrarEstado(estado, "");
  } finally {
    bloquear(false);
    await refrescarCola();
    pintarResultadosCola(resultadosCola, mostrarResultado);
  }
}

async function vaciar() {
  if (ocupado || procesandoCola) return;
  await vaciarCola();
  mostrarEstado(estado, MENSAJE_COLA_VACIADA);
  await refrescarCola();
}

for (const entrada of entradas) {
  entrada.addEventListener("change", () => {
    const [fichero] = entrada.files;
    entrada.value = "";
    procesar(fichero);
  });
}

for (const boton of document.querySelectorAll(".modo")) {
  boton.addEventListener("click", () => establecerModo(boton.dataset.modo));
}

botonProcesarCola.addEventListener("click", procesarCola);
botonVaciarCola.addEventListener("click", vaciar);
window.addEventListener("online", () => {
  refrescarCola();
  procesarCola();
});
window.addEventListener("offline", refrescarCola);

const control = document.getElementById("opacidad");
control.addEventListener("input", () => establecerOpacidad(Number(control.value)));
establecerOpacidad(Number(control.value));

obtenerModelo().then(pintarFicha).catch(() => marcarFichaNoDisponible(MENSAJE_FICHA_ERROR));

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register(RUTA_SERVICE_WORKER).catch(() => {
    /* Sin contexto seguro (HTTP en red local) la aplicación funciona igual, sin modo sin conexión. */
  });
  navigator.serviceWorker.addEventListener("message", (evento) => {
    if (evento.data?.tipo === ETIQUETA_SINCRONIZACION) procesarCola();
  });
}

contarCola()
  .then((total) => {
    refrescarCola();
    if (total > 0 && navigator.onLine) procesarCola();
  })
  .catch(() => {
    /* Sin IndexedDB (modo privado restrictivo) la captura sin conexión no está disponible. */
  });
