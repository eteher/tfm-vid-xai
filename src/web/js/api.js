/* Cliente de la API: peticiones al servidor y traducción de errores. */

const RUTA_DIAGNOSTICO = "/api/diagnosticar";
const RUTA_MODELO = "/api/modelo";
const MENSAJE_RED = "No se pudo contactar con el servidor. Compruebe la conexión e inténtelo de nuevo.";
const MENSAJE_GENERICO = "El servidor no pudo completar la solicitud.";

export class ErrorApi extends Error {
  constructor(mensaje, estado) {
    super(mensaje);
    this.name = "ErrorApi";
    this.estado = estado;
  }
}

async function leerJson(respuesta) {
  try {
    return await respuesta.json();
  } catch {
    return null;
  }
}

async function solicitar(ruta, opciones) {
  let respuesta;
  try {
    respuesta = await fetch(ruta, opciones);
  } catch {
    throw new ErrorApi(MENSAJE_RED, 0);
  }
  const cuerpo = await leerJson(respuesta);
  if (!respuesta.ok) {
    throw new ErrorApi(cuerpo?.detalle ?? MENSAJE_GENERICO, respuesta.status);
  }
  return cuerpo;
}

/** Envía la imagen ya saneada y devuelve el diagnóstico y el tiempo total de ida y vuelta (ms). */
export async function diagnosticar(blob, incluirXai) {
  const formulario = new FormData();
  formulario.append("archivo", blob, "hoja.jpg");
  formulario.append("incluir_xai", incluirXai ? "true" : "false");
  const inicio = performance.now();
  const datos = await solicitar(RUTA_DIAGNOSTICO, { method: "POST", body: formulario });
  return { datos, idaVueltaMs: performance.now() - inicio };
}

export function obtenerModelo() {
  return solicitar(RUTA_MODELO, { method: "GET" });
}
