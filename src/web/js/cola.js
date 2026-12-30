/* Cola de captura sin conexión («cola_campo») en IndexedDB.
   Solo se guardan JPEG ya saneados en el dispositivo (sin EXIF ni GPS), con su
   marca de tiempo y una nota breve opcional que nunca se envía al servidor. */

const NOMBRE_BD = "vid-foliar";
const VERSION_BD = 1;
export const ALMACEN_COLA = "cola_campo";
export const LARGO_MAXIMO_NOTA = 140;
const MENSAJE_BD = "No se pudo acceder al almacenamiento local del navegador.";

function abrir() {
  return new Promise((resolver, rechazar) => {
    if (!("indexedDB" in globalThis)) {
      rechazar(new Error(MENSAJE_BD));
      return;
    }
    const peticion = indexedDB.open(NOMBRE_BD, VERSION_BD);
    peticion.onupgradeneeded = () => {
      peticion.result.createObjectStore(ALMACEN_COLA, { keyPath: "id", autoIncrement: true });
    };
    peticion.onsuccess = () => resolver(peticion.result);
    peticion.onerror = () => rechazar(new Error(MENSAJE_BD));
  });
}

/** Ejecuta una operación sobre el almacén y espera a que la transacción termine. */
async function transaccion(modo, operacion) {
  const bd = await abrir();
  return new Promise((resolver, rechazar) => {
    const tx = bd.transaction(ALMACEN_COLA, modo);
    const resultado = operacion(tx.objectStore(ALMACEN_COLA));
    tx.oncomplete = () => {
      bd.close();
      resolver(resultado.result);
    };
    tx.onerror = () => {
      bd.close();
      rechazar(new Error(MENSAJE_BD));
    };
    tx.onabort = tx.onerror;
  });
}

/** Guarda una captura saneada y devuelve su identificador. */
export function encolar(blob, nota) {
  const registro = {
    blob,
    creada: new Date().toISOString(),
    nota: (nota ?? "").trim().slice(0, LARGO_MAXIMO_NOTA),
  };
  return transaccion("readwrite", (almacen) => almacen.add(registro));
}

/** Capturas pendientes, de la más antigua a la más reciente. */
export function listarCola() {
  return transaccion("readonly", (almacen) => almacen.getAll());
}

/** Tiempo tras el cual una reclamación abandonada (pestaña cerrada) vuelve a ser elegible. */
export const CADUCIDAD_RECLAMACION_MS = 120000;

/**
 * Reserva una captura para enviarla, de forma atómica en una única transacción.
 * Devuelve el registro, o `null` si ya no existe o otro procesamiento (otra
 * llamada o pestaña) la tiene reservada: así cada captura se envía una sola vez.
 */
export async function reclamarCaptura(id) {
  const bd = await abrir();
  return new Promise((resolver, rechazar) => {
    const tx = bd.transaction(ALMACEN_COLA, "readwrite");
    const almacen = tx.objectStore(ALMACEN_COLA);
    let reclamada = null;
    almacen.get(id).onsuccess = (evento) => {
      const registro = evento.target.result;
      const ahora = Date.now();
      const vigente = registro?.reclamadaEn && ahora - registro.reclamadaEn < CADUCIDAD_RECLAMACION_MS;
      if (!registro || vigente) return;
      reclamada = { ...registro, reclamadaEn: ahora };
      almacen.put(reclamada);
    };
    tx.oncomplete = () => {
      bd.close();
      resolver(reclamada);
    };
    tx.onerror = () => {
      bd.close();
      rechazar(new Error(MENSAJE_BD));
    };
    tx.onabort = tx.onerror;
  });
}

/** Devuelve a la cola una captura reservada cuyo envío debe reintentarse. */
export async function liberarCaptura(id) {
  const bd = await abrir();
  return new Promise((resolver, rechazar) => {
    const tx = bd.transaction(ALMACEN_COLA, "readwrite");
    const almacen = tx.objectStore(ALMACEN_COLA);
    almacen.get(id).onsuccess = (evento) => {
      const registro = evento.target.result;
      if (!registro) return;
      const { reclamadaEn: _descartada, ...libre } = registro;
      almacen.put(libre);
    };
    tx.oncomplete = () => {
      bd.close();
      resolver();
    };
    tx.onerror = () => {
      bd.close();
      rechazar(new Error(MENSAJE_BD));
    };
    tx.onabort = tx.onerror;
  });
}

export function eliminarDeCola(id) {
  return transaccion("readwrite", (almacen) => almacen.delete(id));
}

export function vaciarCola() {
  return transaccion("readwrite", (almacen) => almacen.clear());
}

export function contarCola() {
  return transaccion("readonly", (almacen) => almacen.count());
}
