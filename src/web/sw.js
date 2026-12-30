/* Service worker: guarda el cascarón de la aplicación para abrirla sin red y avisa a la
   página cuando el sistema recupera la conectividad para vaciar la cola de campo.
   Las llamadas a la API nunca se almacenan: los diagnósticos requieren el servidor. */
const CACHE = "vid-foliar-v2";
const ETIQUETA_SINCRONIZACION = "procesar-cola-campo";
const MENSAJE_PROCESAR_COLA = "procesar-cola-campo";
const CASCARON = [
  "./",
  "index.html",
  "estilos.css",
  "app.js",
  "js/api.js",
  "js/imagen.js",
  "js/vista.js",
  "js/cola.js",
  "manifest.webmanifest",
  "icono-192.svg",
  "icono-512.svg",
];

self.addEventListener("install", (evento) => {
  evento.waitUntil(caches.open(CACHE).then((cache) => cache.addAll(CASCARON)));
  self.skipWaiting();
});

self.addEventListener("activate", (evento) => {
  evento.waitUntil(
    caches
      .keys()
      .then((claves) => Promise.all(claves.filter((c) => c !== CACHE).map((c) => caches.delete(c))))
      .then(() => self.clients.claim()),
  );
});

/* La sincronización en segundo plano solo avisa a las pestañas abiertas: son ellas las que
   leen la cola y envían las imágenes, porque necesitan mostrar el resultado al usuario. */
self.addEventListener("sync", (evento) => {
  if (evento.tag !== ETIQUETA_SINCRONIZACION) return;
  evento.waitUntil(
    self.clients
      .matchAll({ type: "window", includeUncontrolled: true })
      .then((clientes) => clientes.forEach((cliente) => cliente.postMessage({ tipo: MENSAJE_PROCESAR_COLA }))),
  );
});

self.addEventListener("fetch", (evento) => {
  const { request } = evento;
  const url = new URL(request.url);
  if (request.method !== "GET" || url.origin !== self.location.origin || url.pathname.startsWith("/api/")) {
    return;
  }
  evento.respondWith(
    fetch(request)
      .then((respuesta) => {
        const copia = respuesta.clone();
        if (respuesta.ok) {
          caches.open(CACHE).then((cache) => cache.put(request, copia));
        }
        return respuesta;
      })
      .catch(() => caches.match(request, { ignoreSearch: true })),
  );
});
