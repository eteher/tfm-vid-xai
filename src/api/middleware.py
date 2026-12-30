"""Middleware ASGI: límite del cuerpo, límite de tasa por IP y cabeceras de seguridad."""

from __future__ import annotations

import json
import logging
import math
import time
from collections import OrderedDict, deque
from collections.abc import Callable

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

# Rutas de la documentación interactiva, que carga recursos de un CDN y no
# admite la política de contenido estricta de la aplicación.
DOCS_PREFIXES: tuple[str, ...] = ("/docs", "/redoc")
API_PREFIX: str = "/api"
REVALIDATED_PATHS: frozenset[str] = frozenset(
    {"/", "/index.html", "/sw.js", "/manifest.webmanifest"}
)
CACHE_API: str = "no-store"
CACHE_REVALIDATE: str = "no-cache"
CACHE_STATIC: str = "public, max-age=3600"
CONTENT_SECURITY_POLICY: str = (
    "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; "
    "script-src 'self'; connect-src 'self'; manifest-src 'self'; "
    "worker-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
)
EXTRA_SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "geolocation=(), microphone=(), payment=()",
}
PAYLOAD_TOO_LARGE_DETAIL: str = "El tamaño de la petición supera el máximo permitido."
RATE_LIMITED_PATH: str = "/api/diagnosticar"
RATE_LIMITED_METHOD: str = "POST"
RATE_LIMIT_DETAIL: str = (
    "Ha superado el número de diagnósticos permitidos por minuto; "
    "inténtelo de nuevo en unos segundos."
)
UNKNOWN_CLIENT: str = "desconocido"
FORWARDED_FOR_HEADER: bytes = b"x-forwarded-for"


class BodyTooLargeError(Exception):
    """El cuerpo recibido supera el límite configurado."""


class BodyLimitMiddleware:
    """Rechaza con 413 los cuerpos que superan un tamaño máximo.

    Starlette vuelca a un fichero temporal los ficheros subidos que superan 1 MB.
    Limitar el cuerpo aquí, antes de analizar el formulario, acota la memoria
    usada por una petición hostil sin esperar a leerla entera.
    """

    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self._app = app
        self._max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        declared = Headers(scope=scope).get("content-length")
        if (
            declared is not None
            and declared.isdigit()
            and int(declared) > self._max_body_bytes
        ):
            await self._reject(send)
            return
        received = 0
        started = False

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self._max_body_bytes:
                    raise BodyTooLargeError
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self._app(scope, limited_receive, tracking_send)
        except BodyTooLargeError:
            if started:
                raise
            await self._reject(send)

    @staticmethod
    async def _reject(send: Send) -> None:
        body = json.dumps({"detalle": PAYLOAD_TOO_LARGE_DETAIL}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"connection", b"close"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


class SecurityHeadersMiddleware:
    """Añade cabeceras de seguridad y la política de caché según el tipo de ruta."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        path: str = scope["path"]

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in EXTRA_SECURITY_HEADERS.items():
                    headers[name] = value
                if not path.startswith(DOCS_PREFIXES):
                    headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
                if "cache-control" not in headers:
                    headers["Cache-Control"] = self._cache_policy(path)
            await send(message)

        await self._app(scope, receive, send_with_headers)

    @staticmethod
    def _cache_policy(path: str) -> str:
        """Política de caché: sin almacenar la API; revalidar el cascarón de la PWA."""
        if path.startswith(API_PREFIX):
            return CACHE_API
        if path in REVALIDATED_PATHS:
            return CACHE_REVALIDATE
        return CACHE_STATIC


class SlidingWindowRateLimiter:
    """Contador de ventana deslizante por clave, solo en memoria.

    Guarda únicamente marcas de tiempo monótonas asociadas a la dirección IP
    mientras dura la ventana; no se persiste ni se registra ningún dato. El
    número de claves recordadas está acotado y se descartan las menos recientes.

    Args:
        max_requests: Peticiones admitidas por ventana y clave.
        window_s: Duración de la ventana (s).
        max_tracked: Claves recordadas a la vez.
        clock: Reloj monótono (inyectable en las pruebas).
    """

    def __init__(
        self,
        max_requests: int,
        window_s: float,
        max_tracked: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_requests = max_requests
        self._window_s = window_s
        self._max_tracked = max_tracked
        self._clock = clock
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()

    def check(self, key: str) -> int | None:
        """Registra una petición y devuelve los segundos de espera si se supera el límite.

        Args:
            key: Identificador del cliente (dirección IP).

        Returns:
            ``None`` si la petición se admite; en otro caso, segundos (enteros,
            al menos 1) hasta que la ventana vuelva a admitir peticiones.
        """
        now = self._clock()
        hits = self._hits.pop(key, None) or deque()
        while hits and now - hits[0] >= self._window_s:
            hits.popleft()
        retry_after: int | None = None
        if len(hits) >= self._max_requests:
            retry_after = max(1, math.ceil(hits[0] + self._window_s - now))
        else:
            hits.append(now)
        self._hits[key] = hits
        while len(self._hits) > self._max_tracked:
            self._hits.popitem(last=False)
        return retry_after


class RateLimitMiddleware:
    """Limita con 429 los diagnósticos por dirección IP en una ventana deslizante.

    Solo se limita ``POST /api/diagnosticar``: es la única ruta costosa. Detrás
    de un proxy inverso de confianza, ``trust_proxy_headers`` identifica al
    cliente por el último valor de ``X-Forwarded-For`` (el añadido por ese proxy;
    los anteriores los puede inventar el cliente). Desactivado, la cabecera se
    ignora y se usa la dirección del socket.

    Args:
        app: Aplicación ASGI envuelta.
        max_requests: Peticiones por ventana y cliente; ``0`` desactiva el límite.
        window_s: Duración de la ventana (s).
        max_tracked: Clientes recordados a la vez.
        trust_proxy_headers: Usar ``X-Forwarded-For`` para identificar al cliente.
    """

    def __init__(
        self,
        app: ASGIApp,
        max_requests: int,
        window_s: float,
        max_tracked: int,
        trust_proxy_headers: bool = False,
    ) -> None:
        self._app = app
        self._trust_proxy_headers = trust_proxy_headers
        self._limiter = (
            SlidingWindowRateLimiter(max_requests, window_s, max_tracked)
            if max_requests > 0
            else None
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        limited = (
            self._limiter is not None
            and scope["type"] == "http"
            and scope["method"] == RATE_LIMITED_METHOD
            and scope["path"] == RATE_LIMITED_PATH
        )
        if limited and self._limiter is not None:
            retry_after = self._limiter.check(self._client_key(scope))
            if retry_after is not None:
                logger.warning("Petición rechazada por exceso de tasa (reintento en %d s)", retry_after)
                await self._reject(send, retry_after)
                return
        await self._app(scope, receive, send)

    def _client_key(self, scope: Scope) -> str:
        """Identificador del cliente: socket o, si se confía en el proxy, ``X-Forwarded-For``."""
        if self._trust_proxy_headers:
            for name, value in scope.get("headers", []):
                if name == FORWARDED_FOR_HEADER:
                    forwarded = value.decode("latin-1").split(",")[-1].strip()
                    if forwarded:
                        return forwarded
        client = scope.get("client")
        return client[0] if client else UNKNOWN_CLIENT

    @staticmethod
    async def _reject(send: Send, retry_after: int) -> None:
        body = json.dumps({"detalle": RATE_LIMIT_DETAIL}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 429,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"retry-after", str(retry_after).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
