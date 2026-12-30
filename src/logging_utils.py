"""Configuración centralizada del registro de eventos (*logging*) del proyecto."""

from __future__ import annotations

import logging

LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: int = logging.INFO) -> None:
    """Configura el registro de eventos con un formato estructurado único.

    Se centraliza aquí para que todos los módulos de ``src/`` emitan mensajes
    con el mismo formato y para que las llamadas repetidas (por ejemplo, desde
    pruebas o cuadernos) no dupliquen manejadores.

    Args:
        level: Nivel mínimo de severidad que se registrará.
    """
    logging.basicConfig(
        level=level,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
        force=True,
    )
