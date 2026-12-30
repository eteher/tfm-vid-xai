"""Textos agronómicos y de uso que acompañan a cada diagnóstico (es-ES)."""

from __future__ import annotations

from src.calibration.safety_gate import (
    REASON_LATENT_SHIFT,
    REASON_LOW_CONFIDENCE,
    REASON_LOW_FOLIAGE,
)

GENERAL_NOTICE: str = (
    "Resultado orientativo de apoyo a la inspección visual; no sustituye "
    "el criterio de un técnico o asesor de campo."
)

XAI_NOTICE: str = (
    "El mapa de activación corresponde a la clase candidata y muestra en tonos "
    "cálidos las zonas que más han influido en ella; no prueba por sí solo que "
    "el diagnóstico sea correcto."
)


def format_percent(value: float) -> str:
    """Formatea una proporción como porcentaje con coma decimal (``98,5 %``).

    Args:
        value: Proporción en ``[0, 1]``.

    Returns:
        Texto con un decimal y coma decimal, según la ortotipografía española.
    """
    return f"{value * 100:.1f}".replace(".", ",") + " %"


def inconclusive_note(confidence: float, tau: float) -> str:
    """Explica por qué el resultado queda como «No concluyente».

    Args:
        confidence: Confianza máxima calibrada de la imagen.
        tau: Umbral de rechazo.

    Returns:
        Mensaje con las causas posibles y la recomendación de captura.
    """
    return (
        f"La confianza máxima calibrada ({format_percent(confidence)}) queda por "
        f"debajo del umbral de rechazo τ ({format_percent(tau)}), por lo que el "
        "sistema no emite diagnóstico. Causas posibles: un órgano no foliar, una "
        "alteración no incluida entre las clases (por ejemplo, erinosis, granizo "
        "o clorosis), un síntoma incipiente o ambiguo, o un cambio de encuadre o "
        "de iluminación. Se recomienda inspeccionar y fotografiar en campo una "
        "única lámina foliar, plana y bien iluminada."
    )


LATENT_SHIFT_NOTE: str = (
    "La imagen resulta atípica respecto a las hojas con las que se entrenó el "
    "modelo (iluminación, fondo, órgano fotografiado o síntoma no contemplado), "
    "por lo que, aunque la confianza sea alta, el sistema no emite diagnóstico."
)

NEAR_ZERO_FOLIAGE_FRACTION: float = 0.01

LOW_FOLIAGE_NOTE: str = (
    "Apenas se distingue lámina foliar en el encuadre. Acerque la cámara a una "
    "única hoja, plana y bien iluminada, de modo que ocupe la mayor parte de la "
    "imagen."
)


ADAXIAL_ABAXIAL_NOTE: str = (
    "El modelo solo inspecciona el haz (cara superior) de la hoja. Ante una "
    "sospecha de mildiu (Plasmopara viticola), las manchas de aceite del haz se "
    "confirman en campo girando la hoja: debe verse en el envés la esporulación "
    "blanquecina de los esporangióforos. La erinosis (Colomerus vitis) tampoco "
    "se descarta con el haz: se confirma por las erineas (fieltro blanquecino o pardo) "
    "que aparecen en las concavidades del envés."
)

YESCA_DIFFERENTIAL_NOTE: str = (
    "Diagnóstico diferencial: la clorosis internerval en cuña con enrojecimiento "
    "puede deberse también a una carencia de magnesio, y el enrojecimiento "
    "foliar con nervios verdes a una infección por el virus del enrollado de la "
    "vid (GLRaV), además de a la latencia vascular de la madera propia de la "
    "yesca. Conviene confirmarlo con la inspección del tronco y, si procede, "
    "con un análisis de laboratorio."
)


def abstention_notes(
    reasons: tuple[str, ...], confidence: float, tau: float
) -> tuple[str, ...]:
    """Explica cada motivo por el que el resultado queda como «No concluyente».

    Args:
        reasons: Motivos de abstención de la puerta dual, en orden canónico.
        confidence: Confianza máxima calibrada de la imagen.
        tau: Umbral de rechazo.

    Returns:
        Un aviso por motivo, para mostrarlos de forma transparente.
    """
    notes: list[str] = []
    for reason in reasons:
        if reason == REASON_LOW_CONFIDENCE:
            notes.append(inconclusive_note(confidence, tau))
        elif reason == REASON_LATENT_SHIFT:
            notes.append(LATENT_SHIFT_NOTE)
        elif reason == REASON_LOW_FOLIAGE:
            notes.append(LOW_FOLIAGE_NOTE)
    return tuple(notes)
