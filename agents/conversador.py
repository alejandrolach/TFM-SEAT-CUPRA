"""
conversador.py — Agente Conversador.

Wrapper multi-turno sobre el GrafoConversacion. Gestiona el historial de
conversación y los filtros previos (para refinamientos automáticos),
delegando toda la lógica del pipeline al grafo LangGraph.

Uso:
    from agents.conversador import Conversador

    conv = Conversador()
    print(conv.chat("Hola, busco un SUV eléctrico"))
    print(conv.chat("¿Hay algo en Barcelona?"))   # refinamiento automático
    print(conv.chat("¿Cuántos coches tenéis?"))   # pregunta general
    conv.reset()                                   # nueva conversación

Uso directo (test interactivo):
    python -m agents.conversador
"""
from __future__ import annotations

import sys

from agents.grafo import DEFAULT_GOLD_DIR, DEFAULT_INDEX_DIR, GrafoConversacion


class Conversador:
    """
    Interfaz multi-turno para el asistente virtual.
    Mantiene el historial y los filtros previos entre turnos;
    delega el pipeline de cada turno al GrafoConversacion.
    """

    def __init__(
        self,
        gold_dir:  str = DEFAULT_GOLD_DIR,
        index_dir: str = DEFAULT_INDEX_DIR,
    ):
        self._grafo             = GrafoConversacion(gold_dir=gold_dir, index_dir=index_dir)
        self._historial:        list[dict] = []
        self._filtros_previos               = None

    # ── Interfaz pública ──────────────────────────────────────────────────

    def chat(self, mensaje: str) -> str:
        """Recibe un mensaje del usuario y devuelve la respuesta del asistente."""
        respuesta, avisos, filtros, _candidatos = self._grafo.ejecutar_turno(
            consulta=mensaje,
            historial=self._historial,      # historial ANTES del mensaje actual
            filtros_previos=self._filtros_previos,
        )

        # Actualizar estado multi-turno
        self._historial.append({"role": "user",      "content": mensaje})
        self._historial.append({"role": "assistant", "content": respuesta})

        if filtros is not None and filtros.tiene_filtros():
            self._filtros_previos = filtros

        if avisos:
            print(f"[Validador] {len(avisos)} aviso(s): {avisos}")

        return respuesta

    def reset(self) -> None:
        """Reinicia la conversación (nueva sesión)."""
        self._historial.clear()
        self._filtros_previos = None

    @property
    def historial(self) -> list[dict]:
        return list(self._historial)


# ─── Main (test interactivo) ──────────────────────────────────────────────────

def main() -> int:
    from agents.grafo import LLM_MODEL
    print(f"\n=== Agente Conversador ({LLM_MODEL}) ===")
    print("Escribe tu consulta ('salir' o vacío para terminar).\n")

    conv = Conversador()

    while True:
        try:
            msg = input("Tú: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not msg or msg.lower() in ("salir", "exit", "quit"):
            break
        respuesta = conv.chat(msg)
        print(f"\nAsistente: {respuesta}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
