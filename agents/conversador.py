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

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L27   class Conversador()  — Interfaz multi-turno para el asistente virtual.
#     L34   def   __init__()
#     L47   def   chat()  — Recibe un mensaje del usuario y devuelve la respuesta del asis
#     L81   def   reset()  — Reinicia la conversación (nueva sesión).
#     L89   def   historial()
#   L95   def   main()
# ╚═══ fin del índice ═══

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
        self._ya_preguntados:   set[str]    = set()   # slots de perfilado ya preguntados
        self._referencia_previa: dict | None = None   # agregados de los candidatos del turno anterior

    # ── Interfaz pública ──────────────────────────────────────────────────

    def chat(self, mensaje: str) -> str:
        """Recibe un mensaje del usuario y devuelve la respuesta del asistente."""
        respuesta, avisos, filtros, _candidatos, es_pregunta = self._grafo.ejecutar_turno(
            consulta=mensaje,
            historial=self._historial,      # historial ANTES del mensaje actual
            filtros_previos=self._filtros_previos,
            ya_preguntados=self._ya_preguntados,
            referencia_previa=self._referencia_previa,
        )

        # Actualizar estado multi-turno
        self._historial.append({"role": "user",      "content": mensaje})
        self._historial.append({"role": "assistant", "content": respuesta})

        # El perfil (filtros acumulados) se conserva también cuando el turno fue una pregunta.
        if filtros is not None and filtros.tiene_filtros():
            self._filtros_previos = filtros

        # El grafo devuelve el conjunto de slots ya tratados (preguntados, cambiados
        # o eliminados): así no se vuelve a preguntar un slot que el usuario ya tocó.
        self._ya_preguntados = set(getattr(self._grafo, "last_ya_preguntados", self._ya_preguntados))

        # Referencia de los candidatos mostrados (para anclar refinamientos relativos
        # del próximo turno). Solo se actualiza si hubo búsqueda → se conserva si el
        # turno fue una pregunta o respuesta general.
        ref = getattr(self._grafo, "last_referencia", None)
        if ref is not None:
            self._referencia_previa = ref

        if avisos:
            print(f"[Validador] {len(avisos)} aviso(s): {avisos}")

        return respuesta

    def reset(self) -> None:
        """Reinicia la conversación (nueva sesión)."""
        self._historial.clear()
        self._filtros_previos = None
        self._ya_preguntados.clear()
        self._referencia_previa = None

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
