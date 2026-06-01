"""
grafo.py — Grafo LangGraph que orquesta los agentes por turno.

Implementa el pipeline de un turno de conversación como un StateGraph explícito.
La lógica de estado multi-turno (historial, filtros previos) la gestiona el Conversador.

Flujo:
    START
      │
      ▼
    [interpretar]  ← Interpretador: extrae filtros estructurados
      │
      ├─ tiene_filtros ──► [buscar] ──► [recomendar] ──► [validar] ──► END
      │                    Buscador     Recomendador     Validador
      │
      └─ sin filtros  ──► [responder_general] ──► END
                           LLM + gold_metricas_mercado

Estado por turno (EstadoTurno):
    consulta         str         Mensaje actual del usuario
    historial        list[dict]  Historial de la conversación (context para el LLM)
    filtros_previos  Filtros|None  Filtros del turno anterior (para refinamientos)
    filtros          Filtros|None  Filtros extraídos en este turno (tras merge)
    resultado        ResultadoBusqueda|None
    respuesta_cruda  str         Respuesta antes de pasar por el Validador
    avisos           list[str]   Advertencias del Validador (vacío si OK)
    respuesta        str         Respuesta final para el usuario

Uso:
    from agents.grafo import GrafoConversacion

    grafo = GrafoConversacion()
    respuesta, avisos, filtros = grafo.ejecutar_turno(
        consulta="busco un SUV híbrido por menos de 28000 euros",
        historial=[],
        filtros_previos=None,
    )
    print(respuesta)
    if avisos:
        print("Avisos:", avisos)
"""
from __future__ import annotations

import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import ollama
import pandas as pd
from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

load_dotenv()

_HERE = Path(__file__).resolve().parent
ROOT  = _HERE.parent

DEFAULT_GOLD_DIR  = str(ROOT / "data" / "gold")
DEFAULT_INDEX_DIR = str(ROOT / "data" / "faiss_index")

# Cliente LLM y modelo según LLM_PROVIDER (ollama|gemini). Ver agents/llm.py.
from agents.llm import get_llm_client, llm_model
LLM_MODEL = llm_model()

MAX_HISTORY = 10   # mensajes del historial que se pasan al LLM en responder_general


# ─── Estado del grafo ─────────────────────────────────────────────────────────

class EstadoTurno(TypedDict):
    consulta:          str
    historial:         list[dict]
    filtros_previos:   Any          # Filtros | None
    filtros:           Any          # Filtros | None  (resultado del nodo interpretar)
    resultado:         Any          # ResultadoBusqueda | None
    candidatos_usados: Any          # pd.DataFrame — vehículos pasados al LLM
    respuesta_cruda:   str
    avisos:            list[str]
    respuesta:         str


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _load_metricas(gold_dir: str) -> dict[str, Any]:
    path = Path(gold_dir) / "gold_metricas_mercado.parquet"
    return pd.read_parquet(path).iloc[0].to_dict()


def _merge_filtros(base, nuevo):
    """Fusiona filtros previos con los nuevos (el nuevo sobreescribe en caso de conflicto)."""
    from agents.interpretador import Filtros
    base_dict  = asdict(base)
    nuevo_dict = asdict(nuevo)
    merged: dict[str, Any] = {}
    for k in base_dict:
        if k in ("advertencias", "texto_libre"):
            continue
        nv = nuevo_dict.get(k)
        merged[k] = nv if nv is not None else base_dict[k]
    merged["texto_libre"] = nuevo_dict.get("texto_libre") or base_dict.get("texto_libre")
    merged["advertencias"] = (
        base_dict.get("advertencias", []) + nuevo_dict.get("advertencias", [])
    )
    return Filtros(**merged)


def _fmt(v: Any) -> str:
    try:
        return f"{int(v):,}".replace(",", ".")
    except Exception:
        return str(v)


# ─── Grafo ────────────────────────────────────────────────────────────────────

class GrafoConversacion:
    """
    Orquesta los 5 agentes para un único turno de conversación.
    Stateless: toda la memoria multi-turno la gestiona el Conversador.
    """

    def __init__(
        self,
        gold_dir:  str = DEFAULT_GOLD_DIR,
        index_dir: str = DEFAULT_INDEX_DIR,
    ):
        from agents.interpretador import Interpretador
        from agents.buscador import Buscador
        from agents.recomendador import Recomendador
        from agents.validador import Validador

        # El catálogo se carga UNA sola vez y se comparte entre Buscador y Validador.
        # El Recomendador recibe el Buscador para no duplicarlo si necesita fallback semántico.
        self._interp    = Interpretador(gold_dir=gold_dir)
        self._buscador  = Buscador(gold_dir=gold_dir)
        self._recom     = Recomendador(index_dir=index_dir, buscador=self._buscador)
        self._validador = Validador(catalogo=self._buscador.catalogo)
        self._metricas  = _load_metricas(gold_dir)
        self._llm       = get_llm_client()
        self._grafo = self._compilar()

    # ── Interfaz pública ──────────────────────────────────────────────────

    def ejecutar_turno(
        self,
        consulta: str,
        historial: list[dict],
        filtros_previos: Any = None,
    ) -> tuple[str, list[str], Any, pd.DataFrame]:
        """
        Ejecuta un turno completo del pipeline.

        Returns:
            (respuesta, avisos, filtros, candidatos)
            - respuesta:   texto para el usuario
            - avisos:      lista de advertencias del Validador (vacía si OK)
            - filtros:     Filtros usados en este turno (None si fue respuesta general)
            - candidatos:  DataFrame con los vehículos considerados (vacío si fue respuesta general)
        """
        estado_inicial: EstadoTurno = {
            "consulta":          consulta,
            "historial":         historial,
            "filtros_previos":   filtros_previos,
            "filtros":           None,
            "resultado":         None,
            "candidatos_usados": pd.DataFrame(),
            "respuesta_cruda":   "",
            "avisos":            [],
            "respuesta":         "",
        }
        estado_final = self._grafo.invoke(estado_inicial)
        return (
            estado_final["respuesta"],
            estado_final.get("avisos", []),
            estado_final.get("filtros"),
            estado_final.get("candidatos_usados", pd.DataFrame()),
        )

    # ── Interfaz pública: streaming ───────────────────────────────────────

    def ejecutar_turno_stream(
        self,
        consulta: str,
        historial: list[dict],
        filtros_previos: Any = None,
    ):
        """
        Versión streaming del pipeline. Yields tokens conforme los devuelve el LLM.

        Orquesta los agentes directamente (sin pasar por el StateGraph) para poder
        propagar el stream del Recomendador hasta el frontend.

        Tras consumir el generador, los siguientes atributos quedan rellenos:
          - self.last_filtros:    Filtros usados (o None si fue respuesta general)
          - self.last_candidatos: DataFrame con vehículos pasados al LLM
          - self.last_avisos:     advertencias del Validador
        """
        # Estado por turno (se persiste en self.last_*)
        self.last_filtros    = None
        self.last_candidatos = pd.DataFrame()
        self.last_avisos: list[str] = []

        # 1. Interpretar y fusionar con filtros previos
        filtros = self._interp.interpretar(consulta)
        if filtros_previos is not None and filtros.tiene_filtros():
            filtros = _merge_filtros(filtros_previos, filtros)
        self.last_filtros = filtros

        # 2. Routing: con filtros → búsqueda + recomendación; sin → general
        if not filtros.tiene_filtros():
            yield from self._stream_responder_general(consulta, historial)
            self.last_filtros = None  # respuesta general no consume filtros
            return

        # 3. Buscar
        resultado = self._buscador.buscar(filtros)

        # 4. Recomendar (stream de tokens)
        for token in self._recom.recomendar_stream(resultado, consulta):
            yield token

        # 5. Validar (sobre los candidatos que el Recomendador acabó usando)
        self.last_candidatos = self._recom.last_candidatos
        self.last_avisos     = self._validador.validar(self.last_candidatos)

    def _stream_responder_general(self, consulta: str, historial: list[dict]):
        """Versión streaming del nodo responder_general."""
        m = self._metricas
        system = (
            "Eres un asesor virtual de vehículos de ocasión SEAT y CUPRA. "
            "Responde siempre en español, de forma natural y cercana.\n\n"
            f"Catálogo actual:\n"
            f"- {_fmt(m['total_coches_activos'])} vehículos activos\n"
            f"- Precio: {_fmt(m['precio_min_eur'])} € – {_fmt(m['precio_max_eur'])} €"
            f" (mediana {_fmt(m['precio_mediana_eur'])} €)\n"
            f"- Kilómetros medianos: {_fmt(m['km_mediana'])} km\n"
            f"- Años: {m['anio_modelo_min']} – {m['anio_modelo_max']}\n"
            f"- {m['pct_con_financiacion']}% con financiación"
            f" ({m['pct_sin_entrada']}% sin entrada)\n"
            f"- Tiempo medio en venta: {_fmt(m['dias_en_venta_mediana'])} días\n\n"
            "Si el usuario quiere buscar un vehículo, anímale a describir sus "
            "preferencias (modelo, tipo, combustible, presupuesto, km, etc.). "
            "Responde de forma concisa (máx 80 palabras)."
        )
        messages = [{"role": "system", "content": system}]
        messages.extend(historial[-MAX_HISTORY:])
        messages.append({"role": "user", "content": consulta})

        for chunk in self._llm.chat(
            model=LLM_MODEL,
            messages=messages,
            options={"temperature": 0.5},
            stream=True,
        ):
            piece = getattr(chunk.message, "content", None)
            if piece:
                yield piece

    # ── Compilación del grafo ─────────────────────────────────────────────

    def _compilar(self):
        g = StateGraph(EstadoTurno)

        g.add_node("interpretar",       self._nodo_interpretar)
        g.add_node("buscar",            self._nodo_buscar)
        g.add_node("recomendar",        self._nodo_recomendar)
        g.add_node("validar",           self._nodo_validar)
        g.add_node("responder_general", self._nodo_responder_general)

        g.add_edge(START, "interpretar")
        g.add_conditional_edges("interpretar", self._router)
        g.add_edge("buscar",    "recomendar")
        g.add_edge("recomendar", "validar")
        g.add_edge("validar",           END)
        g.add_edge("responder_general", END)

        return g.compile()

    # ── Router ────────────────────────────────────────────────────────────

    def _router(self, estado: EstadoTurno) -> str:
        """Enruta hacia búsqueda o respuesta general según los filtros extraídos."""
        filtros = estado.get("filtros")
        if filtros and filtros.tiene_filtros():
            return "buscar"
        return "responder_general"

    # ── Nodos ─────────────────────────────────────────────────────────────

    def _nodo_interpretar(self, estado: EstadoTurno) -> dict:
        """Extrae filtros estructurados y los fusiona con los del turno anterior."""
        filtros = self._interp.interpretar(estado["consulta"])
        previos = estado.get("filtros_previos")
        if previos is not None and filtros.tiene_filtros():
            filtros = _merge_filtros(previos, filtros)
        return {"filtros": filtros}

    def _nodo_buscar(self, estado: EstadoTurno) -> dict:
        """Filtra el catálogo con los filtros estructurados."""
        resultado = self._buscador.buscar(estado["filtros"])
        return {"resultado": resultado}

    def _nodo_recomendar(self, estado: EstadoTurno) -> dict:
        """Genera la recomendación narrada (Recomendador + FAISS reranking)."""
        respuesta, candidatos_usados = self._recom.recomendar(
            estado["resultado"],
            estado["consulta"],
        )
        return {"respuesta_cruda": respuesta, "candidatos_usados": candidatos_usados}

    def _nodo_validar(self, estado: EstadoTurno) -> dict:
        """Verifica que los candidatos usados existen en el catálogo con datos correctos."""
        candidatos = estado.get("candidatos_usados", pd.DataFrame())
        avisos = self._validador.validar(candidatos)
        return {"respuesta": estado["respuesta_cruda"], "avisos": avisos}

    def _nodo_responder_general(self, estado: EstadoTurno) -> dict:
        """Responde preguntas generales usando contexto de mercado + historial."""
        m = self._metricas
        system = (
            "Eres un asesor virtual de vehículos de ocasión SEAT y CUPRA. "
            "Responde siempre en español, de forma natural y cercana.\n\n"
            f"Catálogo actual:\n"
            f"- {_fmt(m['total_coches_activos'])} vehículos activos\n"
            f"- Precio: {_fmt(m['precio_min_eur'])} € – {_fmt(m['precio_max_eur'])} €"
            f" (mediana {_fmt(m['precio_mediana_eur'])} €)\n"
            f"- Kilómetros medianos: {_fmt(m['km_mediana'])} km\n"
            f"- Años: {m['anio_modelo_min']} – {m['anio_modelo_max']}\n"
            f"- {m['pct_con_financiacion']}% con financiación"
            f" ({m['pct_sin_entrada']}% sin entrada)\n"
            f"- Tiempo medio en venta: {_fmt(m['dias_en_venta_mediana'])} días\n\n"
            "Si el usuario quiere buscar un vehículo, anímale a describir sus "
            "preferencias (modelo, tipo, combustible, presupuesto, km, etc.)."
        )
        messages = [{"role": "system", "content": system}]
        messages.extend(estado["historial"][-MAX_HISTORY:])
        messages.append({"role": "user", "content": estado["consulta"]})

        response = self._llm.chat(
            model=LLM_MODEL,
            messages=messages,
            options={"temperature": 0.5},
        )
        return {"respuesta": response.message.content, "avisos": []}


# ─── Main (test) ──────────────────────────────────────────────────────────────

def main() -> int:
    casos = [
        "busco un SUV híbrido automático por menos de 28000 euros",
        "¿cuántos coches tenéis en total?",
        "hola, ¿qué modelos CUPRA tenéis?",
    ]

    print(f"\n=== Grafo LangGraph ({LLM_MODEL}) ===\n")
    grafo = GrafoConversacion()

    for consulta in casos:
        print(f"Consulta: \"{consulta}\"")
        respuesta, avisos, filtros, candidatos = grafo.ejecutar_turno(
            consulta, historial=[]
        )
        print(f"Respuesta:\n{respuesta}")
        if avisos:
            print(f"Avisos validación: {avisos}")
        if filtros:
            print(f"Filtros usados: {filtros.como_dict()}")
        if not candidatos.empty:
            print(f"Candidatos: {len(candidatos)} vehículos")
        print("─" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
