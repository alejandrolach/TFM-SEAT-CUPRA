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

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L95   def   _es_pregunta_vehiculo()  — True si el mensaje parece una pregunta factual sobre el coche
#   L109  class EstadoTurno()
#   L128  def   _load_metricas()
#   L133  def   _merge_filtros()  — Fusiona filtros previos con los nuevos (el nuevo sobreescribe
#   L151  def   _fmt()
#   L158  def   _consulta_con_contexto()  — Combina las necesidades expresadas por el usuario a lo largo d
#   L171  def   _referencia_de_candidatos()  — Agregados de los vehículos REALMENTE mostrados en un turno, pa
#   L204  class GrafoConversacion()  — Orquesta los 5 agentes para un único turno de conversación.
#     L210  def   __init__()
#     L232  def   ejecutar_turno()  — Ejecuta un turno completo del pipeline.
#     L286  def   ejecutar_turno_stream()  — Versión streaming del pipeline. Yields tokens conforme los dev
#     L404  def   _stream_responder_general()  — Versión streaming del nodo responder_general.
#     L438  def   _stream_qa_vehiculo()  — Responde una pregunta factual sobre los coches YA mostrados, u
#     L473  def   _clasificar_refinamiento_llm()  — FALLBACK: si el regex no reconoció un ajuste relativo, el LLM
#     L506  def   _compilar()
#     L528  def   _router()  — Enruta hacia preguntar, buscar o responder_general según el pe
#     L540  def   _nodo_interpretar()  — Extrae filtros estructurados, traduce necesidades blandas y fu
#     L574  def   _nodo_preguntar()  — Genera la pregunta del siguiente slot de perfilado pendiente.
#     L591  def   _nodo_buscar()  — Filtra el catálogo con los filtros estructurados.
#     L596  def   _nodo_recomendar()  — Genera la recomendación narrada (Recomendador + FAISS rerankin
#     L605  def   _nodo_validar()  — Verifica que los candidatos usados existen en el catálogo con
#     L611  def   _nodo_responder_general()  — Responde preguntas generales usando contexto de mercado + hist
#   L643  def   main()
# ╚═══ fin del índice ═══

from __future__ import annotations

import os
import re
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
from agents.perfilado import (
    traducir_necesidades, enriquecer_filtros, siguiente_slot,
    aplicar_refinamiento_relativo, aplicar_cambio_plazas, aplicar_eliminaciones,
    es_reinicio, aplicar_exclusion_caracter, sanear_filtros,
    aplicar_cambio_combustible, aplicar_refinamiento_por_nombre,
    REFINAMIENTOS_POR_NOMBRE,
)
import json as _json
LLM_MODEL = llm_model()

MAX_HISTORY = 10   # mensajes del historial que se pasan al LLM en responder_general

# Marca de "ajuste relativo": si la frase trae un comparativo pero el regex de
# refinamientos no la reconoció, merece la pena el fallback por LLM. Sin marca comparativa
# NO se llama al LLM (la mayoría de turnos) → el clasificador no añade latencia normal.
_COMPARATIVO = re.compile(
    r"\bm[áa]s\b|\bmenos\b|\bmenor\b|\bmayor\b|tant[ao]s?|demasiad|\bmejor\b|\bpeor\b|"
    r"no tan\b|bastante|m[áa]s bien")

# Pregunta FACTUAL sobre el coche ya mostrado (no una nueva búsqueda ni un refinamiento):
# "¿se puede financiar?", "¿cuántas plazas?", "¿de qué color?", "¿qué consumo tiene?"…
_PREGUNTA_VEHICULO = re.compile(
    r"\?|¿|cu[áa]nt|cu[áa]l|qu[ée]\b|se puede|puedo\b|tiene[ns]?\b|lleva\b|incluye|"
    r"viene con|c[óo]mo\b|cu[áa]ndo|d[óo]nde|de qu[ée]|financ|cuota|entrada|garant|"
    r"consumo|autonom|\bcolor\b|plazas|puertas|maletero|a[ñn]o\b|matr[íi]cula|km\b|"
    r"kil[óo]metr|precio|cu[áa]nto cuesta|concesionario")


def _es_pregunta_vehiculo(texto: str) -> bool:
    """True si el mensaje parece una pregunta factual sobre el coche en foco."""
    return bool(texto and _PREGUNTA_VEHICULO.search(texto.lower()))

# Cuando el usuario CAMBIA o ELIMINA un criterio, qué slot de perfilado queda
# "tratado" (no se vuelve a preguntar aunque deje de estar cubierto).
_ELIM_A_SLOT = {
    "plazas": "ocupantes", "cambio": "transmision", "combustible": "combustible",
    "km": "km", "precio": "presupuesto", "potencia": "uso", "deportivo": "uso",
}


# ─── Estado del grafo ─────────────────────────────────────────────────────────

class EstadoTurno(TypedDict):
    consulta:          str
    historial:         list[dict]
    filtros_previos:   Any          # Filtros | None
    ya_preguntados:    Any          # set[str] — slots de perfilado ya preguntados
    referencia_previa: Any          # dict | None — agregados de los candidatos del turno anterior
    filtros:           Any          # Filtros | None  (resultado del nodo interpretar)
    resultado:         Any          # ResultadoBusqueda | None
    candidatos_usados: Any          # pd.DataFrame — vehículos pasados al LLM
    respuesta_cruda:   str
    avisos:            list[str]
    respuesta:         str
    es_pregunta:       bool         # True si el turno fue una pregunta de perfilado
    slot_preguntado:   str          # nombre del slot preguntado (si es_pregunta)
    opciones:          Any          # list[(label, texto)] de respuesta rápida (si es_pregunta)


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


def _consulta_con_contexto(consulta: str, historial: list[dict] | None,
                           max_chars: int = 600) -> str:
    """Combina las necesidades expresadas por el usuario a lo largo de la conversación
    (mensajes previos del usuario + el actual) para que el Recomendador y el reranking
    FAISS tengan el CONTEXTO COMPLETO (uso, tipo, carácter…) y no solo la última
    respuesta de perfilado (p.ej. 'cambio automático'). Sin esto, la recomendación
    perdía el motivo de la búsqueda ('para montaña', 'familiar', 'deportivo')."""
    partes = [m.get("content", "") for m in (historial or []) if m.get("role") == "user"]
    partes.append(consulta or "")
    texto = ". ".join(p.strip() for p in partes if p and p.strip())
    return texto[:max_chars] or (consulta or "")


def _referencia_de_candidatos(df: Any) -> dict | None:
    """Agregados de los vehículos REALMENTE mostrados en un turno, para anclar los
    refinamientos relativos del turno siguiente ('más potencia' = más que el más potente
    recomendado). None si no hubo candidatos. Defensivo ante columnas ausentes."""
    if df is None or len(df) == 0:
        return None
    ref: dict[str, int] = {}

    def _serie(col: str):
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            return s if len(s) else None
        return None

    pot = _serie("potencia_cv")
    if pot is not None:
        ref["potencia_max"] = int(pot.max())
        ref["potencia_min"] = int(pot.min())
    pre = _serie("precio_eur")
    if pre is not None:
        ref["precio_min"] = int(pre.min())
        ref["precio_max"] = int(pre.max())
    km = _serie("km")
    if km is not None:
        ref["km_min"] = int(km.min())
    anio = _serie("anio_modelo")
    if anio is not None:
        ref["anio_max"] = int(anio.max())
    return ref or None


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
        ya_preguntados: set[str] | None = None,
        referencia_previa: dict | None = None,
    ) -> tuple[str, list[str], Any, pd.DataFrame, bool]:
        """
        Ejecuta un turno completo del pipeline.

        Returns:
            (respuesta, avisos, filtros, candidatos, es_pregunta)
            - respuesta:   texto para el usuario
            - avisos:      lista de advertencias del Validador (vacía si OK)
            - filtros:     Filtros acumulados en este turno (None si fue respuesta general)
            - candidatos:  DataFrame con los vehículos considerados (vacío si no hubo búsqueda)
            - es_pregunta: True si el turno fue una pregunta de perfilado (no hubo búsqueda)

        Tras la llamada quedan disponibles self.last_slot (nombre del slot preguntado)
        y self.last_opciones (opciones de respuesta rápida), útiles para el frontend.
        """
        estado_inicial: EstadoTurno = {
            "consulta":          consulta,
            "historial":         historial,
            "filtros_previos":   filtros_previos,
            "ya_preguntados":    ya_preguntados or set(),
            "referencia_previa": referencia_previa,
            "filtros":           None,
            "resultado":         None,
            "candidatos_usados": pd.DataFrame(),
            "respuesta_cruda":   "",
            "avisos":            [],
            "respuesta":         "",
            "es_pregunta":       False,
            "slot_preguntado":   "",
            "opciones":          [],
        }
        estado_final = self._grafo.invoke(estado_inicial)
        self.last_slot     = estado_final.get("slot_preguntado", "")
        self.last_opciones = estado_final.get("opciones", [])
        self.last_ya_preguntados = estado_final.get("ya_preguntados", set(ya_preguntados or set()))
        candidatos = estado_final.get("candidatos_usados", pd.DataFrame())
        self.last_referencia = _referencia_de_candidatos(candidatos)
        return (
            estado_final["respuesta"],
            estado_final.get("avisos", []),
            estado_final.get("filtros"),
            candidatos,
            estado_final.get("es_pregunta", False),
        )

    # ── Interfaz pública: streaming ───────────────────────────────────────

    def ejecutar_turno_stream(
        self,
        consulta: str,
        historial: list[dict],
        filtros_previos: Any = None,
        ya_preguntados: set[str] | None = None,
        referencia_previa: dict | None = None,
        candidatos_previos: Any = None,
    ):
        """
        Versión streaming del pipeline. Yields tokens conforme los devuelve el LLM.

        Orquesta los agentes directamente (sin pasar por el StateGraph) para poder
        propagar el stream del Recomendador hasta el frontend.

        Tras consumir el generador, los siguientes atributos quedan rellenos:
          - self.last_filtros:    Filtros acumulados (o None si fue respuesta general)
          - self.last_candidatos: DataFrame con vehículos pasados al LLM
          - self.last_avisos:     advertencias del Validador
          - self.last_es_pregunta: True si fue una pregunta de perfilado
          - self.last_slot / self.last_opciones: slot preguntado y opciones rápidas
        """
        # Estado por turno (se persiste en self.last_*)
        self.last_filtros    = None
        self.last_candidatos = pd.DataFrame()
        self.last_referencia = None
        self.last_avisos: list[str] = []
        self.last_es_pregunta = False
        self.last_slot        = ""
        self.last_opciones    = []
        ya = set(ya_preguntados or set())
        self.last_ya_preguntados = ya

        # 1. Interpretar (filtros explícitos) + traducir necesidades blandas + fusionar
        filtros = self._interp.interpretar(consulta)
        derivados, _ = traducir_necesidades(consulta)
        filtros = enriquecer_filtros(filtros, derivados)
        # ¿Este mensaje aporta algún filtro CONCRETO (absoluto)? Si sí, NO es un comparativo
        # vago → no se debe invocar el fallback LLM (evita que "menos de 30000 km" se tome
        # como "menos_km" y se reduzca a la mitad — regresión 14/06).
        interp_aporta = filtros.tiene_filtros()
        es_reset = es_reinicio(consulta)
        if es_reset:                    # "olvida todo / empieza de nuevo" → estado limpio
            filtros_previos = None
            ya = set()
        if filtros_previos is not None:
            filtros = _merge_filtros(filtros_previos, filtros)
        # Fase de actualización de estado. Si el usuario CAMBIA o ELIMINA un criterio,
        # ese slot queda "tratado" (no se vuelve a preguntar aunque quede descubierto).
        _, hubo_cambio_plazas = aplicar_cambio_plazas(consulta, filtros)
        if hubo_cambio_plazas:
            ya.add("ocupantes")
        _, cambio_comb = aplicar_cambio_combustible(consulta, filtros)
        if cambio_comb:
            ya.add("combustible")
        cambios = interp_aporta or hubo_cambio_plazas or cambio_comb or es_reset
        if filtros_previos is not None:
            _, elim = aplicar_eliminaciones(consulta, filtros)
            ya |= {_ELIM_A_SLOT[e] for e in elim if e in _ELIM_A_SLOT}
            _, refinados = aplicar_refinamiento_relativo(consulta, filtros, referencia_previa)
            # Fallback LLM: frase con comparativo que el regex no supo mapear Y que NO es una
            # especificación absoluta ya entendida por el Interpretador ("menos de 30000 km").
            if not refinados and not interp_aporta and _COMPARATIVO.search(consulta.lower()):
                intent = self._clasificar_refinamiento_llm(consulta)
                if intent:
                    aplicar_refinamiento_por_nombre(intent, filtros, referencia_previa)
                    refinados = [intent]
            _, cambio_car = aplicar_exclusion_caracter(consulta, filtros)
            if cambio_car:
                ya.add("uso")
            cambios = cambios or bool(elim) or bool(refinados) or cambio_car
        sanear_filtros(filtros)
        self.last_filtros = filtros
        self.last_ya_preguntados = ya

        # 2a. Q&A sobre el coche en foco: si el usuario PREGUNTA por el coche mostrado y
        # NO cambió ningún criterio, respondemos con los datos de ese coche en vez de
        # relanzar la búsqueda (antes "¿se puede financiar?" re-recomendaba sin contestar).
        if (not cambios and _es_pregunta_vehiculo(consulta)
                and candidatos_previos is not None and len(candidatos_previos) > 0):
            self.last_candidatos = candidatos_previos          # mantener el foco y las tarjetas
            self.last_filtros = filtros_previos                # el perfil no cambia
            yield from self._stream_qa_vehiculo(consulta, candidatos_previos, historial)
            return

        # 2b. Routing: sin filtros → respuesta general
        if not filtros.tiene_filtros():
            yield from self._stream_responder_general(consulta, historial)
            self.last_filtros = None  # respuesta general no consume filtros
            return

        # 2b. Perfilado: si queda algún slot por preguntar (crítico o refinado), preguntamos
        slot = siguiente_slot(filtros, ya)
        if slot is not None:
            self.last_es_pregunta = True
            self.last_slot        = slot["nombre"]
            self.last_opciones    = slot["opciones"]
            ya.add(slot["nombre"])
            self.last_ya_preguntados = ya
            yield slot["pregunta"]
            return

        # 3. Buscar
        resultado = self._buscador.buscar(filtros)

        # 4. Recomendar (stream de tokens) — con el contexto completo de la conversación
        #    para que la respuesta refleje el motivo de la búsqueda (uso, tipo, carácter).
        consulta_ctx = _consulta_con_contexto(consulta, historial)
        for token in self._recom.recomendar_stream(resultado, consulta_ctx):
            yield token

        # 5. Validar (sobre los candidatos que el Recomendador acabó usando)
        self.last_candidatos = self._recom.last_candidatos
        self.last_avisos     = self._validador.validar(self.last_candidatos, filtros)
        # Referencia para anclar los refinamientos relativos del próximo turno
        # ("más potencia" = más que el más potente recomendado AHORA).
        self.last_referencia = _referencia_de_candidatos(self.last_candidatos)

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

    # ── Q&A sobre el vehículo en foco (no relanza la búsqueda) ────────────
    def _stream_qa_vehiculo(self, consulta: str, candidatos: Any, historial: list[dict]):
        """Responde una pregunta factual sobre los coches YA mostrados, usando solo sus
        datos (anti-alucinación). No busca nada nuevo. Stream de tokens."""
        cols = ["modelo", "precio_eur", "km", "potencia_cv", "num_asientos", "num_puertas",
                "color", "combustible", "transmision_tipo", "anio_modelo", "propietarios",
                "consumo_l100km", "co2_g_km", "ciudad", "concesionario", "tin_porcentaje",
                "tae_porcentaje", "plazo_meses", "cuota_mensual_eur", "cuota_final_eur",
                "entrada_inicial_eur"]
        fichas = []
        for _, row in candidatos.head(3).iterrows():
            fichas.append({c: row[c] for c in cols
                           if c in candidatos.columns and pd.notna(row.get(c))})
        contexto = _json.dumps(fichas, ensure_ascii=False, default=str)
        system = (
            "Eres un asesor de vehículos de ocasión SEAT y CUPRA. El usuario pregunta sobre "
            "los coches que le ACABAS de mostrar. Responde SU pregunta en lenguaje natural y "
            "cercano, en 1-3 frases (máx 90 palabras), como un asesor hablando. "
            "**NUNCA devuelvas JSON, listas de campos ni nombres de campo crudos: redáctalo en "
            "prosa.** Usa SOLO los datos de abajo; no inventes ni busques otros coches; si el "
            "dato pedido no está, dilo con naturalidad. Interpreta los campos: cuota_mensual_eur "
            "= cuota en €/mes, plazo_meses = nº de cuotas, tin_porcentaje/tae_porcentaje = "
            "interés, entrada_inicial_eur = entrada (0 significa sin entrada), num_asientos = "
            "plazas, num_puertas = puertas.\n\n"
            f"Datos de los coches mostrados: {contexto}"
        )
        messages = [{"role": "system", "content": system}]
        messages.extend((historial or [])[-MAX_HISTORY:])
        messages.append({"role": "user", "content": consulta})
        for chunk in self._llm.chat(model=LLM_MODEL, messages=messages,
                                    options={"temperature": 0.3}, stream=True):
            piece = getattr(chunk.message, "content", None)
            if piece:
                yield piece

    # ── Clasificador LLM de refinamientos (fallback del regex) ────────────
    def _clasificar_refinamiento_llm(self, consulta: str) -> str | None:
        """FALLBACK: si el regex no reconoció un ajuste relativo, el LLM clasifica la
        frase en UNA intención de un conjunto CERRADO (o 'ninguna'). El LLM solo elige
        etiqueta —no genera valores—, así que es fiable y no alucina números; el delta lo
        aplica luego el código determinista anclado a lo mostrado. Devuelve nombre o None."""
        nombres = list(REFINAMIENTOS_POR_NOMBRE.keys())
        system = (
            "Eres un clasificador. El usuario ya vio una lista de coches y puede pedir un "
            "AJUSTE RELATIVO sobre ella. Clasifica su mensaje en EXACTAMENTE una etiqueta:\n"
            f"{', '.join(nombres)}, ninguna.\n"
            "Significado: mas_barato=más económico; mas_caro=gama más alta/gastar más; "
            "mas_km/menos_km=más o menos kilómetros; mas_potente=más potencia/cv/motor; "
            "menos_potente=menos potencia/no tanta; mas_nuevo=más reciente.\n"
            "Si el mensaje NO es uno de esos ajustes relativos (cambia marca/color/ciudad/"
            "combustible, es una pregunta, o pide algo nuevo), responde 'ninguna'.\n"
            'Responde SOLO JSON: {"intencion":"<etiqueta>"}.'
        )
        try:
            resp = self._llm.chat(
                model=LLM_MODEL,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": consulta}],
                format="json",
                options={"temperature": 0},
            )
            data = _json.loads((resp.message.content or "").strip() or "{}")
            intent = str(data.get("intencion", "")).strip()
            return intent if intent in REFINAMIENTOS_POR_NOMBRE else None
        except Exception:
            return None

    # ── Compilación del grafo ─────────────────────────────────────────────

    def _compilar(self):
        g = StateGraph(EstadoTurno)

        g.add_node("interpretar",       self._nodo_interpretar)
        g.add_node("preguntar",         self._nodo_preguntar)
        g.add_node("buscar",            self._nodo_buscar)
        g.add_node("recomendar",        self._nodo_recomendar)
        g.add_node("validar",           self._nodo_validar)
        g.add_node("responder_general", self._nodo_responder_general)

        g.add_edge(START, "interpretar")
        g.add_conditional_edges("interpretar", self._router)
        g.add_edge("preguntar",         END)
        g.add_edge("buscar",    "recomendar")
        g.add_edge("recomendar", "validar")
        g.add_edge("validar",           END)
        g.add_edge("responder_general", END)

        return g.compile()

    # ── Router ────────────────────────────────────────────────────────────

    def _router(self, estado: EstadoTurno) -> str:
        """Enruta hacia preguntar, buscar o responder_general según el perfil."""
        filtros = estado.get("filtros")
        if not (filtros and filtros.tiene_filtros()):
            return "responder_general"
        # Hay alguna señal: si queda algún slot por preguntar (crítico o refinado), preguntamos.
        if siguiente_slot(filtros, estado.get("ya_preguntados")) is not None:
            return "preguntar"
        return "buscar"

    # ── Nodos ─────────────────────────────────────────────────────────────

    def _nodo_interpretar(self, estado: EstadoTurno) -> dict:
        """Extrae filtros estructurados, traduce necesidades blandas y fusiona con el perfil."""
        filtros = self._interp.interpretar(estado["consulta"])
        derivados, _ = traducir_necesidades(estado["consulta"])
        filtros = enriquecer_filtros(filtros, derivados)
        interp_aporta = filtros.tiene_filtros()   # ¿el mensaje trae un filtro absoluto concreto?
        previos = estado.get("filtros_previos")
        ya = set(estado.get("ya_preguntados") or set())
        if es_reinicio(estado["consulta"]):   # reset total del estado
            previos, ya = None, set()
        if previos is not None:
            filtros = _merge_filtros(previos, filtros)
        # Fase de actualización de estado; los slots cambiados/eliminados quedan "tratados".
        _, hubo_cambio_plazas = aplicar_cambio_plazas(estado["consulta"], filtros)
        if hubo_cambio_plazas:
            ya.add("ocupantes")
        _, cambio_comb = aplicar_cambio_combustible(estado["consulta"], filtros)
        if cambio_comb:
            ya.add("combustible")
        if previos is not None:
            _, elim = aplicar_eliminaciones(estado["consulta"], filtros)
            ya |= {_ELIM_A_SLOT[e] for e in elim if e in _ELIM_A_SLOT}
            ref_previa = estado.get("referencia_previa")
            _, refinados = aplicar_refinamiento_relativo(estado["consulta"], filtros, ref_previa)
            if not refinados and not interp_aporta and _COMPARATIVO.search(estado["consulta"].lower()):
                intent = self._clasificar_refinamiento_llm(estado["consulta"])
                if intent:
                    aplicar_refinamiento_por_nombre(intent, filtros, ref_previa)
            _, cambio_car = aplicar_exclusion_caracter(estado["consulta"], filtros)
            if cambio_car:
                ya.add("uso")
        sanear_filtros(filtros)
        return {"filtros": filtros, "ya_preguntados": ya}

    def _nodo_preguntar(self, estado: EstadoTurno) -> dict:
        """Genera la pregunta del siguiente slot de perfilado pendiente."""
        slot = siguiente_slot(estado["filtros"], estado.get("ya_preguntados"))
        if slot is None:   # salvaguarda (el router solo enruta aquí si hay slot)
            return {"respuesta": "¿Puedes contarme un poco más sobre lo que buscas?",
                    "es_pregunta": True, "avisos": []}
        ya = set(estado.get("ya_preguntados") or set())
        ya.add(slot["nombre"])
        return {
            "respuesta":       slot["pregunta"],
            "es_pregunta":     True,
            "slot_preguntado": slot["nombre"],
            "opciones":        slot["opciones"],
            "avisos":          [],
            "ya_preguntados":  ya,
        }

    def _nodo_buscar(self, estado: EstadoTurno) -> dict:
        """Filtra el catálogo con los filtros estructurados."""
        resultado = self._buscador.buscar(estado["filtros"])
        return {"resultado": resultado}

    def _nodo_recomendar(self, estado: EstadoTurno) -> dict:
        """Genera la recomendación narrada (Recomendador + FAISS reranking)."""
        consulta_ctx = _consulta_con_contexto(estado["consulta"], estado.get("historial"))
        respuesta, candidatos_usados = self._recom.recomendar(
            estado["resultado"],
            consulta_ctx,
        )
        return {"respuesta_cruda": respuesta, "candidatos_usados": candidatos_usados}

    def _nodo_validar(self, estado: EstadoTurno) -> dict:
        """Verifica que los candidatos usados existen en el catálogo con datos correctos."""
        candidatos = estado.get("candidatos_usados", pd.DataFrame())
        avisos = self._validador.validar(candidatos, estado.get("filtros"))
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
        respuesta, avisos, filtros, candidatos, es_pregunta = grafo.ejecutar_turno(
            consulta, historial=[]
        )
        if es_pregunta:
            print("[pregunta de perfilado]")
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
