"""
recomendador.py — Agente Recomendador.

Combina los resultados estructurados del Buscador con búsqueda semántica (FAISS)
y genera una respuesta narrada en lenguaje natural con el LLM.

Estrategia híbrida:
  - Si el Buscador encontró resultados → los usa como candidatos y FAISS reordena
    por relevancia semántica con la consulta original.
  - Si el Buscador no encontró nada (filtros demasiado estrictos) → FAISS solo,
    búsqueda puramente semántica.

Fuentes de datos:
  - ResultadoBusqueda del Buscador (filtros estructurados)
  - Índice FAISS (rag/indexer.py)
LLM: qwen3.5 via Ollama cloud

Uso:
    from agents.interpretador import Interpretador
    from agents.buscador import Buscador
    from agents.recomendador import Recomendador

    interp   = Interpretador()
    buscador = Buscador()
    recom    = Recomendador(buscador=buscador)   # reutiliza el Buscador (no duplica RAM)

    filtros   = interp.interpretar("SUV híbrido por menos de 28000 euros")
    resultado = buscador.buscar(filtros)
    respuesta, candidatos = recom.recomendar(resultado, "SUV híbrido por menos de 28000 euros")
    print(respuesta)

Uso directo (test):
    python -m agents.recomendador "quiero un CUPRA eléctrico"
"""

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L108  def   _fmt_eur()
#   L114  def   _fmt_km()
#   L120  def   _vehiculo_a_texto()  — Convierte una fila del catálogo en texto estructurado para el
#   L154  def   _build_contexto()
#   L170  def   _texto_no_cumplidos()  — Convierte la lista (columna, valor) de filtros relajados en te
#   L179  def   _mensaje_bloqueo_duro()  — Mensaje honesto cuando un requisito DURO (p.ej. plazas) no tie
#   L193  def   _build_user_msg()
#   L222  class Recomendador()  — Genera recomendaciones narradas a partir del resultado del Bus
#     L228  def   __init__()  — Args:
#     L247  def   _get_retriever()  — Devuelve el Retriever FAISS, cargándolo solo la primera vez.
#     L263  def   _get_buscador()  — Devuelve el Buscador, instanciándolo solo si no fue inyectado.
#     L272  def   _rerank_con_faiss()  — Reordena df_candidatos por similitud semántica con la consulta
#     L297  def   _busqueda_semantica_pura()  — Fallback cuando el Buscador no encuentra nada: usa FAISS sobre
#     L318  def   recomendar()  — Genera una recomendación narrada en lenguaje natural.
#     L367  def   recomendar_stream()  — Versión streaming de `recomendar`. Yields tokens conforme los
#   L419  def   main()
# ╚═══ fin del índice ═══

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import ollama
import pandas as pd
from dotenv import load_dotenv

if TYPE_CHECKING:
    from agents.buscador import Buscador
    from rag.retriever import Retriever

load_dotenv()

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
ROOT  = _HERE.parent

DEFAULT_GOLD_DIR   = str(ROOT / "data" / "gold")
DEFAULT_INDEX_DIR  = str(ROOT / "data" / "faiss_index")

N_CANDIDATOS   = 3    # cuántos candidatos pasamos al LLM y mostramos como tarjetas
N_RECOMENDADOS = 3    # cuántos comenta el LLM en su respuesta

# Cliente LLM y modelo según LLM_PROVIDER (ollama|gemini). Ver agents/llm.py.
from agents.llm import get_llm_client, llm_model
LLM_MODEL   = llm_model()
_llm_client = get_llm_client()

SYSTEM_PROMPT = f"""Eres un asesor de vehículos de ocasión SEAT y CUPRA. Responde \
en español de forma natural, cercana y BREVE.

CONTEXTO IMPORTANTE: la ficha de cada coche (modelo, año, precio, km, ubicación, \
financiación, enlace) se muestra al cliente en TARJETAS aparte, debajo de tu \
mensaje. Por tanto NO repitas esos datos ni listes los coches uno a uno.

FORMATO (2-4 frases, máx 70 palabras):
1. PRIMERA frase: si hay algún criterio NO cumplido, o el cliente pide algo que no
   existe en el catálogo (p. ej. "2 plazas" y no hay), DILO AQUÍ, al principio y
   claro ("No tengo coches de 2 plazas; lo más parecido es…"). NUNCA entierres la
   negativa al final. Si todo se cumple, introduce las opciones conectándolas con el
   motivo de búsqueda del cliente.
2. Un comentario que destaque cuál encaja mejor y POR QUÉ (más potencia, mejor precio,
   menos kilómetros), refiriéndote a los modelos por su nombre.
3. Una frase final que invite a afinar, SIN preguntar.

REGLAS:
- Usa solo datos de los candidatos. No inventes nada.
- Háblale SOLO de los criterios que el cliente pidió (te los doy más abajo como
  "Criterios pedidos"). NO presentes un atributo del coche (sus km, su año) como si
  fuera un criterio que pidió el cliente. Ejemplo de lo que NO debes hacer: si el
  coche tiene 9.999 km, NO digas "el único con menos de 10.000 km" salvo que el
  cliente lo haya pedido así.
- HONESTIDAD ante criterios NO cumplidos: si en "Criterios NO cumplidos" hay alguno,
  NO digas que el coche "encaja perfectamente" ni "está dentro de tu rango". Reconoce
  con claridad qué cumple y qué NO (p. ej. "no hay ninguno por debajo de 30.000 €; el
  más ajustado cuesta 40.990 €").
- Para el tipo de coche usa EXACTAMENTE la "Carrocería" indicada. NO inventes el tipo.
- Si mencionas alguna cifra concreta, que sea exacta (sin redondear).
- NO repitas la ficha completa de cada coche (precio, km, etc.): ya están en las tarjetas.
- NO listes los coches en formato de lista con sus datos. Habla de ellos en prosa.
- NO hagas preguntas al cliente: ya hemos recogido sus preferencias.
- NO escribas enlaces ni URLs: la interfaz muestra el botón de ficha aparte.
"""


# ─── Helpers de formato ──────────────────────────────────────────────────────

def _fmt_eur(v) -> str:
    if pd.isna(v):
        return "precio no disponible"
    return f"{int(v):,}".replace(",", ".") + " €"


def _fmt_km(v) -> str:
    if pd.isna(v):
        return "km no disponibles"
    return f"{int(v):,}".replace(",", ".") + " km"


def _vehiculo_a_texto(row: pd.Series) -> str:
    """Convierte una fila del catálogo en texto estructurado para el LLM."""
    partes = []
    partes.append(f"Matrícula: {row.get('matricula', '?')}")
    partes.append(f"Modelo: {row.get('modelo', '?')}")
    partes.append(f"Año: {int(row['anio_modelo']) if pd.notna(row.get('anio_modelo')) else '?'}")
    partes.append(f"Kilómetros: {_fmt_km(row.get('km'))}")
    partes.append(f"Precio: {_fmt_eur(row.get('precio_eur'))}")
    # Carrocería/potencia/plazas: imprescindibles para que el LLM NO invente el tipo
    # de coche (p.ej. decir "monovolumen" cuando es un familiar).
    if pd.notna(row.get('tipo_carroceria')):
        partes.append(f"Carrocería: {row['tipo_carroceria']}")
    if pd.notna(row.get('potencia_cv')):
        partes.append(f"Potencia: {int(row['potencia_cv'])} CV")
    if pd.notna(row.get('num_asientos')):
        partes.append(f"Plazas: {int(row['num_asientos'])}")
    if pd.notna(row.get('combustible')):
        partes.append(f"Combustible: {row['combustible']}")
    if pd.notna(row.get('transmision_tipo')):
        partes.append(f"Transmisión: {row['transmision_tipo']}")
    if pd.notna(row.get('ciudad')):
        loc = row['ciudad']
        if pd.notna(row.get('concesionario')):
            loc += f" ({row['concesionario']})"
        partes.append(f"Ubicación: {loc}")
    if pd.notna(row.get('cuota_mensual_eur')) and pd.notna(row.get('plazo_meses')):
        fin = f"Financiación: {_fmt_eur(row['cuota_mensual_eur'])}/mes a {int(row['plazo_meses'])} meses"
        if pd.notna(row.get('tin_porcentaje')):
            fin += f" (TIN {row['tin_porcentaje']:.2f}%)"
        partes.append(fin)
    # El enlace (url) NO se pasa al LLM: la interfaz muestra el botón de ficha.
    return "\n  ".join(partes)


def _build_contexto(candidatos: pd.DataFrame) -> str:
    bloques = []
    for i, (_, row) in enumerate(candidatos.iterrows(), 1):
        bloques.append(f"[Vehículo {i}]\n  {_vehiculo_a_texto(row)}")
    return "\n\n".join(bloques)


# Etiquetas legibles para comunicar qué criterio pedido no se ha podido cumplir.
_ETIQUETA_FILTRO = {
    "num_asientos": "plazas", "precio_eur": "precio", "km": "kilómetros",
    "potencia_cv": "potencia (CV)", "anio_modelo": "año", "combustible": "combustible",
    "tipo_carroceria": "carrocería", "transmision_tipo": "cambio",
    "cuota_mensual_eur": "cuota mensual", "entrada_inicial_eur": "entrada",
}


def _texto_no_cumplidos(relajados: list) -> str:
    """Convierte la lista (columna, valor) de filtros relajados en texto legible."""
    partes = []
    for col, val in relajados or []:
        etq = _ETIQUETA_FILTRO.get(col, col)
        partes.append(f"{etq} ({val})")
    return ", ".join(partes)


def _mensaje_bloqueo_duro(bloqueados: list) -> str:
    """Mensaje honesto cuando un requisito DURO (p.ej. plazas) no tiene stock.

    A diferencia de los filtros blandos (que se relajan y se avisa con alternativas),
    un requisito duro NO se ignora: preferimos no enseñar coches que lo incumplen.
    """
    txt = _texto_no_cumplidos(bloqueados)
    return (
        f"Ahora mismo no tengo en catálogo ningún vehículo que cumpla un requisito "
        f"imprescindible que me has pedido: {txt}. No quiero ofrecerte coches que no "
        f"lo cumplan. ¿Quieres que ajustemos ese criterio o buscamos otra cosa?"
    )


def _build_user_msg(consulta: str, candidatos: pd.DataFrame, origen: str,
                    relajados: list | None = None, usados: list | None = None) -> str:
    contexto = _build_contexto(candidatos)
    cumplidos    = ", ".join(usados) if usados else "(sin criterios específicos)"
    no_cumplidos = _texto_no_cumplidos(relajados)

    msg = (
        f'El cliente busca: "{consulta}"\n\n'
        f"Criterios pedidos que SÍ cumplen los candidatos: {cumplidos}\n"
        f"Criterios pedidos NO cumplidos (los candidatos NO los cumplen): "
        f"{no_cumplidos or 'ninguno'}\n\n"
        f"IMPORTANTE: los criterios VIGENTES del cliente son EXACTAMENTE los dos "
        f"listados arriba. El texto entre comillas puede mezclar peticiones de turnos "
        f"anteriores ya cambiadas: NO menciones umbrales de precio/km/año que no estén "
        f"en esos criterios (p. ej. no digas 'no hay por encima de 45.000€' si eso ya "
        f"no es un criterio vigente).\n\n"
        f"Candidatos disponibles ({origen}):\n\n{contexto}"
    )
    if no_cumplidos:
        msg += (
            f"\n\nATENCIÓN: ningún coche cumple estos criterios pedidos: {no_cumplidos}. "
            f"Empieza tu respuesta reconociéndolo con honestidad (di qué no hay y cuál "
            f"es la alternativa más cercana); NO digas que 'encaja perfectamente'."
        )
    return msg


# ─── Agente ───────────────────────────────────────────────────────────────────

class Recomendador:
    """
    Genera recomendaciones narradas a partir del resultado del Buscador.
    Reranking semántico opcional con FAISS.
    """

    def __init__(
        self,
        index_dir: str = DEFAULT_INDEX_DIR,
        buscador: Optional["Buscador"] = None,
    ):
        """
        Args:
            index_dir: ruta al índice FAISS.
            buscador:  instancia de Buscador a reutilizar (evita duplicar el catálogo en RAM).
                       Si es None, se construirá perezosamente cuando haga falta.
        """
        self._index_dir       = index_dir
        self._buscador        = buscador
        self._retriever       = None   # se carga perezosamente la 1ª vez
        self._retriever_tried = False  # marker: si ya intentamos cargar y falló
        self.last_candidatos  = pd.DataFrame()  # rellenado por recomendar_stream()

    # ── Carga perezosa de dependencias caras ──────────────────────────────

    def _get_retriever(self) -> Optional["Retriever"]:
        """Devuelve el Retriever FAISS, cargándolo solo la primera vez."""
        if self._retriever is not None:
            return self._retriever
        if self._retriever_tried:
            return None
        self._retriever_tried = True
        try:
            from rag.retriever import Retriever
            self._retriever = Retriever(index_dir=self._index_dir)
            logger.info("Retriever FAISS cargado")
        except Exception as e:
            logger.warning("FAISS no disponible (%s). Reranking semántico desactivado.", e)
            self._retriever = None
        return self._retriever

    def _get_buscador(self) -> "Buscador":
        """Devuelve el Buscador, instanciándolo solo si no fue inyectado."""
        if self._buscador is None:
            from agents.buscador import Buscador
            self._buscador = Buscador()
        return self._buscador

    # ── Reranking semántico ───────────────────────────────────────────────

    def _rerank_con_faiss(
        self,
        df_candidatos: pd.DataFrame,
        consulta: str,
        n: int,
    ) -> pd.DataFrame:
        """Reordena df_candidatos por similitud semántica con la consulta."""
        retriever = self._get_retriever()
        if retriever is None:
            return df_candidatos.head(n)

        try:
            hits = retriever.search(consulta, k=min(n * 3, 50))
            matriculas_ranked = [h.get("matricula") for h in hits if h.get("matricula")]
            mask     = df_candidatos["matricula"].isin(set(matriculas_ranked))
            en_ambos = df_candidatos[mask].copy()
            orden    = {m: i for i, m in enumerate(matriculas_ranked)}
            en_ambos["_rank"] = en_ambos["matricula"].map(orden).fillna(999)
            en_ambos = en_ambos.sort_values("_rank").drop(columns=["_rank"])
            resto = df_candidatos[~mask]
            return pd.concat([en_ambos, resto], ignore_index=True).head(n)
        except Exception as e:
            logger.warning("Reranking semántico falló (%s). Uso orden del Buscador.", e)
            return df_candidatos.head(n)

    def _busqueda_semantica_pura(self, consulta: str, n: int) -> pd.DataFrame:
        """Fallback cuando el Buscador no encuentra nada: usa FAISS sobre todo el catálogo."""
        retriever = self._get_retriever()
        if retriever is None:
            return pd.DataFrame()

        try:
            hits       = retriever.search(consulta, k=n)
            matriculas = [h.get("matricula") for h in hits if h.get("matricula")]
            catalogo   = self._get_buscador()._catalogo
            mask       = catalogo["matricula"].isin(set(matriculas))
            df         = catalogo[mask].copy()
            orden      = {m: i for i, m in enumerate(matriculas)}
            df["_rank"] = df["matricula"].map(orden).fillna(999)
            return df.sort_values("_rank").drop(columns=["_rank"]).reset_index(drop=True)
        except Exception as e:
            logger.warning("Búsqueda semántica pura falló (%s).", e)
            return pd.DataFrame()

    # ── Interfaz pública ──────────────────────────────────────────────────

    def recomendar(
        self,
        resultado,           # ResultadoBusqueda del Buscador
        consulta: str,       # consulta original del usuario
        n: int = N_CANDIDATOS,
    ) -> tuple[str, pd.DataFrame]:
        """
        Genera una recomendación narrada en lenguaje natural.

        Returns:
            (respuesta, candidatos_usados)
            - respuesta:         texto narrado para el usuario
            - candidatos_usados: DataFrame con los vehículos pasados al LLM
        """
        # Bloqueo duro (p.ej. plazas) sin stock: avisar con honestidad, sin fallback semántico.
        if resultado.vacio() and getattr(resultado, "bloqueados", []):
            return _mensaje_bloqueo_duro(resultado.bloqueados), pd.DataFrame()

        if resultado.vacio():
            candidatos = self._busqueda_semantica_pura(consulta, n)
            origen     = "búsqueda semántica"
            relajados  = []
        else:
            candidatos = self._rerank_con_faiss(resultado.vehiculos, consulta, n)
            origen     = f"{resultado.total_matches} coincidencias estructurales"
            relajados  = getattr(resultado, "relajados", [])

        if len(candidatos) == 0:
            return (
                "No he encontrado vehículos que coincidan con tu búsqueda. "
                "¿Puedes darme más detalles o relajar algún filtro?",
                pd.DataFrame(),
            )

        user_msg = _build_user_msg(consulta, candidatos, origen, relajados,
                                   usados=getattr(resultado, "filtros_usados", []))

        response = _llm_client.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            options={"temperature": 0.3},
        )
        return response.message.content, candidatos

    # ── Versión streaming ─────────────────────────────────────────────────

    def recomendar_stream(
        self,
        resultado,
        consulta: str,
        n: int = N_CANDIDATOS,
    ):
        """
        Versión streaming de `recomendar`. Yields tokens conforme los devuelve el LLM.

        Tras consumir el generador, los candidatos usados quedan en `self.last_candidatos`.
        """
        # Bloqueo duro (p.ej. plazas) sin stock: avisar con honestidad, sin fallback semántico.
        if resultado.vacio() and getattr(resultado, "bloqueados", []):
            self.last_candidatos = pd.DataFrame()
            yield _mensaje_bloqueo_duro(resultado.bloqueados)
            return

        if resultado.vacio():
            candidatos = self._busqueda_semantica_pura(consulta, n)
            origen     = "búsqueda semántica"
            relajados  = []
        else:
            candidatos = self._rerank_con_faiss(resultado.vehiculos, consulta, n)
            origen     = f"{resultado.total_matches} coincidencias estructurales"
            relajados  = getattr(resultado, "relajados", [])

        self.last_candidatos = candidatos

        if len(candidatos) == 0:
            yield ("No he encontrado vehículos que coincidan con tu búsqueda. "
                   "¿Puedes darme más detalles o relajar algún filtro?")
            return

        user_msg = _build_user_msg(consulta, candidatos, origen, relajados,
                                   usados=getattr(resultado, "filtros_usados", []))

        for chunk in _llm_client.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            options={"temperature": 0.3},
            stream=True,
        ):
            piece = getattr(chunk.message, "content", None)
            if piece:
                yield piece


# ─── Main (test) ──────────────────────────────────────────────────────────────

def main() -> int:
    from agents.interpretador import Interpretador
    from agents.buscador import Buscador

    consulta = " ".join(sys.argv[1:]) if len(sys.argv) > 1 \
               else "busco un SUV híbrido automático por menos de 28000 euros"

    print(f"\n=== Agente Recomendador ({LLM_MODEL}) ===")
    print(f'Consulta: "{consulta}"\n')

    interp   = Interpretador()
    buscador = Buscador()
    recom    = Recomendador(buscador=buscador)

    filtros = interp.interpretar(consulta)
    print(filtros)

    resultado = buscador.buscar(filtros)
    print(f"\n{resultado}\n")

    print("Generando recomendación…\n")
    respuesta, candidatos = recom.recomendar(resultado, consulta)
    print("─" * 60)
    print(respuesta)
    print("─" * 60)
    print(f"\nCandidatos usados: {len(candidatos)}")
    if not candidatos.empty:
        cols = [c for c in ["matricula", "modelo", "precio_eur", "km", "anio_modelo"]
                if c in candidatos.columns]
        print(candidatos[cols].head().to_string(index=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
