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

N_CANDIDATOS   = 5    # cuántos candidatos pasamos al LLM
N_RECOMENDADOS = 3    # cuántos recomienda el LLM en su respuesta

# Cliente LLM y modelo según LLM_PROVIDER (ollama|gemini). Ver agents/llm.py.
from agents.llm import get_llm_client, llm_model
LLM_MODEL   = llm_model()
_llm_client = get_llm_client()

SYSTEM_PROMPT = f"""Eres un asesor de vehículos de ocasión SEAT y CUPRA. Responde \
en español de forma natural y concisa.

FORMATO (estricto):
1. Una frase de introducción (máx 20 palabras).
2. Lista de hasta {N_RECOMENDADOS} vehículos, uno por línea, con este formato exacto:
   **Modelo · Año · Precio €**
   km · ubicación · financiación (si la tiene)
3. Una frase final corta (máx 15 palabras) sugiriendo afinar la búsqueda.

REGLAS:
- Usa solo datos de los candidatos. No inventes nada.
- Cita SIEMPRE los valores exactos sin redondear (13.743 km, no 13.000 km).
- Total máximo: 120 palabras. No uses secciones extensas ni párrafos largos.
- Si hay menos de {N_RECOMENDADOS} candidatos, recomienda los que haya.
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
    if pd.notna(row.get('url')):
        partes.append(f"Enlace: {row['url']}")
    return "\n  ".join(partes)


def _build_contexto(candidatos: pd.DataFrame) -> str:
    bloques = []
    for i, (_, row) in enumerate(candidatos.iterrows(), 1):
        bloques.append(f"[Vehículo {i}]\n  {_vehiculo_a_texto(row)}")
    return "\n\n".join(bloques)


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
        if resultado.vacio():
            candidatos = self._busqueda_semantica_pura(consulta, n)
            origen     = "búsqueda semántica"
        else:
            candidatos = self._rerank_con_faiss(resultado.vehiculos, consulta, n)
            origen     = f"{resultado.total_matches} coincidencias estructurales"

        if len(candidatos) == 0:
            return (
                "No he encontrado vehículos que coincidan con tu búsqueda. "
                "¿Puedes darme más detalles o relajar algún filtro?",
                pd.DataFrame(),
            )

        contexto = _build_contexto(candidatos)
        user_msg = (
            f'El cliente busca: "{consulta}"\n\n'
            f"Candidatos disponibles ({origen}):\n\n{contexto}"
        )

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
        if resultado.vacio():
            candidatos = self._busqueda_semantica_pura(consulta, n)
            origen     = "búsqueda semántica"
        else:
            candidatos = self._rerank_con_faiss(resultado.vehiculos, consulta, n)
            origen     = f"{resultado.total_matches} coincidencias estructurales"

        self.last_candidatos = candidatos

        if len(candidatos) == 0:
            yield ("No he encontrado vehículos que coincidan con tu búsqueda. "
                   "¿Puedes darme más detalles o relajar algún filtro?")
            return

        contexto = _build_contexto(candidatos)
        user_msg = (
            f'El cliente busca: "{consulta}"\n\n'
            f"Candidatos disponibles ({origen}):\n\n{contexto}"
        )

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
