"""
interpretador.py — Agente Interpretador.

Analiza la consulta en lenguaje natural del usuario y devuelve filtros
estructurados validados contra el catálogo real (gold_taxonomia).

Fuente de datos: gold_taxonomia.parquet
LLM:            qwen3.5:cloud (configurable via OLLAMA_LLM_MODEL en .env)

Uso como módulo:
    from agents.interpretador import Interpretador
    agente = Interpretador()
    filtros = agente.interpretar("busco un SUV híbrido por menos de 25000 euros")
    print(filtros)

Uso directo (test):
    python -m agents.interpretador "quiero un SEAT León diésel automático"
"""

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L54   class Filtros()  — Filtros estructurados extraídos de la consulta del usuario.
#     L87   def   tiene_filtros()
#     L94   def   como_dict()
#     L97   def   __str__()
#   L107  class Interpretador()  — Extrae filtros estructurados de consultas en lenguaje natural.
#     L110  def   __init__()
#     L117  def   _load_taxonomy()
#     L126  def   _build_taxonomy_context()
#     L135  def   _build_system_prompt()
#     L183  def   _llamar_llm()
#     L208  def   _validar_y_construir()  — Valida los valores categóricos contra la taxonomía y construye
#     L258  def   interpretar()  — Punto de entrada principal. Recibe texto libre, devuelve Filtr
#   L267  def   main()
# ╚═══ fin del índice ═══

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import ollama
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

_HERE = Path(__file__).resolve().parent
ROOT  = _HERE.parent

DEFAULT_GOLD_DIR = str(ROOT / "data" / "gold")

# Cliente LLM y modelo según LLM_PROVIDER (ollama|gemini). Ver agents/llm.py.
from agents.llm import get_llm_client, llm_model
LLM_MODEL   = llm_model()
_llm_client = get_llm_client()

# Categorías que se validan contra la taxonomía
CATEGORIAS_VALIDABLES = [
    "fabricante", "carline", "combustible", "transmision_tipo",
    "tipo_carroceria", "color", "ciudad", "linea_equipamiento", "eficiencia",
]


# ─── Filtros ──────────────────────────────────────────────────────────────────

@dataclass
class Filtros:
    """Filtros estructurados extraídos de la consulta del usuario."""
    # Categóricos (validados contra gold_taxonomia)
    fabricante:        str | None = None
    carline:           str | None = None   # nombre del modelo: Arona, León, Formentor…
    combustible:       str | None = None
    transmision_tipo:  str | None = None
    tipo_carroceria:   str | None = None
    color:             str | None = None
    ciudad:            str | None = None
    linea_equipamiento: str | None = None
    eficiencia:        str | None = None
    # Numéricos (rangos)
    precio_min:        float | None = None
    precio_max:        float | None = None
    km_max:            int   | None = None
    anio_min:          int   | None = None
    anio_max:          int   | None = None
    potencia_min:      int   | None = None
    potencia_max:      int   | None = None   # potencia_cv <= valor ("menos potencia / no tanta")
    cuota_max:         float | None = None
    plazas_min:        int   | None = None   # num_asientos >= valor (familia numerosa / 7 plazas)
    plazas_max:        int   | None = None   # num_asientos <= valor ("2 plazas" / biplaza)
    sin_entrada:       bool  | None = None   # entrada_inicial_eur == 0
    # Conjuntos de valores aceptables (OR), derivados de reglas blandas (uso, ocupantes…).
    # No los propone el LLM; los rellena agents/perfilado.py. El Buscador aplica isin().
    tipo_carroceria_in: list[str] | None = None
    combustible_in:     list[str] | None = None
    # Resto de la consulta que no encaja en filtros
    texto_libre:       str | None = None
    # Advertencias de validación (valores que el LLM propuso pero no existen)
    advertencias:      list[str] = field(default_factory=list)

    def tiene_filtros(self) -> bool:
        return any(
            v is not None
            for k, v in asdict(self).items()
            if k not in ("advertencias", "texto_libre")
        )

    def como_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    def __str__(self) -> str:
        lineas = ["Filtros extraídos:"]
        for k, v in asdict(self).items():
            if v is not None and v != []:
                lineas.append(f"  {k:20s}: {v}")
        return "\n".join(lineas)


# ─── Agente ───────────────────────────────────────────────────────────────────

class Interpretador:
    """Extrae filtros estructurados de consultas en lenguaje natural."""

    def __init__(self, gold_dir: str = DEFAULT_GOLD_DIR):
        self._taxonomy     = self._load_taxonomy(gold_dir)
        self._tax_context  = self._build_taxonomy_context()
        self._system_prompt = self._build_system_prompt()

    # ── Carga de taxonomía ─────────────────────────────────────────────────

    def _load_taxonomy(self, gold_dir: str) -> dict[str, list[str]]:
        path = Path(gold_dir) / "gold_taxonomia.parquet"
        df   = pd.read_parquet(path)
        tax: dict[str, list[str]] = {}
        for cat in CATEGORIAS_VALIDABLES:
            sub = df[df["categoria"] == cat].sort_values("conteo", ascending=False)
            tax[cat] = sub["valor"].tolist()
        return tax

    def _build_taxonomy_context(self) -> str:
        lineas = []
        for cat, valores in self._taxonomy.items():
            muestra = valores[:20]  # máx 20 valores para no saturar el prompt
            lineas.append(f"- {cat}: {', '.join(muestra)}")
        return "\n".join(lineas)

    # ── Prompt ────────────────────────────────────────────────────────────

    def _build_system_prompt(self) -> str:
        return f"""Eres un asistente especializado en extraer filtros de búsqueda \
de vehículos de ocasión SEAT y CUPRA de un catálogo real.

VALORES VÁLIDOS EN EL CATÁLOGO (úsalos exactamente como aparecen):
{self._tax_context}

Tu tarea: analizar la consulta del usuario y devolver UN JSON con estos campos \
(pon null en los que no apliquen):

{{
  "fabricante":         null,
  "carline":            null,
  "combustible":        null,
  "transmision_tipo":   null,
  "tipo_carroceria":    null,
  "color":              null,
  "ciudad":             null,
  "linea_equipamiento": null,
  "eficiencia":         null,
  "precio_min":         null,
  "precio_max":         null,
  "km_max":             null,
  "anio_min":           null,
  "anio_max":           null,
  "potencia_min":       null,
  "cuota_max":          null,
  "plazas_min":         null,
  "sin_entrada":        null,
  "texto_libre":        null
}}

REGLAS:
- Para campos categóricos usa SIEMPRE valores de la lista de arriba. Si no encuentras \
coincidencia exacta, usa el valor más cercano de la lista o deja null.
- Para precios/km/año/potencia extrae el número sin unidades (ej: "25000", no "25.000 €").
- "plazas_min": número mínimo de asientos SOLO si el usuario pide explícitamente muchas \
plazas (ej: "para 7 personas", "familia numerosa" → 7). Para "familia" o "espacioso" sin \
número, NO uses plazas_min (casi todos tienen 5); déjalo a texto_libre.
- "sin_entrada": true SOLO si el usuario dice que no quiere/puede dar entrada inicial \
(ej: "sin entrada", "no tengo ahorros", "financiar el total"). En otro caso null.
- "texto_libre" recoge partes de la consulta que no encajan en ningún filtro \
(ej: "con pocos años de garantía", "para uso familiar", "para ciudad", "para montaña").
- Devuelve SOLO el JSON, sin texto adicional, sin markdown.
"""

    # ── Llamada al LLM ────────────────────────────────────────────────────

    def _llamar_llm(self, consulta: str) -> dict[str, Any]:
        response = _llm_client.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system",  "content": self._system_prompt},
                {"role": "user",    "content": consulta},
            ],
            format="json",
            options={"temperature": 0},  # determinista para extracción
        )
        raw = (response.message.content or "").strip()
        if not raw:
            return {}
        # El LLM a veces envuelve el JSON en ```json ... ``` o añade texto: extraer el objeto.
        if "{" in raw and "}" in raw:
            raw = raw[raw.find("{"): raw.rfind("}") + 1]
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            # Fallo transitorio del LLM (respuesta no-JSON): seguimos sin filtros
            # en vez de tumbar el chatbot.
            return {}

    # ── Validación ────────────────────────────────────────────────────────

    def _validar_y_construir(self, raw: dict[str, Any]) -> Filtros:
        """Valida los valores categóricos contra la taxonomía y construye Filtros."""
        advertencias: list[str] = []
        kwargs: dict[str, Any]  = {}

        for campo in CATEGORIAS_VALIDABLES:
            valor = raw.get(campo)
            if valor is None:
                continue
            valores_validos = self._taxonomy.get(campo, [])
            # Búsqueda case-insensitive
            match = next(
                (v for v in valores_validos if v.lower() == str(valor).lower()),
                None,
            )
            if match:
                kwargs[campo] = match
            else:
                advertencias.append(
                    f"'{valor}' no encontrado en '{campo}' — ignorado"
                )

        # Campos numéricos (sin validación de taxonomía)
        for campo in ("precio_min", "precio_max", "cuota_max"):
            v = raw.get(campo)
            if v is not None:
                try:
                    kwargs[campo] = float(v)
                except (TypeError, ValueError):
                    pass

        for campo in ("km_max", "anio_min", "anio_max", "potencia_min", "plazas_min"):
            v = raw.get(campo)
            if v is not None:
                try:
                    kwargs[campo] = int(v)
                except (TypeError, ValueError):
                    pass

        # Booleano (sin_entrada): solo True activa el filtro; False/None = indiferente
        if raw.get("sin_entrada") is True:
            kwargs["sin_entrada"] = True

        if raw.get("texto_libre"):
            kwargs["texto_libre"] = str(raw["texto_libre"])

        return Filtros(**kwargs, advertencias=advertencias)

    # ── Interfaz pública ──────────────────────────────────────────────────

    def interpretar(self, consulta: str) -> Filtros:
        """Punto de entrada principal. Recibe texto libre, devuelve Filtros."""
        raw     = self._llamar_llm(consulta)
        filtros = self._validar_y_construir(raw)
        return filtros


# ─── Main (test) ──────────────────────────────────────────────────────────────

def main() -> int:
    consulta = " ".join(sys.argv[1:]) if len(sys.argv) > 1 \
               else "busco un SUV híbrido automático por menos de 28000 euros con menos de 60000 km"

    print(f"\n=== Agente Interpretador ({LLM_MODEL}) ===")
    print(f"Consulta: \"{consulta}\"\n")

    agente  = Interpretador()
    filtros = agente.interpretar(consulta)

    print(filtros)

    if filtros.advertencias:
        print("\nAdvertencias:")
        for a in filtros.advertencias:
            print(f"  ⚠  {a}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
