"""
normalizers.py — Helpers de parseo, normalización categórica e I/O.

Módulo común reutilizado por los pipelines bronze → silver. Centraliza:

  * Parsers de números con notación española ("63.918", "5.936,26").
  * Parsers de campos compuestos (potencia "85 kW (115PS)", transmisión
    "6 Cambio manual").
  * Mapas de normalización categórica (combustible, carrocería).
  * Extractor de finance estructurado (TIN, TAE, plazos, cuotas).
  * Helpers I/O agnósticos a S3/local.

Los mapas COMBUSTIBLE_MAP / CARROCERIA_MAP están basados en los valores
REALES vistos en bronze (snapshots 06/05, 10/05, 22/05). Si aparece una
categoría desconocida, el fallback la devuelve tal cual para no perder
información (la fila se mantiene en silver).
"""

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L86   def   _safe_str()
#   L93   def   parse_int_es()
#   L105  def   parse_float_es()
#   L120  def   parse_km()
#   L124  def   parse_potencia()  — '85 kW (115PS)' → (85, 115).
#   L137  def   parse_transmision()  — '6 Cambio manual' → ('manual', 6); '7 Cambio automático' → ('a
#   L157  def   parse_cp()  — '8430' o 8430 o '8430.0' → '08430'. None si vacío o no numéric
#   L169  def   normalize_fabricante()
#   L174  def   normalize_combustible()
#   L181  def   normalize_carroceria()
#   L188  def   normalize_color()
#   L193  def   normalize_ciudad()
#   L198  def   normalize_matricula()
#   L217  def   extract_finance()
#   L233  def   is_s3()
#   L237  def   read_parquet()
#   L246  def   write_parquet()
#   L260  def   list_event_parquets()  — Lista todos los parquets bajo un directorio (soporta s3:// y l
# ╚═══ fin del índice ═══

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import boto3
import pandas as pd

REGION = "eu-west-1"


# ─────────────────────────────────────────────────────────────────────
# Mapas de normalización categórica (basados en valores reales bronze)
# ─────────────────────────────────────────────────────────────────────

COMBUSTIBLE_MAP = {
    "gasolina":                 "Gasolina",
    "gas":                      "Gasolina",
    "diesel":                   "Diésel",
    "diésel":                   "Diésel",
    "eléctrico":                "Eléctrico",
    "electrico":                "Eléctrico",
    "híbrido electro/gasolina": "Híbrido",
    "hibrido electro/gasolina": "Híbrido",
    "híbrido electro/diesel":   "Híbrido",
    "hibrido electro/diesel":   "Híbrido",
    "híbrido enchufable":       "Híbrido enchufable",
    "hibrido enchufable":       "Híbrido enchufable",
    "phev":                     "Híbrido enchufable",
    "gnc":                      "GNC",
    "glp":                      "GLP",
}

CARROCERIA_MAP = {
    "berlina / sedan":         "Berlina",
    "berlina/sedan":           "Berlina",
    "berlina":                 "Berlina",
    "sedan":                   "Berlina",
    "suv":                     "SUV",
    "todo terreno / pick-up":  "Todo Terreno",
    "todo terreno":            "Todo Terreno",
    "monovolumen":             "Monovolumen",
    "familiar":                "Familiar",
    "ranchera":                "Familiar",
    "compacto":                "Compacto",
    "compact":                 "Compacto",
    "utilitario":              "Utilitario",
    "industrial ligero":       "Furgoneta",
    "coupé / deportivo":       "Coupé",
    "coupé":                   "Coupé",
    "coupe":                   "Coupé",
    "cabrio / roadster":       "Cabrio",
    "cabrio":                  "Cabrio",
    "descapotable":            "Cabrio",
    "convertible":             "Cabrio",
    "pickup":                  "Pickup",
    "pick-up":                 "Pickup",
    "furgoneta":               "Furgoneta",
    "van":                     "Furgoneta",
}


# ─────────────────────────────────────────────────────────────────────
# Helpers de parseo
# ─────────────────────────────────────────────────────────────────────

def _safe_str(value: Any) -> str | None:
    if pd.isna(value) or value is None:
        return None
    s = str(value).strip()
    return s or None


def parse_int_es(s: Any) -> int | None:
    txt = _safe_str(s)
    if txt is None:
        return None
    cleaned = re.sub(r"[^\d,\-]", "", txt)
    cleaned = cleaned.replace(",", ".")
    try:
        return int(float(cleaned))
    except (ValueError, TypeError):
        return None


def parse_float_es(s: Any) -> float | None:
    txt = _safe_str(s)
    if txt is None:
        return None
    if "," in txt and "." in txt:
        txt = txt.replace(".", "").replace(",", ".")
    elif "," in txt:
        txt = txt.replace(",", ".")
    cleaned = re.sub(r"[^\d.\-]", "", txt)
    try:
        return float(cleaned)
    except (ValueError, TypeError):
        return None


def parse_km(value: Any) -> int | None:
    return parse_int_es(value)


def parse_potencia(value: Any) -> tuple[int | None, int | None]:
    """'85 kW (115PS)' → (85, 115)."""
    txt = _safe_str(value)
    if txt is None:
        return None, None
    kw = re.search(r"(\d+)\s*kW", txt)
    cv = re.search(r"(\d+)\s*PS", txt)
    return (
        int(kw.group(1)) if kw else None,
        int(cv.group(1)) if cv else None,
    )


def parse_transmision(value: Any) -> tuple[str | None, int | None]:
    """'6 Cambio manual' → ('manual', 6); '7 Cambio automático' → ('automatico', 7).

    Usamos 'autom' como prefijo común porque 'automat' rompe con la tilde 'á'.
    """
    txt = _safe_str(value)
    if txt is None:
        return None, None
    low = txt.lower()
    marchas_m = re.match(r"^(\d+)\s+", low)
    marchas = int(marchas_m.group(1)) if marchas_m else None
    if "manual" in low:
        tipo = "manual"
    elif "autom" in low:
        tipo = "automatico"
    else:
        tipo = None
    return tipo, marchas


def parse_cp(value: Any) -> str | None:
    """'8430' o 8430 o '8430.0' → '08430'. None si vacío o no numérico."""
    txt = _safe_str(value)
    if txt is None:
        return None
    txt = txt.split(".")[0]
    digits = re.sub(r"\D", "", txt)
    if not digits:
        return None
    return digits.zfill(5)


def normalize_fabricante(value: Any) -> str | None:
    txt = _safe_str(value)
    return txt.upper() if txt else None


def normalize_combustible(value: Any) -> str | None:
    txt = _safe_str(value)
    if txt is None:
        return None
    return COMBUSTIBLE_MAP.get(txt.lower(), txt)


def normalize_carroceria(value: Any) -> str | None:
    txt = _safe_str(value)
    if txt is None:
        return None
    return CARROCERIA_MAP.get(txt.lower(), txt)


def normalize_color(value: Any) -> str | None:
    txt = _safe_str(value)
    return txt.capitalize() if txt else None


def normalize_ciudad(value: Any) -> str | None:
    txt = _safe_str(value)
    return txt.title() if txt else None


def normalize_matricula(value: Any) -> str | None:
    txt = _safe_str(value)
    return txt.upper() if txt else None


# ─────────────────────────────────────────────────────────────────────
# Extracción de finance estructurado desde financiacion_extendida
# ─────────────────────────────────────────────────────────────────────

_FIN_PATTERNS = {
    "tin_porcentaje":      (r"TIN:\s*([\d.,]+)\s*%",                                                      parse_float_es),
    "tae_porcentaje":      (r"TAE:\s*([\d.,]+)\s*%",                                                      parse_float_es),
    "plazo_meses":         (r"Ejemplo\s+de\s+cuota\s+a\s+(\d+)\s+meses",                                  lambda x: int(x) if x else None),
    "cuota_mensual_eur":   (r"Ejemplo\s+de\s+cuota\s+a\s+\d+\s+meses:?\s*([\d.,]+)\s*€",                  parse_float_es),
    "cuota_final_eur":     (r"cuota\s+final\s+(?:\(opcional\)|en\s+el\s+mes\s+\d+)\s+de\s+([\d.,]+)\s*€", parse_float_es),
    "entrada_inicial_eur": (r"Entrada\s+inicial:\s*([\d.,]+)\s*€",                                        parse_float_es),
}


def extract_finance(text: Any) -> dict[str, Any]:
    out: dict[str, Any] = {k: None for k in _FIN_PATTERNS}
    txt = _safe_str(text)
    if txt is None:
        return out
    for field, (pattern, caster) in _FIN_PATTERNS.items():
        m = re.search(pattern, txt, re.IGNORECASE)
        if m:
            out[field] = caster(m.group(1))
    return out


# ─────────────────────────────────────────────────────────────────────
# I/O — s3:// y rutas locales transparentes
# ─────────────────────────────────────────────────────────────────────

def is_s3(uri: str) -> bool:
    return uri.startswith("s3://")


def read_parquet(uri: str) -> pd.DataFrame:
    if is_s3(uri):
        bucket, key = uri.replace("s3://", "", 1).split("/", 1)
        s3 = boto3.client("s3", region_name=REGION)
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        return pd.read_parquet(io.BytesIO(body))
    return pd.read_parquet(uri)


def write_parquet(df: pd.DataFrame, uri: str) -> None:
    if is_s3(uri):
        bucket, key = uri.replace("s3://", "", 1).split("/", 1)
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        buf.seek(0)
        boto3.client("s3", region_name=REGION).put_object(
            Bucket=bucket, Key=key, Body=buf.getvalue()
        )
    else:
        Path(uri).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(uri, index=False)


def list_event_parquets(dir_uri: str) -> list[str]:
    """Lista todos los parquets bajo un directorio (soporta s3:// y local)."""
    if is_s3(dir_uri):
        bucket, prefix = dir_uri.replace("s3://", "", 1).split("/", 1)
        prefix = prefix.rstrip("/") + "/"
        s3 = boto3.client("s3", region_name=REGION)
        paginator = s3.get_paginator("list_objects_v2")
        uris: list[str] = []
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []) or []:
                if obj["Key"].endswith(".parquet"):
                    uris.append(f"s3://{bucket}/{obj['Key']}")
        return sorted(uris)
    base = Path(dir_uri)
    if not base.exists():
        return []
    return [str(p) for p in sorted(base.rglob("*.parquet"))]
