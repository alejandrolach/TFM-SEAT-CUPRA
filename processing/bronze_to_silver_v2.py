"""
bronze_to_silver_v2.py — Pipeline incremental bronze → silver, schema 2.0.0.

Construye/actualiza un modelo medallion de 6 tablas:

  ENTIDADES (SCD Type 2 — versiona cuando cambia el row_hash):
    1. vehiculo                    — identidad del coche (1 fila por matrícula vigente)
    2. especificaciones_tecnicas   — motor, transmisión, consumos (1:1 con vehiculo)
    3. media                       — URLs imágenes (placeholder, vacía hoy)

  EVENTOS (append-only — una fila por scraping):
    4. oferta_comercial            — precio, km, financiación numérica, ubicación
    5. oferta_textos               — textos crudos de financiación (input del RAG)

  LIFECYCLE (upsert — 1 fila por matrícula):
    6. vehiculo_lifecycle          — primer_visto, ultimo_visto, activo

Idempotencia: re-procesar el mismo scraping (mismo scraped_at) NO duplica filas.

Uso:
    # Procesar un parquet bronze local sobre el silver local (data/silver/)
    python processing/bronze_to_silver_v2.py --input data/raw/historico/coches_seat_20260506T180535Z.parquet

    # Procesar desde S3
    python processing/bronze_to_silver_v2.py \\
        --input s3://tfm-seatcode-bronze/dasweltauto/seat/2026/05/22/coches_seat_20260522T210629Z.parquet \\
        --silver-dir s3://tfm-seatcode-silver/dasweltauto/seat

    # Dry-run (no escribe nada)
    python processing/bronze_to_silver_v2.py --input ... --dry-run
"""

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L130  def   build_vehiculo()
#   L151  def   build_especificaciones()
#   L172  def   build_oferta_comercial()
#   L194  def   build_oferta_textos()
#   L208  def   compute_row_hash()  — sha256(col1|col2|...) por fila sobre las hash_cols. NaN → "" p
#   L219  def   scd2_merge()  — Merge SCD Type 2.
#   L300  def   append_eventos()  — Añade filas nuevas evitando duplicar (matricula, scraped_at) y
#   L325  def   update_lifecycle()  — Actualiza el ciclo de vida de cada matrícula tras un scraping.
#   L423  def   silver_paths()  — Devuelve los URIs de cada tabla del silver.
#   L441  def   event_partition_uri()  — Construye la URI particionada del evento (year/month/day/<tabl
#   L451  def   safe_read()  — Lee un parquet si existe, devuelve None si no.
#   L459  def   read_all_events()  — Une todos los parquets de eventos (oferta_comercial / oferta_t
#   L472  def   umbral_promocion()  — Umbral mínimo de filas limpias para aceptar una promoción (gua
#   L478  def   lote_es_anomalo()  — True si el lote es anómalamente pequeño y la promoción debe re
#   L488  def   process()
#   L664  def   main()
# ╚═══ fin del índice ═══

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import pandas as pd

# Permite ejecutar el archivo como script suelto (`python processing/bronze_to_silver_v2.py …`)
# además de como módulo (`python -m processing.bronze_to_silver_v2`).
_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from processing.normalizers import (
    REGION,
    _safe_str,
    extract_finance,
    is_s3,
    list_event_parquets,
    normalize_carroceria,
    normalize_ciudad,
    normalize_color,
    normalize_combustible,
    normalize_fabricante,
    normalize_matricula,
    parse_cp,
    parse_km,
    parse_potencia,
    parse_transmision,
    read_parquet,
    write_parquet,
)

SILVER_SCHEMA_VERSION = "2.0.0"

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SILVER_DIR = ROOT / "data" / "silver"

# ─────────────────────────────────────────────────────────────────────
# Schema: columnas de negocio de cada tabla (sin metadatos SCD2/append)
# ─────────────────────────────────────────────────────────────────────

# Tablas SCD2: row_hash se calcula sobre las HASH_COLS.
#
# Distinción clave:
#   - BUSINESS_COLS = todas las columnas de negocio que van en la tabla.
#   - HASH_COLS     = subset sobre el que se calcula el hash que dispara una
#                     nueva versión. Excluimos:
#                       * `vehiculo.url`           → el CMS de DasWeltAuto rota
#                         el ID numérico al final de la URL aunque la matrícula
#                         y todo lo demás siga igual; meterlo en el hash genera
#                         versiones espurias.
#                       * `especificaciones_tecnicas.co2_g_km` → ruido del
#                         scraper (NaN ↔ valor entre scrapings consecutivos);
#                         no representa un cambio real del coche.
#
# La columna queda en la tabla y en la última versión vigente, simplemente no
# dispara versionado.

VEHICULO_HASH_COLS = [
    "fabricante", "carline", "modelo", "descripcion", "linea_equipamiento",
    "tipo_vehiculo", "tipo_carroceria", "color",
    "num_puertas", "num_asientos",
    "anio_modelo", "anio_produccion", "fecha_matricula", "propietarios",
]

ESPECIFICACIONES_HASH_COLS = [
    "combustible", "transmision_tipo", "marchas",
    "potencia_kw", "potencia_cv", "cilindrada_cc",
    "eficiencia", "consumo_l100km",
]

MEDIA_HASH_COLS = ["image_url", "orden"]

# Tablas append-only: PK compuesta = (matricula, scraped_at).
OFERTA_COMERCIAL_COLS = [
    "matricula", "scraped_at",
    "km", "precio_eur",
    "tin_porcentaje", "tae_porcentaje", "plazo_meses",
    "cuota_mensual_eur", "cuota_final_eur", "entrada_inicial_eur",
    "concesionario", "ciudad", "cp",
]

OFERTA_TEXTOS_COLS = [
    "matricula", "scraped_at",
    "financiacion_texto", "financiacion_extendida", "financiacion_cuotas",
]

SCD2_META_COLS = ["valido_desde", "valido_hasta", "is_current", "row_hash"]


# ─────────────────────────────────────────────────────────────────────
# Construcción de filas desde bronze
# ─────────────────────────────────────────────────────────────────────

def build_vehiculo(df_bronze: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["matricula"]          = df_bronze["matricula"].apply(normalize_matricula)
    out["fabricante"]         = df_bronze["fabricante"].apply(normalize_fabricante)
    out["carline"]            = df_bronze["carline"].apply(_safe_str)
    out["modelo"]             = df_bronze["modelo"].apply(_safe_str)
    out["descripcion"]        = df_bronze["descripcion"].apply(_safe_str)
    out["linea_equipamiento"] = df_bronze["linea_equipamiento"].apply(_safe_str)
    out["tipo_vehiculo"]      = df_bronze["tipo_vehiculo"].apply(_safe_str)
    out["tipo_carroceria"]    = df_bronze["tipo_carroceria"].apply(normalize_carroceria)
    out["color"]              = df_bronze["color"].apply(normalize_color)
    out["num_puertas"]        = pd.to_numeric(df_bronze["num_puertas"],    errors="coerce").astype("Int64")
    out["num_asientos"]       = pd.to_numeric(df_bronze["num_asientos"],   errors="coerce").astype("Int64")
    out["anio_modelo"]        = pd.to_numeric(df_bronze["año_modelo"],     errors="coerce").astype("Int64")
    out["anio_produccion"]    = pd.to_numeric(df_bronze["año_produccion"], errors="coerce").astype("Int64")
    out["fecha_matricula"]    = pd.to_datetime(df_bronze["fecha_matricula"], format="%Y-%m", errors="coerce")
    out["propietarios"]       = pd.to_numeric(df_bronze["propietarios"],   errors="coerce").astype("Int64")
    out["url"]                = df_bronze["url"].apply(_safe_str)
    return out


def build_especificaciones(df_bronze: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["matricula"] = df_bronze["matricula"].apply(normalize_matricula)

    out["combustible"] = df_bronze["combustible"].apply(normalize_combustible)

    trans = df_bronze["transmision"].apply(parse_transmision)
    out["transmision_tipo"] = trans.apply(lambda t: t[0])
    out["marchas"]          = pd.array(trans.apply(lambda t: t[1]), dtype="Int64")

    pot = df_bronze["potencia"].apply(parse_potencia)
    out["potencia_kw"] = pd.array(pot.apply(lambda t: t[0]), dtype="Int64")
    out["potencia_cv"] = pd.array(pot.apply(lambda t: t[1]), dtype="Int64")

    out["cilindrada_cc"]  = pd.to_numeric(df_bronze["cilindrada"],     errors="coerce").astype("Int64")
    out["eficiencia"]     = df_bronze["eficiencia"].apply(_safe_str)
    out["consumo_l100km"] = pd.to_numeric(df_bronze["consumo_l100km"], errors="coerce")
    out["co2_g_km"]       = pd.to_numeric(df_bronze["co2_g_km"],       errors="coerce")
    return out


def build_oferta_comercial(df_bronze: pd.DataFrame, scraped_at: pd.Timestamp) -> pd.DataFrame:
    out = pd.DataFrame()
    out["matricula"]  = df_bronze["matricula"].apply(normalize_matricula)
    out["scraped_at"] = scraped_at

    out["km"]         = pd.array(df_bronze["km"].apply(parse_km), dtype="Int64")
    out["precio_eur"] = pd.to_numeric(df_bronze["precio_eur"], errors="coerce").astype("Int64")

    fin = pd.DataFrame(df_bronze["financiacion_extendida"].apply(extract_finance).tolist())
    out["tin_porcentaje"]      = fin["tin_porcentaje"]
    out["tae_porcentaje"]      = fin["tae_porcentaje"]
    out["plazo_meses"]         = pd.array(fin["plazo_meses"], dtype="Int64")
    out["cuota_mensual_eur"]   = fin["cuota_mensual_eur"]
    out["cuota_final_eur"]     = fin["cuota_final_eur"]
    out["entrada_inicial_eur"] = fin["entrada_inicial_eur"]

    out["concesionario"] = df_bronze["concesionario"].apply(_safe_str)
    out["ciudad"]        = df_bronze["ciudad"].apply(normalize_ciudad)
    out["cp"]            = df_bronze["cp"].apply(parse_cp)
    return out[OFERTA_COMERCIAL_COLS]


def build_oferta_textos(df_bronze: pd.DataFrame, scraped_at: pd.Timestamp) -> pd.DataFrame:
    out = pd.DataFrame()
    out["matricula"]              = df_bronze["matricula"].apply(normalize_matricula)
    out["scraped_at"]             = scraped_at
    out["financiacion_texto"]     = df_bronze["financiacion_texto"].fillna("")
    out["financiacion_extendida"] = df_bronze["financiacion_extendida"].fillna("")
    out["financiacion_cuotas"]    = df_bronze["financiacion_cuotas"].fillna("")
    return out[OFERTA_TEXTOS_COLS]


# ─────────────────────────────────────────────────────────────────────
# Hashing determinístico para detectar cambios SCD2
# ─────────────────────────────────────────────────────────────────────

def compute_row_hash(df: pd.DataFrame, hash_cols: list[str]) -> pd.Series:
    """sha256(col1|col2|...) por fila sobre las hash_cols. NaN → "" para que sea estable."""
    payload = df[hash_cols].astype(object).where(df[hash_cols].notna(), "").astype(str)
    joined = payload.agg("|".join, axis=1)
    return joined.apply(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())


# ─────────────────────────────────────────────────────────────────────
# SCD Type 2 merge
# ─────────────────────────────────────────────────────────────────────

def scd2_merge(
    df_actual: pd.DataFrame | None,
    df_nuevo:  pd.DataFrame,
    pk_col: str,
    hash_cols: list[str],
    scraped_at: pd.Timestamp,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Merge SCD Type 2.

    - df_actual: silver vigente (con SCD2_META_COLS). Puede ser None si es la primera carga.
    - df_nuevo:  filas del scraping actual (business cols + PK).
    - pk_col:    clave lógica (matricula).
    - hash_cols: subset de columnas sobre el que se calcula el hash que dispara
                 una nueva versión. Columnas fuera del hash quedan en la tabla
                 pero no provocan versionado.
    - scraped_at: timestamp del scraping (uniforme para todas las filas).

    Devuelve (df_silver_actualizado, stats).
    """
    df_nuevo = df_nuevo.copy()
    df_nuevo["row_hash"]     = compute_row_hash(df_nuevo, hash_cols)
    df_nuevo["valido_desde"] = scraped_at
    df_nuevo["valido_hasta"] = pd.NaT
    df_nuevo["is_current"]   = True

    stats = {"insertados_nuevos": 0, "versionados_por_cambio": 0, "sin_cambios": 0}

    if df_actual is None or df_actual.empty:
        stats["insertados_nuevos"] = len(df_nuevo)
        return df_nuevo.reset_index(drop=True), stats

    # Solo trabajamos con la versión vigente de cada PK
    current_mask = df_actual["is_current"].fillna(False)
    df_current   = df_actual[current_mask]
    df_historic  = df_actual[~current_mask]

    # Index lateral por PK para lookup rápido
    hashes_actuales = df_current.set_index(pk_col)["row_hash"]

    a_insertar = []
    a_cerrar_pks = []

    for _, row in df_nuevo.iterrows():
        pk = row[pk_col]
        if pk not in hashes_actuales.index:
            # PK nueva → INSERT
            a_insertar.append(row)
            stats["insertados_nuevos"] += 1
        elif hashes_actuales.loc[pk] == row["row_hash"]:
            # Sin cambios → no hacer nada
            stats["sin_cambios"] += 1
        else:
            # Cambió → cerrar versión vieja + INSERT nueva
            a_cerrar_pks.append(pk)
            a_insertar.append(row)
            stats["versionados_por_cambio"] += 1

    # Cerrar versiones viejas que han cambiado
    if a_cerrar_pks:
        mask_cerrar = df_current[pk_col].isin(a_cerrar_pks)
        df_cerradas = df_current[mask_cerrar].copy()
        df_cerradas["is_current"]   = False
        df_cerradas["valido_hasta"] = scraped_at
        df_current_no_cerradas = df_current[~mask_cerrar]
    else:
        df_cerradas = df_current.iloc[0:0]
        df_current_no_cerradas = df_current

    # Reconstruir silver: histórico + vigentes-no-tocadas + cerradas + insertadas
    df_insertadas = pd.DataFrame(a_insertar) if a_insertar else df_nuevo.iloc[0:0]
    df_resultado = pd.concat(
        [df_historic, df_current_no_cerradas, df_cerradas, df_insertadas],
        ignore_index=True,
    )
    return df_resultado, stats


# ─────────────────────────────────────────────────────────────────────
# Append-only (ofertas) — idempotente
# ─────────────────────────────────────────────────────────────────────

def append_eventos(
    df_actual: pd.DataFrame | None,
    df_nuevo:  pd.DataFrame,
    pk_cols: list[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Añade filas nuevas evitando duplicar (matricula, scraped_at) ya existentes."""
    if df_actual is None or df_actual.empty:
        return df_nuevo.reset_index(drop=True), {"añadidas": len(df_nuevo), "duplicadas_descartadas": 0}

    key_actuales = set(map(tuple, df_actual[pk_cols].itertuples(index=False, name=None)))
    mask_no_dup = ~df_nuevo[pk_cols].apply(tuple, axis=1).isin(key_actuales)
    df_a_añadir = df_nuevo[mask_no_dup]

    stats = {
        "añadidas": int(mask_no_dup.sum()),
        "duplicadas_descartadas": int((~mask_no_dup).sum()),
    }
    df_resultado = pd.concat([df_actual, df_a_añadir], ignore_index=True)
    return df_resultado, stats


# ─────────────────────────────────────────────────────────────────────
# Lifecycle (upsert por matrícula)
# ─────────────────────────────────────────────────────────────────────

def update_lifecycle(
    df_actual: pd.DataFrame | None,
    matriculas_vistas: pd.Series,
    scraped_at: pd.Timestamp,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Actualiza el ciclo de vida de cada matrícula tras un scraping.

    - Si una matrícula NUEVA aparece: INSERT primer_visto=ultimo_visto=scraped_at, activo=True.
    - Si una matrícula EXISTENTE aparece: UPDATE ultimo_visto, +1 num_apariciones, activo=True, fecha_desaparicion=NaT.
    - Si una matrícula EXISTENTE no aparece en este scraping y este scraped_at es el más reciente:
        marca activo=False y fecha_desaparicion=ultimo_visto.
    """
    matriculas_set = set(matriculas_vistas.dropna().unique())

    if df_actual is None or df_actual.empty:
        df_actual = pd.DataFrame(columns=[
            "matricula", "primer_visto", "ultimo_visto",
            "num_apariciones", "activo", "fecha_desaparicion", "dias_en_venta",
        ])

    actuales = df_actual.set_index("matricula").to_dict("index") if not df_actual.empty else {}

    nuevas_filas = []
    actualizadas = 0
    insertadas = 0

    for matricula in matriculas_set:
        if matricula in actuales:
            row = actuales[matricula]
            # Idempotencia: solo incrementamos si este scraped_at es estrictamente nuevo.
            # Asumimos procesamiento en orden cronológico (si se reprocesa el mismo
            # parquet, num_apariciones no se duplica).
            ultimo = row.get("ultimo_visto")
            primer = row.get("primer_visto")
            if pd.isna(primer) or scraped_at < primer:
                row["primer_visto"] = scraped_at
            if pd.isna(ultimo) or scraped_at > ultimo:
                row["ultimo_visto"]    = scraped_at
                row["num_apariciones"] = (row.get("num_apariciones") or 0) + 1
            row["activo"]             = True
            row["fecha_desaparicion"] = pd.NaT
            actuales[matricula] = row
            actualizadas += 1
        else:
            nuevas_filas.append({
                "matricula":          matricula,
                "primer_visto":       scraped_at,
                "ultimo_visto":       scraped_at,
                "num_apariciones":    1,
                "activo":             True,
                "fecha_desaparicion": pd.NaT,
                "dias_en_venta":      0,
            })
            insertadas += 1

    # Marcar como inactivas las matrículas que no aparecieron en este scraping
    # SI este scraped_at es el más reciente que hemos visto.
    desactivadas = 0
    for matricula, row in actuales.items():
        if matricula not in matriculas_set:
            ultimo_global = row.get("ultimo_visto")
            if pd.isna(ultimo_global) or scraped_at >= ultimo_global:
                if row.get("activo", False):
                    row["activo"]             = False
                    row["fecha_desaparicion"] = ultimo_global
                    actuales[matricula] = row
                    desactivadas += 1

    # Reconstrucción explícita: el to_dict("index") sacó "matricula" del row interno.
    rows_existentes = []
    for matricula, fields in actuales.items():
        fields = dict(fields)
        fields["matricula"] = matricula
        rows_existentes.append(fields)

    df_resultado = pd.concat(
        [pd.DataFrame(rows_existentes), pd.DataFrame(nuevas_filas)],
        ignore_index=True,
    )

    # Recalcular dias_en_venta
    if not df_resultado.empty:
        delta = df_resultado["ultimo_visto"] - df_resultado["primer_visto"]
        df_resultado["dias_en_venta"] = (delta.dt.total_seconds() // 86400).astype("Int64")

    stats = {
        "insertadas":    insertadas,
        "actualizadas":  actualizadas,
        "desactivadas":  desactivadas,
        "total":         len(df_resultado),
    }
    return df_resultado, stats


# ─────────────────────────────────────────────────────────────────────
# Paths y orquestación
# ─────────────────────────────────────────────────────────────────────

def silver_paths(silver_dir: str) -> dict[str, str]:
    """Devuelve los URIs de cada tabla del silver."""
    sep = "/" if is_s3(silver_dir) else None
    base = silver_dir.rstrip("/")
    if sep:
        join = lambda *parts: sep.join([base, *parts])
    else:
        join = lambda *parts: str(Path(base, *parts))
    return {
        "vehiculo":                  join("vehiculo.parquet"),
        "especificaciones_tecnicas": join("especificaciones_tecnicas.parquet"),
        "media":                     join("media.parquet"),
        "vehiculo_lifecycle":        join("vehiculo_lifecycle.parquet"),
        "oferta_comercial_dir":      join("oferta_comercial"),
        "oferta_textos_dir":         join("oferta_textos"),
    }


def event_partition_uri(base_dir: str, table: str, scraped_at: pd.Timestamp) -> str:
    """Construye la URI particionada del evento (year/month/day/<table>_<ts>.parquet)."""
    ts = scraped_at.strftime("%Y%m%dT%H%M%SZ")
    yyyy, mm, dd = scraped_at.strftime("%Y/%m/%d").split("/")
    fname = f"{table}_{ts}.parquet"
    if is_s3(base_dir):
        return "/".join([base_dir.rstrip("/"), yyyy, mm, dd, fname])
    return str(Path(base_dir, yyyy, mm, dd, fname))


def safe_read(uri: str) -> pd.DataFrame | None:
    """Lee un parquet si existe, devuelve None si no."""
    try:
        return read_parquet(uri)
    except Exception:
        return None


def read_all_events(dir_uri: str, cols: list[str]) -> pd.DataFrame:
    """Une todos los parquets de eventos (oferta_comercial / oferta_textos)."""
    parquets = list_event_parquets(dir_uri)
    if not parquets:
        return pd.DataFrame(columns=cols)
    dfs = [read_parquet(p) for p in parquets]
    return pd.concat(dfs, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────
# Pipeline principal
# ─────────────────────────────────────────────────────────────────────

def umbral_promocion(n_activos_prev: int, min_filas_abs: int, min_filas_ratio: float) -> int:
    """Umbral mínimo de filas limpias para aceptar una promoción (guardrail
    anti-scrape-parcial)."""
    return max(min_filas_abs, int(min_filas_ratio * n_activos_prev))


def lote_es_anomalo(
    n_clean: int, n_activos_prev: int,
    min_filas_abs: int = 2000, min_filas_ratio: float = 0.5,
) -> bool:
    """True si el lote es anómalamente pequeño y la promoción debe rechazarse.
    Desactivado en bootstrap (sin lifecycle previo, n_activos_prev == 0)."""
    return n_activos_prev > 0 and n_clean < umbral_promocion(
        n_activos_prev, min_filas_abs, min_filas_ratio)


def process(
    input_uri: str,
    silver_dir: str,
    dry_run: bool = False,
    min_filas_abs: int = 2000,
    min_filas_ratio: float = 0.5,
) -> dict[str, Any]:
    print(f"\n=== bronze → silver v{SILVER_SCHEMA_VERSION} ===")
    print(f"Input:      {input_uri}")
    print(f"Silver dir: {silver_dir}")
    print(f"DryRun:     {dry_run}\n")

    paths = silver_paths(silver_dir)

    # 1. Leer bronze
    print("[1/6] Leyendo bronze…")
    df_bronze = read_parquet(input_uri)
    print(f"  {len(df_bronze)} filas, {len(df_bronze.columns)} columnas")

    scraped_at = pd.to_datetime(df_bronze["scraped_at"].iloc[0], utc=True)
    scraped_at = pd.Timestamp(scraped_at).tz_convert("UTC")
    print(f"  scraped_at del lote: {scraped_at.isoformat()}")

    # Filtros de calidad (igual que v1): descartar sin matrícula/precio/url/km
    bronze_norm = df_bronze.copy()
    bronze_norm["matricula"]  = bronze_norm["matricula"].apply(normalize_matricula)
    bronze_norm["precio_num"] = pd.to_numeric(bronze_norm["precio_eur"], errors="coerce")
    bronze_norm["km_num"]     = bronze_norm["km"].apply(parse_km)

    bad = (
        bronze_norm["matricula"].isna()
        | (bronze_norm["precio_num"].isna() | (bronze_norm["precio_num"] <= 0))
        | bronze_norm["url"].isna()
        | bronze_norm["km_num"].isna()
    )
    n_descartadas = int(bad.sum())
    df_bronze_clean = bronze_norm[~bad].reset_index(drop=True)
    # Dedup intra-scraping por matrícula (last wins, ya filtrado por NaN)
    df_bronze_clean = df_bronze_clean.drop_duplicates(subset=["matricula"], keep="last").reset_index(drop=True)
    print(f"  filtradas {n_descartadas} filas inválidas → {len(df_bronze_clean)} filas limpias")

    # ── GUARDRAIL anti-scrape-parcial ──────────────────────────────────
    # Incidente 01/06/2026: un scrape bloqueado por el anti-bot trajo solo
    # 723 de ~3.846 coches. Al procesarlo, el lifecycle marcó ~3.444
    # vehículos como "desaparecidos" (cuando seguían a la venta) y el gold
    # cayó a 680 filas. Para que un fallo de ADQUISICIÓN no destruya el
    # estado bueno, rechazamos la promoción cuando el lote limpio es
    # anómalamente pequeño respecto al inventario activo previo: tratamos un
    # scrape que ve <50% del catálogo activo como fallo de adquisición, no
    # como evento de mercado.
    n_clean = len(df_bronze_clean)
    df_lc_actual = safe_read(paths["vehiculo_lifecycle"])
    if df_lc_actual is not None and "activo" in df_lc_actual.columns:
        n_activos_prev = int((df_lc_actual["activo"] == True).sum())  # noqa: E712
    else:
        n_activos_prev = 0
    umbral = umbral_promocion(n_activos_prev, min_filas_abs, min_filas_ratio)
    if lote_es_anomalo(n_clean, n_activos_prev, min_filas_abs, min_filas_ratio):
        msg = (
            f"PROMOCION RECHAZADA: lote anomalamente pequeño "
            f"(filas_limpias={n_clean} < umbral={umbral} = "
            f"max({min_filas_abs}, {min_filas_ratio:.0%} x {n_activos_prev} activos previos)). "
            f"Probable fallo de adquisicion (anti-bot). No se escribe silver; "
            f"se conserva el ultimo estado bueno."
        )
        print(f"\n[!] {msg}")
        return {
            "skipped":        True,
            "skip_reason":    msg,
            "scraped_at":     scraped_at.isoformat(),
            "n_bronze_clean": n_clean,
            "n_activos_prev": n_activos_prev,
            "umbral":         umbral,
        }

    # 2. SCD2 — vehiculo
    print("\n[2/6] SCD2 vehiculo…")
    df_veh_nuevo = build_vehiculo(df_bronze_clean)
    df_veh_actual = safe_read(paths["vehiculo"])
    df_veh_final, stats_veh = scd2_merge(
        df_veh_actual, df_veh_nuevo, pk_col="matricula",
        hash_cols=VEHICULO_HASH_COLS, scraped_at=scraped_at,
    )
    print(f"  insertadas={stats_veh['insertados_nuevos']}  "
          f"versionadas={stats_veh['versionados_por_cambio']}  "
          f"sin_cambios={stats_veh['sin_cambios']}")

    # 3. SCD2 — especificaciones_tecnicas
    print("\n[3/6] SCD2 especificaciones_tecnicas…")
    df_spec_nuevo = build_especificaciones(df_bronze_clean)
    df_spec_actual = safe_read(paths["especificaciones_tecnicas"])
    df_spec_final, stats_spec = scd2_merge(
        df_spec_actual, df_spec_nuevo, pk_col="matricula",
        hash_cols=ESPECIFICACIONES_HASH_COLS, scraped_at=scraped_at,
    )
    print(f"  insertadas={stats_spec['insertados_nuevos']}  "
          f"versionadas={stats_spec['versionados_por_cambio']}  "
          f"sin_cambios={stats_spec['sin_cambios']}")

    # 4. Append-only — oferta_comercial + oferta_textos
    print("\n[4/6] Append-only oferta_comercial + oferta_textos…")
    df_oc_nuevo = build_oferta_comercial(df_bronze_clean, scraped_at)
    df_ot_nuevo = build_oferta_textos(df_bronze_clean, scraped_at)

    df_oc_actual = read_all_events(paths["oferta_comercial_dir"], OFERTA_COMERCIAL_COLS)
    df_ot_actual = read_all_events(paths["oferta_textos_dir"],    OFERTA_TEXTOS_COLS)

    _, stats_oc = append_eventos(df_oc_actual, df_oc_nuevo, pk_cols=["matricula", "scraped_at"])
    _, stats_ot = append_eventos(df_ot_actual, df_ot_nuevo, pk_cols=["matricula", "scraped_at"])
    print(f"  oferta_comercial: añadidas={stats_oc['añadidas']}  duplicadas_descartadas={stats_oc['duplicadas_descartadas']}")
    print(f"  oferta_textos:    añadidas={stats_ot['añadidas']}  duplicadas_descartadas={stats_ot['duplicadas_descartadas']}")

    # 5. Lifecycle  (df_lc_actual ya leído en el guardrail)
    print("\n[5/6] Lifecycle…")
    df_lc_final, stats_lc = update_lifecycle(df_lc_actual, df_bronze_clean["matricula"], scraped_at)
    print(f"  insertadas={stats_lc['insertadas']}  actualizadas={stats_lc['actualizadas']}  "
          f"desactivadas={stats_lc['desactivadas']}  total_acumulado={stats_lc['total']}")

    # 6. Escritura
    print("\n[6/6] Escritura…")
    if dry_run:
        print("  [DRY RUN] No se escribe nada.")
    else:
        write_parquet(df_veh_final,  paths["vehiculo"])
        print(f"  OK  {paths['vehiculo']}")
        write_parquet(df_spec_final, paths["especificaciones_tecnicas"])
        print(f"  OK  {paths['especificaciones_tecnicas']}")

        # media: parquet vacío con schema si no existe
        if safe_read(paths["media"]) is None:
            df_media_empty = pd.DataFrame(columns=[
                "matricula", "image_url", "orden",
                "valido_desde", "valido_hasta", "is_current", "row_hash",
            ])
            write_parquet(df_media_empty, paths["media"])
            print(f"  OK  {paths['media']} (vacío, placeholder)")

        # oferta_*: solo escribir los del scraping actual, particionados
        if stats_oc["añadidas"] > 0:
            uri_oc = event_partition_uri(paths["oferta_comercial_dir"], "oferta_comercial", scraped_at)
            write_parquet(df_oc_nuevo, uri_oc)
            print(f"  OK  {uri_oc}")
        else:
            print(f"  SKIP oferta_comercial (todas duplicadas)")

        if stats_ot["añadidas"] > 0:
            uri_ot = event_partition_uri(paths["oferta_textos_dir"], "oferta_textos", scraped_at)
            write_parquet(df_ot_nuevo, uri_ot)
            print(f"  OK  {uri_ot}")
        else:
            print(f"  SKIP oferta_textos (todas duplicadas)")

        write_parquet(df_lc_final, paths["vehiculo_lifecycle"])
        print(f"  OK  {paths['vehiculo_lifecycle']}")

    print("\n── Resumen ──")
    print(f"  vehiculo:                   {stats_veh}")
    print(f"  especificaciones_tecnicas:  {stats_spec}")
    print(f"  oferta_comercial:           {stats_oc}")
    print(f"  oferta_textos:              {stats_ot}")
    print(f"  vehiculo_lifecycle:         {stats_lc}")

    return {
        "skipped":     False,
        "scraped_at":  scraped_at.isoformat(),
        "n_bronze_clean": len(df_bronze_clean),
        "stats": {
            "vehiculo":                  stats_veh,
            "especificaciones_tecnicas": stats_spec,
            "oferta_comercial":          stats_oc,
            "oferta_textos":             stats_ot,
            "vehiculo_lifecycle":        stats_lc,
        },
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input",      required=True, help="URI bronze (s3://… o ruta local)")
    p.add_argument("--silver-dir", default=str(DEFAULT_SILVER_DIR),
                   help="Carpeta/prefijo del silver (default: data/silver)")
    p.add_argument("--dry-run",    action="store_true")
    p.add_argument("--min-filas-abs",   type=int,   default=2000,
                   help="Guardrail: mínimo absoluto de filas limpias para promocionar (default 2000)")
    p.add_argument("--min-filas-ratio", type=float, default=0.5,
                   help="Guardrail: fracción mínima de activos previos que debe ver el scrape (default 0.5)")
    args = p.parse_args()

    if not is_s3(args.input) and not Path(args.input).exists():
        print(f"ERROR: input {args.input} no existe", file=sys.stderr)
        return 2

    result = process(args.input, args.silver_dir, dry_run=args.dry_run,
                     min_filas_abs=args.min_filas_abs, min_filas_ratio=args.min_filas_ratio)
    if result.get("skipped"):
        print("\n[guardrail] promoción omitida — ver mensaje arriba.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
