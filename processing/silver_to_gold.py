"""
silver_to_gold.py — Pipeline silver → gold.

Lee las 6 tablas del silver 2.0.0 y produce 4 tablas gold, cada una pensada
para un patrón de acceso concreto:

  1. gold_catalogo_estructurado  — denormalizada, 1 fila por coche activo.
                                   Consumidor: agente Buscador (SQL via Athena).
  2. gold_ficha_vehiculo         — 1 fila por coche activo con `documento_texto`
                                   narrado en español + `documento_meta` JSON.
                                   Consumidor: vector store FAISS (RAG) +
                                   agente Recomendador.
  3. gold_metricas_mercado       — 1 fila con agregados globales (precio_min,
                                   precio_max, pct_financiados, etc.).
                                   Consumidor: agente Conversador (contexto
                                   rápido sin invocar pipeline pesado).
  4. gold_taxonomia              — valores únicos de categóricas con conteos.
                                   Consumidor: agente Interpretador (valida
                                   filtros del usuario).

Filosofía:
  - Sólo coches con `vehiculo_lifecycle.activo = true`.
  - **Filtro de negocio**: solo `fabricante IN ('SEAT', 'CUPRA')`, las marcas que
    cubre el partner del TFM (SEAT Code). El stock asociado de Volkswagen, Audi,
    Skoda y demás que el scraper recoge incidentalmente se descarta en gold.
  - "Última oferta" = la que tiene scraped_at máximo para cada matrícula.
  - Idempotente: gold se reescribe entero en cada ejecución (no es SCD ni log).

Uso:
    python -m processing.silver_to_gold
    python -m processing.silver_to_gold --silver-dir s3://tfm-seatcode-silver/dasweltauto/seat \\
                                        --gold-dir   s3://tfm-seatcode-gold/dasweltauto/seat
    python -m processing.silver_to_gold --dry-run
"""

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L78   def   silver_path()
#   L85   def   read_last_offer_per_matricula()  — Lee todos los parquets de oferta_comercial y devuelve la últim
#   L98   def   read_last_text_per_matricula()  — Idem para oferta_textos.
#   L110  def   read_current_scd2()
#   L141  def   build_catalogo_estructurado()  — Inner join de las cuatro tablas + filtro de negocio (solo MARC
#   L173  def   _fmt_eur()
#   L179  def   _fmt_km()
#   L185  def   _fmt_pct()
#   L191  def   narrate()  — Genera un texto narrado en español para una fila del catálogo.
#   L299  def   _meta_dict()  — Diccionario con campos canónicos para que el Recomendador y el
#   L348  def   build_ficha_vehiculo()  — Genera el documento_texto narrado y el documento_meta (JSON se
#   L365  def   build_metricas_mercado()  — Una sola fila con métricas agregadas del mercado actual.
#   L402  def   build_taxonomia()  — Para cada categoría relevante, lista los valores presentes con
#   L418  def   gold_path()
#   L425  def   process()
#   L493  def   main()
# ╚═══ fin del índice ═══

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

# Permite ejecutar como script suelto además de como módulo
_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from processing.normalizers import (
    REGION,
    is_s3,
    list_event_parquets,
    read_parquet,
    write_parquet,
)

GOLD_SCHEMA_VERSION = "1.0.0"

# ── Filtro de negocio ─────────────────────────────────────────────────
# El TFM se realiza en colaboración con SEAT Code (Centro de Excelencia
# Digital de SEAT y CUPRA). CUPRA nació como submarca de SEAT y comparte
# plataformas y financiación; ambas marcas pertenecen al mismo grupo y
# están bajo la responsabilidad operativa del partner del proyecto. Por
# eso gold conserva ambas y descarta el resto del stock asociado
# (Volkswagen, Audi, Skoda y otros que el scraper recoge incidentalmente).
MARCAS_INCLUIDAS = ("SEAT", "CUPRA")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SILVER_DIR = str(ROOT / "data" / "silver")
DEFAULT_GOLD_DIR   = str(ROOT / "data" / "gold")


# ─────────────────────────────────────────────────────────────────────
# Lectura de las tablas silver
# ─────────────────────────────────────────────────────────────────────

def silver_path(silver_dir: str, *parts: str) -> str:
    base = silver_dir.rstrip("/")
    if is_s3(silver_dir):
        return "/".join([base, *parts])
    return str(Path(base, *parts))


def read_last_offer_per_matricula(silver_dir: str) -> pd.DataFrame:
    """Lee todos los parquets de oferta_comercial y devuelve la última oferta
    (scraped_at máximo) por matrícula."""
    oc_dir = silver_path(silver_dir, "oferta_comercial")
    parquets = list_event_parquets(oc_dir)
    if not parquets:
        return pd.DataFrame()
    dfs = [read_parquet(p) for p in parquets]
    df = pd.concat(dfs, ignore_index=True)
    df = df.sort_values("scraped_at").drop_duplicates("matricula", keep="last")
    return df.reset_index(drop=True)


def read_last_text_per_matricula(silver_dir: str) -> pd.DataFrame:
    """Idem para oferta_textos."""
    ot_dir = silver_path(silver_dir, "oferta_textos")
    parquets = list_event_parquets(ot_dir)
    if not parquets:
        return pd.DataFrame()
    dfs = [read_parquet(p) for p in parquets]
    df = pd.concat(dfs, ignore_index=True)
    df = df.sort_values("scraped_at").drop_duplicates("matricula", keep="last")
    return df.reset_index(drop=True)


def read_current_scd2(silver_dir: str, table: str) -> pd.DataFrame:
    df = read_parquet(silver_path(silver_dir, f"{table}.parquet"))
    return df[df["is_current"]].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────
# Tabla 1 — gold_catalogo_estructurado (1 fila por coche activo)
# ─────────────────────────────────────────────────────────────────────

CATALOGO_COLS = [
    # Identidad
    "matricula", "fabricante", "carline", "modelo", "descripcion",
    "linea_equipamiento", "tipo_vehiculo", "tipo_carroceria", "color",
    "num_puertas", "num_asientos",
    "anio_modelo", "anio_produccion", "fecha_matricula", "propietarios",
    "url",
    # Especificaciones técnicas
    "combustible", "transmision_tipo", "marchas",
    "potencia_kw", "potencia_cv", "cilindrada_cc",
    "eficiencia", "consumo_l100km", "co2_g_km",
    # Última oferta
    "km", "precio_eur",
    "tin_porcentaje", "tae_porcentaje", "plazo_meses",
    "cuota_mensual_eur", "cuota_final_eur", "entrada_inicial_eur",
    "concesionario", "ciudad", "cp",
    "scraped_at",  # cuándo se vio la última oferta
    # Lifecycle
    "primer_visto", "ultimo_visto", "num_apariciones", "dias_en_venta",
]


def build_catalogo_estructurado(
    veh:        pd.DataFrame,
    spec:       pd.DataFrame,
    life_activo: pd.DataFrame,
    oc_latest:  pd.DataFrame,
) -> pd.DataFrame:
    """Inner join de las cuatro tablas + filtro de negocio (solo MARCAS_INCLUIDAS)."""
    df = (
        life_activo[["matricula", "primer_visto", "ultimo_visto",
                     "num_apariciones", "dias_en_venta"]]
        .merge(veh.drop(columns=["valido_desde", "valido_hasta", "is_current", "row_hash"]),
               on="matricula", how="inner")
        .merge(spec.drop(columns=["valido_desde", "valido_hasta", "is_current", "row_hash"]),
               on="matricula", how="inner")
        .merge(oc_latest, on="matricula", how="inner")
    )
    # Filtro de negocio: solo SEAT + CUPRA. Ver constante MARCAS_INCLUIDAS arriba.
    n_pre_filter = len(df)
    df = df[df["fabricante"].isin(MARCAS_INCLUIDAS)].reset_index(drop=True)
    n_descartadas = n_pre_filter - len(df)
    if n_descartadas > 0:
        print(f"  Filtro marcas: descartadas {n_descartadas} filas fuera de {MARCAS_INCLUIDAS}")

    # Reordenar y devolver solo las cols del schema
    df = df[CATALOGO_COLS]
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────
# Tabla 2 — gold_ficha_vehiculo (1 fila por coche activo, narrado para RAG)
# ─────────────────────────────────────────────────────────────────────

def _fmt_eur(v: Any) -> str | None:
    if pd.isna(v):
        return None
    return f"{int(v):,}".replace(",", ".") + " €"


def _fmt_km(v: Any) -> str | None:
    if pd.isna(v):
        return None
    return f"{int(v):,}".replace(",", ".") + " km"


def _fmt_pct(v: Any) -> str | None:
    if pd.isna(v):
        return None
    return f"{float(v):.2f}%".replace(".", ",")


def narrate(row: pd.Series) -> str:
    """Genera un texto narrado en español para una fila del catálogo.

    El texto se diseña para alimentar el vector store FAISS (capa 4) y para
    que el agente Recomendador pueda citarlo en respuestas naturales.
    """
    partes: list[str] = []

    # 1. Identificación básica
    nombre = " ".join(filter(None, [
        row.get("modelo") or row.get("carline") or row.get("fabricante"),
    ])).strip()
    anio = row.get("anio_modelo")
    matr = row.get("matricula")
    cabecera = f"{nombre} del año {int(anio)}" if pd.notna(anio) else nombre
    if matr:
        cabecera += f" (matrícula {matr})"
    partes.append(cabecera + ".")

    # 2. Carrocería
    if pd.notna(row.get("tipo_carroceria")):
        partes.append(f"Carrocería: {row['tipo_carroceria']}.")

    # 3. Motor: combustible + potencia + transmisión
    motor_partes: list[str] = []
    if pd.notna(row.get("combustible")):
        motor_partes.append(row["combustible"].lower())
    if pd.notna(row.get("potencia_cv")):
        motor_partes.append(f"{int(row['potencia_cv'])} CV")
    if pd.notna(row.get("transmision_tipo")):
        marchas = f" de {int(row['marchas'])} marchas" if pd.notna(row.get("marchas")) else ""
        motor_partes.append(f"cambio {row['transmision_tipo']}{marchas}")
    if motor_partes:
        partes.append("Motor " + ", ".join(motor_partes) + ".")

    # 3. Estado de uso
    estado_partes: list[str] = []
    if pd.notna(row.get("km")):
        estado_partes.append(_fmt_km(row["km"]))
    if pd.notna(row.get("propietarios")):
        n = int(row["propietarios"])
        estado_partes.append(f"{n} propietario{'s' if n != 1 else ''} anterior{'es' if n != 1 else ''}")
    if pd.notna(row.get("fecha_matricula")):
        estado_partes.append(f"matriculado en {pd.Timestamp(row['fecha_matricula']).strftime('%m/%Y')}")
    if estado_partes:
        partes.append("Estado: " + ", ".join(estado_partes) + ".")

    # 4. Color y equipamiento
    if pd.notna(row.get("color")):
        partes.append(f"Color {row['color'].lower()}.")
    if pd.notna(row.get("linea_equipamiento")):
        partes.append(f"Línea de equipamiento {row['linea_equipamiento']}.")

    # 5. Ubicación
    if pd.notna(row.get("ciudad")):
        loc = f"Disponible en {row['ciudad']}"
        if pd.notna(row.get("concesionario")):
            loc += f" (concesionario {row['concesionario']})"
        partes.append(loc + ".")

    # 6. Precio + financiación
    if pd.notna(row.get("precio_eur")):
        precio_str = f"Precio al contado: {_fmt_eur(row['precio_eur'])}"
        partes.append(precio_str + ".")
    if pd.notna(row.get("cuota_mensual_eur")) and pd.notna(row.get("plazo_meses")):
        fin = (f"Opción de financiación a {int(row['plazo_meses'])} meses "
               f"con cuota mensual de {_fmt_eur(row['cuota_mensual_eur'])}")
        extras: list[str] = []
        if pd.notna(row.get("tin_porcentaje")):
            extras.append(f"TIN {_fmt_pct(row['tin_porcentaje'])}")
        if pd.notna(row.get("tae_porcentaje")):
            extras.append(f"TAE {_fmt_pct(row['tae_porcentaje'])}")
        if pd.notna(row.get("entrada_inicial_eur")):
            entrada = row["entrada_inicial_eur"]
            if entrada == 0:
                extras.append("sin entrada inicial")
            else:
                extras.append(f"entrada {_fmt_eur(entrada)}")
        if pd.notna(row.get("cuota_final_eur")):
            extras.append(f"cuota final opcional {_fmt_eur(row['cuota_final_eur'])}")
        if extras:
            fin += " (" + ", ".join(extras) + ")"
        partes.append(fin + ".")

    # 7. Antigüedad del anuncio
    if pd.notna(row.get("dias_en_venta")):
        d = int(row["dias_en_venta"])
        if d == 0:
            partes.append("Recién publicado.")
        elif d == 1:
            partes.append("Publicado hace 1 día.")
        else:
            partes.append(f"Lleva {d} días en venta.")

    # 8. Eficiencia / consumo
    eficiencia_partes: list[str] = []
    if pd.notna(row.get("consumo_l100km")):
        eficiencia_partes.append(f"consumo medio {row['consumo_l100km']:.1f} l/100km")
    if pd.notna(row.get("co2_g_km")):
        eficiencia_partes.append(f"emisiones {row['co2_g_km']:.0f} g/km de CO₂")
    if pd.notna(row.get("eficiencia")):
        eficiencia_partes.append(f"etiqueta DGT {row['eficiencia']}")
    if eficiencia_partes:
        partes.append("Datos de eficiencia: " + ", ".join(eficiencia_partes) + ".")

    return " ".join(partes)


def _meta_dict(row: pd.Series) -> dict[str, Any]:
    """Diccionario con campos canónicos para que el Recomendador y el
    Validador puedan citar datos exactos sin re-consultar el catálogo."""
    def _maybe(key: str) -> Any:
        v = row.get(key)
        if pd.isna(v):
            return None
        if hasattr(v, "isoformat"):
            return v.isoformat()
        if isinstance(v, (pd.Timestamp,)):
            return v.isoformat()
        # numpy → python
        if hasattr(v, "item"):
            try:
                return v.item()
            except (ValueError, TypeError):
                return v
        return v

    return {
        "matricula":          _maybe("matricula"),
        "fabricante":         _maybe("fabricante"),
        "modelo":             _maybe("modelo"),
        "anio_modelo":        _maybe("anio_modelo"),
        "combustible":        _maybe("combustible"),
        "tipo_carroceria":    _maybe("tipo_carroceria"),
        "color":              _maybe("color"),
        "km":                 _maybe("km"),
        "precio_eur":         _maybe("precio_eur"),
        "potencia_cv":        _maybe("potencia_cv"),
        "tin_porcentaje":     _maybe("tin_porcentaje"),
        "tae_porcentaje":     _maybe("tae_porcentaje"),
        "plazo_meses":        _maybe("plazo_meses"),
        "cuota_mensual_eur":  _maybe("cuota_mensual_eur"),
        "entrada_inicial_eur":_maybe("entrada_inicial_eur"),
        "ciudad":             _maybe("ciudad"),
        "concesionario":      _maybe("concesionario"),
        "dias_en_venta":      _maybe("dias_en_venta"),
        "scraped_at":         _maybe("scraped_at"),
        "url":                _maybe("url"),
    }


FICHA_COLS = [
    "matricula", "documento_texto", "documento_meta",
    "url", "dias_en_venta", "ultimo_visto",
]


def build_ficha_vehiculo(catalogo: pd.DataFrame) -> pd.DataFrame:
    """Genera el documento_texto narrado y el documento_meta (JSON serializado)
    para cada coche del catálogo."""
    out = pd.DataFrame()
    out["matricula"]       = catalogo["matricula"]
    out["documento_texto"] = catalogo.apply(narrate, axis=1)
    out["documento_meta"]  = catalogo.apply(lambda r: json.dumps(_meta_dict(r), ensure_ascii=False), axis=1)
    out["url"]             = catalogo["url"]
    out["dias_en_venta"]   = catalogo["dias_en_venta"]
    out["ultimo_visto"]    = catalogo["ultimo_visto"]
    return out[FICHA_COLS].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────
# Tabla 3 — gold_metricas_mercado (1 fila con agregados globales)
# ─────────────────────────────────────────────────────────────────────

def build_metricas_mercado(catalogo: pd.DataFrame, lifecycle: pd.DataFrame) -> pd.DataFrame:
    """Una sola fila con métricas agregadas del mercado actual."""
    activos = catalogo  # ya está filtrado a activos
    n = len(activos)

    metricas = {
        "total_coches_activos":           n,
        "total_coches_historicos":        int(len(lifecycle)),
        "total_desaparecidos":            int((~lifecycle["activo"]).sum()),
        "precio_min_eur":                 int(activos["precio_eur"].min()) if n else None,
        "precio_max_eur":                 int(activos["precio_eur"].max()) if n else None,
        "precio_mediana_eur":             int(activos["precio_eur"].median()) if n else None,
        "precio_medio_eur":               int(activos["precio_eur"].mean()) if n else None,
        "km_mediana":                     int(activos["km"].median()) if n else None,
        "anio_modelo_min":                int(activos["anio_modelo"].min()) if n else None,
        "anio_modelo_max":                int(activos["anio_modelo"].max()) if n else None,
        "pct_con_financiacion":           round(100 * activos["tin_porcentaje"].notna().mean(), 1) if n else None,
        "pct_sin_entrada":                round(100 * (activos["entrada_inicial_eur"] == 0).mean(), 1) if n else None,
        "dias_en_venta_mediana":          int(activos["dias_en_venta"].median()) if n else None,
        "gold_schema_version":            GOLD_SCHEMA_VERSION,
        "generado_en":                    pd.Timestamp.now(tz="UTC").isoformat(),
    }
    return pd.DataFrame([metricas])


# ─────────────────────────────────────────────────────────────────────
# Tabla 4 — gold_taxonomia (valores únicos de categóricas con conteos)
# ─────────────────────────────────────────────────────────────────────

TAXONOMIA_CATEGORIAS = [
    "fabricante", "modelo", "carline",
    "combustible", "transmision_tipo", "tipo_carroceria",
    "color", "ciudad", "concesionario",
    "linea_equipamiento", "eficiencia",
]


def build_taxonomia(catalogo: pd.DataFrame) -> pd.DataFrame:
    """Para cada categoría relevante, lista los valores presentes con sus conteos."""
    filas: list[dict[str, Any]] = []
    for cat in TAXONOMIA_CATEGORIAS:
        if cat not in catalogo.columns:
            continue
        vc = catalogo[cat].dropna().value_counts()
        for valor, conteo in vc.items():
            filas.append({"categoria": cat, "valor": str(valor), "conteo": int(conteo)})
    return pd.DataFrame(filas)


# ─────────────────────────────────────────────────────────────────────
# Orquestación
# ─────────────────────────────────────────────────────────────────────

def gold_path(gold_dir: str, table: str) -> str:
    base = gold_dir.rstrip("/")
    if is_s3(gold_dir):
        return f"{base}/{table}.parquet"
    return str(Path(base, f"{table}.parquet"))


def process(silver_dir: str, gold_dir: str, dry_run: bool = False) -> dict[str, Any]:
    print(f"\n=== silver → gold v{GOLD_SCHEMA_VERSION} ===")
    print(f"Silver: {silver_dir}")
    print(f"Gold:   {gold_dir}")
    print(f"DryRun: {dry_run}\n")

    print("[1/6] Leyendo silver…")
    veh        = read_current_scd2(silver_dir, "vehiculo")
    spec       = read_current_scd2(silver_dir, "especificaciones_tecnicas")
    lifecycle  = read_parquet(silver_path(silver_dir, "vehiculo_lifecycle.parquet"))
    life_activo = lifecycle[lifecycle["activo"]].reset_index(drop=True)
    print(f"  vehiculo current:           {len(veh)} filas")
    print(f"  especificaciones current:   {len(spec)} filas")
    print(f"  lifecycle (todos):          {len(lifecycle)} filas")
    print(f"  lifecycle activos:          {len(life_activo)} filas")

    print("\n[2/6] Leyendo última oferta y último texto por matrícula…")
    oc_latest = read_last_offer_per_matricula(silver_dir)
    ot_latest = read_last_text_per_matricula(silver_dir)
    print(f"  oferta_comercial última:    {len(oc_latest)} matrículas")
    print(f"  oferta_textos última:       {len(ot_latest)} matrículas")

    print("\n[3/6] Construyendo gold_catalogo_estructurado…")
    catalogo = build_catalogo_estructurado(veh, spec, life_activo, oc_latest)
    print(f"  {len(catalogo)} filas × {len(catalogo.columns)} columnas")

    print("\n[4/6] Construyendo gold_ficha_vehiculo (narrado para RAG)…")
    fichas = build_ficha_vehiculo(catalogo)
    print(f"  {len(fichas)} filas")
    if len(fichas):
        muestra = fichas["documento_texto"].iloc[0]
        print(f"  muestra texto[0] ({len(muestra)} chars):")
        print(f"    {muestra[:250]}…")

    print("\n[5/6] Construyendo gold_metricas_mercado…")
    metricas = build_metricas_mercado(catalogo, lifecycle)
    for col in metricas.columns:
        print(f"  {col:30s}: {metricas[col].iloc[0]}")

    print("\n[6/6] Construyendo gold_taxonomia…")
    taxonomia = build_taxonomia(catalogo)
    print(f"  {len(taxonomia)} valores únicos en {taxonomia['categoria'].nunique()} categorías")
    print("  conteo por categoría:")
    for cat, sub in taxonomia.groupby("categoria"):
        print(f"    {cat:22s}: {len(sub)} valores distintos")

    if dry_run:
        print("\n[DRY RUN] No se escribe nada.\n")
        return {"dry_run": True, "n_catalogo": len(catalogo), "n_taxonomia": len(taxonomia)}

    print("\nEscribiendo gold…")
    write_parquet(catalogo,  gold_path(gold_dir, "gold_catalogo_estructurado"))
    print(f"  OK  gold_catalogo_estructurado.parquet")
    write_parquet(fichas,    gold_path(gold_dir, "gold_ficha_vehiculo"))
    print(f"  OK  gold_ficha_vehiculo.parquet")
    write_parquet(metricas,  gold_path(gold_dir, "gold_metricas_mercado"))
    print(f"  OK  gold_metricas_mercado.parquet")
    write_parquet(taxonomia, gold_path(gold_dir, "gold_taxonomia"))
    print(f"  OK  gold_taxonomia.parquet")

    return {
        "dry_run":      False,
        "n_catalogo":   len(catalogo),
        "n_fichas":     len(fichas),
        "n_taxonomia":  len(taxonomia),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--silver-dir", default=DEFAULT_SILVER_DIR)
    p.add_argument("--gold-dir",   default=DEFAULT_GOLD_DIR)
    p.add_argument("--dry-run",    action="store_true")
    args = p.parse_args()

    process(args.silver_dir, args.gold_dir, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
