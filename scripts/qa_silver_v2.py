"""
qa_silver_v2.py — Suite completa de QA sobre el silver 2.0.0.

Se ejecuta tras `bronze_to_silver_v2.py` para garantizar que el silver es
publicable. Combina dos familias de validaciones:

  A) INVARIANTES DEL SCHEMA — propiedades estructurales del modelo SCD2
     (heredadas del schema 2.0.0):
       1. SCD2: exactamente 1 is_current=True por matrícula.
       2. SCD2: versiones cerradas tienen valido_hasta no nulo.
       3. SCD2: versiones vigentes tienen valido_hasta NULL.
       4. Lifecycle: 1 fila por matrícula, fechas coherentes.
       5. Append-only: PK (matricula, scraped_at) única.
       6. Integridad referencial: matriculas en oferta_* ⊆ lifecycle.

  B) CALIDAD DE DATOS — herencia del antiguo qa_silver.py, adaptada a las
     6 tablas:
       1. Casos límite por motorización (EVs sin cilindrada, etc.).
       2. Sanity stats (precio/km/año/potencia/financiación en rangos sensatos).
       3. Integridad de columnas obligatorias (no NaN donde no debe haberlo).
       4. Spot-check bronze ↔ silver lado a lado en 3 coches.
       5. Validación regex de financiación (raw → estructurado).
       6. Distribución de NaN por tabla.

Uso:
    python scripts/qa_silver_v2.py
    python scripts/qa_silver_v2.py --silver-dir D:\\TFM\\TFM\\data\\silver

Salida: 0 si todo pasa, 1 si hay fallos.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SILVER = ROOT / "data" / "silver"
DEFAULT_BRONZE_DIR = ROOT / "data" / "raw" / "historico"

# ─────────────────────────────────────────────────────────────────────
# Utilidades de pretty-print y conteo
# ─────────────────────────────────────────────────────────────────────

_OK = 0
_KO = 0


def section(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def check(label: str, condition: bool, detail: str = "") -> None:
    global _OK, _KO
    if condition:
        _OK += 1
        print(f"  ✓ {label}")
    else:
        _KO += 1
        msg = f"  ✗ {label}"
        if detail:
            msg += f"  ({detail})"
        print(msg)


# ─────────────────────────────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────────────────────────────

def load_silver(silver_dir: Path) -> dict[str, pd.DataFrame]:
    veh   = pd.read_parquet(silver_dir / "vehiculo.parquet")
    spec  = pd.read_parquet(silver_dir / "especificaciones_tecnicas.parquet")
    media = pd.read_parquet(silver_dir / "media.parquet")
    life  = pd.read_parquet(silver_dir / "vehiculo_lifecycle.parquet")
    oc_parquets = sorted((silver_dir / "oferta_comercial").rglob("*.parquet"))
    ot_parquets = sorted((silver_dir / "oferta_textos").rglob("*.parquet"))
    oc = pd.concat([pd.read_parquet(p) for p in oc_parquets], ignore_index=True) if oc_parquets else pd.DataFrame()
    ot = pd.concat([pd.read_parquet(p) for p in ot_parquets], ignore_index=True) if ot_parquets else pd.DataFrame()
    return {"vehiculo": veh, "especificaciones": spec, "media": media,
            "lifecycle": life, "oferta_comercial": oc, "oferta_textos": ot}


def load_latest_bronze(bronze_dir: Path) -> tuple[pd.DataFrame, str]:
    """Devuelve el parquet bronze más reciente (por nombre, que incluye timestamp)."""
    parquets = sorted(bronze_dir.glob("*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No hay parquets bronze en {bronze_dir}")
    latest = parquets[-1]
    return pd.read_parquet(latest), latest.name


# ─────────────────────────────────────────────────────────────────────
# A) INVARIANTES DEL SCHEMA
# ─────────────────────────────────────────────────────────────────────

def check_invariantes_scd2(tablas: dict[str, pd.DataFrame]) -> None:
    section("A.1 Invariantes SCD Type 2")

    for nombre in ["vehiculo", "especificaciones"]:
        df = tablas[nombre]
        current_per_pk = df[df["is_current"]].groupby("matricula").size()
        check(
            f"{nombre}: exactamente 1 is_current=True por matrícula",
            (current_per_pk == 1).all(),
            f"matriculas con !=1 current: {(current_per_pk != 1).sum()}",
        )
        cerradas = df[~df["is_current"]]
        check(
            f"{nombre}: versiones cerradas tienen valido_hasta no nulo",
            cerradas["valido_hasta"].notna().all(),
            f"nulos: {cerradas['valido_hasta'].isna().sum()}",
        )
        current = df[df["is_current"]]
        check(
            f"{nombre}: versiones vigentes tienen valido_hasta NULL",
            current["valido_hasta"].isna().all(),
            f"no nulos: {current['valido_hasta'].notna().sum()}",
        )
        check(
            f"{nombre}: row_hash no nulo en ninguna versión",
            df["row_hash"].notna().all(),
        )


def check_invariantes_lifecycle(tablas: dict[str, pd.DataFrame]) -> None:
    section("A.2 Invariantes Lifecycle")
    life = tablas["lifecycle"]
    veh  = tablas["vehiculo"]
    check("lifecycle: matrícula es PK única", life["matricula"].is_unique)
    check(
        "lifecycle ⊇ vehiculo.matriculas",
        set(veh["matricula"]).issubset(set(life["matricula"])),
        f"faltan: {len(set(veh['matricula']) - set(life['matricula']))}",
    )
    check(
        "lifecycle.activos tienen fecha_desaparicion NULL",
        life[life["activo"]]["fecha_desaparicion"].isna().all(),
    )
    check(
        "lifecycle.inactivos tienen fecha_desaparicion no nula",
        life[~life["activo"]]["fecha_desaparicion"].notna().all(),
    )
    check("lifecycle.ultimo_visto >= primer_visto", (life["ultimo_visto"] >= life["primer_visto"]).all())
    check("lifecycle.dias_en_venta >= 0", (life["dias_en_venta"] >= 0).all())


def check_invariantes_append(tablas: dict[str, pd.DataFrame]) -> None:
    section("A.3 Invariantes append-only")
    for nombre in ["oferta_comercial", "oferta_textos"]:
        df = tablas[nombre]
        check(
            f"{nombre}: PK (matricula, scraped_at) única",
            not df.duplicated(subset=["matricula", "scraped_at"]).any(),
            f"duplicados: {df.duplicated(subset=['matricula', 'scraped_at']).sum()}",
        )
        check(
            f"{nombre}.matricula ⊆ lifecycle.matricula",
            set(df["matricula"]).issubset(set(tablas["lifecycle"]["matricula"])),
        )

    oc = tablas["oferta_comercial"]
    ot = tablas["oferta_textos"]
    check(
        "oferta_comercial y oferta_textos tienen el mismo nº de (matricula, scraped_at)",
        len(oc) == len(ot),
        f"oc={len(oc)} vs ot={len(ot)}",
    )


# ─────────────────────────────────────────────────────────────────────
# B) CALIDAD DE DATOS
# ─────────────────────────────────────────────────────────────────────

def check_motorizacion(tablas: dict[str, pd.DataFrame]) -> None:
    section("B.1 Casos límite por motorización (versión current)")
    spec_current = tablas["especificaciones"][tablas["especificaciones"]["is_current"]]
    print("  % de no-NaN por combustible (cilindrada, consumo, co2, potencia):\n")
    for combustible in ["Eléctrico", "Híbrido", "Híbrido enchufable",
                        "Gasolina", "Diésel", "GNC"]:
        df_sub = spec_current[spec_current["combustible"] == combustible]
        if len(df_sub) == 0:
            continue
        n = len(df_sub)
        line = f"  {combustible:20s} (n={n:4d}):"
        for col in ["cilindrada_cc", "consumo_l100km", "co2_g_km", "potencia_kw"]:
            cnt = df_sub[col].notna().sum()
            pct = 100 * cnt / n
            line += f"  {col[:10]}={pct:5.1f}%"
        print(line)

    # Heurística defendible: los EVs no deberían tener cilindrada.
    ev = spec_current[spec_current["combustible"] == "Eléctrico"]
    if len(ev) > 0:
        ev_con_cilindrada = ev["cilindrada_cc"].notna().sum()
        check(
            "EVs sin cilindrada (esperado >=95% sin)",
            ev_con_cilindrada / len(ev) <= 0.05,
            f"{ev_con_cilindrada}/{len(ev)} EVs reportan cilindrada",
        )


def check_sanity_stats(tablas: dict[str, pd.DataFrame]) -> None:
    section("B.2 Sanity stats (rangos sensatos)")
    veh = tablas["vehiculo"][tablas["vehiculo"]["is_current"]]
    spec = tablas["especificaciones"][tablas["especificaciones"]["is_current"]]
    oc = tablas["oferta_comercial"]
    current_year = datetime.now().year

    check("oferta_comercial.precio_eur en [1.000, 200.000]",
          oc["precio_eur"].between(1000, 200000).all(),
          f"fuera de rango: {(~oc['precio_eur'].between(1000, 200000)).sum()}")
    check("oferta_comercial.km en [0, 500.000]",
          oc["km"].between(0, 500_000).all(),
          f"fuera de rango: {(~oc['km'].between(0, 500_000)).sum()}")
    check(f"vehiculo.anio_modelo en [2000, {current_year + 1}]",
          veh["anio_modelo"].dropna().between(2000, current_year + 1).all(),
          f"fuera de rango: {(~veh['anio_modelo'].dropna().between(2000, current_year + 1)).sum()}")
    check("especificaciones.potencia_cv en [40, 700]",
          spec["potencia_cv"].dropna().between(40, 700).all(),
          f"fuera de rango: {(~spec['potencia_cv'].dropna().between(40, 700)).sum()}")

    # Financiación: comprobar los valores que sí tienen TIN
    oc_fin = oc[oc["tin_porcentaje"].notna()]
    check(f"oferta_comercial.tin_porcentaje en [0, 20] (n={len(oc_fin)})",
          oc_fin["tin_porcentaje"].between(0, 20).all(),
          f"fuera de rango: {(~oc_fin['tin_porcentaje'].between(0, 20)).sum()}")
    check("oferta_comercial.tae_porcentaje en [0, 25]",
          oc["tae_porcentaje"].dropna().between(0, 25).all(),
          f"fuera de rango: {(~oc['tae_porcentaje'].dropna().between(0, 25)).sum()}")

    print("\n  Estadísticos descriptivos (versión current / append-only):")
    summary = pd.DataFrame({
        "precio_eur":         oc["precio_eur"].describe(),
        "km":                 oc["km"].astype("float").describe(),
        "anio_modelo":        veh["anio_modelo"].astype("float").describe(),
        "potencia_cv":        spec["potencia_cv"].astype("float").describe(),
        "tin_porcentaje":     oc["tin_porcentaje"].describe(),
        "tae_porcentaje":     oc["tae_porcentaje"].describe(),
        "cuota_mensual_eur":  oc["cuota_mensual_eur"].describe(),
    }).round(2)
    print(summary.to_string())


def check_obligatorias_no_nan(tablas: dict[str, pd.DataFrame]) -> None:
    section("B.3 Integridad: columnas obligatorias sin NaN")
    veh_current = tablas["vehiculo"][tablas["vehiculo"]["is_current"]]
    oc = tablas["oferta_comercial"]
    ot = tablas["oferta_textos"]

    obligatorias = {
        "vehiculo (current)":     (veh_current, ["matricula", "fabricante", "modelo", "url"]),
        "oferta_comercial":       (oc,          ["matricula", "scraped_at", "km", "precio_eur"]),
        "oferta_textos":          (ot,          ["matricula", "scraped_at"]),
        "lifecycle":              (tablas["lifecycle"], ["matricula", "primer_visto", "ultimo_visto", "activo"]),
    }
    for tabla, (df, cols) in obligatorias.items():
        for col in cols:
            n_nan = int(df[col].isna().sum())
            check(f"{tabla}.{col}: 0 NaN", n_nan == 0, f"{n_nan} NaN")


def check_spotcheck_bronze_silver(
    tablas: dict[str, pd.DataFrame],
    df_bronze: pd.DataFrame,
    bronze_name: str,
) -> None:
    section(f"B.4 Spot-check bronze ↔ silver (3 coches) — bronze: {bronze_name}")
    df_bronze = df_bronze.copy()
    df_bronze["matricula"] = df_bronze["matricula"].astype(str).str.strip().str.upper()

    veh   = tablas["vehiculo"][tablas["vehiculo"]["is_current"]].set_index("matricula")
    spec  = tablas["especificaciones"][tablas["especificaciones"]["is_current"]].set_index("matricula")
    oc    = tablas["oferta_comercial"].sort_values("scraped_at").drop_duplicates("matricula", keep="last").set_index("matricula")
    life  = tablas["lifecycle"].set_index("matricula")

    common = veh.index.intersection(df_bronze.set_index("matricula").index)
    sample = list(common[:3])

    if not sample:
        check("3 matrículas comunes para spot-check", False, "no hay coincidencias")
        return

    df_b_idx = df_bronze.set_index("matricula")
    for m in sample:
        b = df_b_idx.loc[m]
        # Si hay duplicados en bronze tomamos el primero
        if isinstance(b, pd.DataFrame):
            b = b.iloc[0]
        v = veh.loc[m]
        s = spec.loc[m]
        o = oc.loc[m]
        l = life.loc[m]
        print(f"\n  --- Matrícula {m} ---")
        print(f"    fabricante:    bronze='{b['fabricante']}'  →  vehiculo='{v['fabricante']}'")
        print(f"    modelo:        bronze='{b['modelo']}'  →  vehiculo='{v['modelo']}'")
        print(f"    km:            bronze='{b['km']}'  →  oferta_comercial={o['km']}")
        print(f"    precio:        bronze='{b['precio_eur']}'  →  oferta_comercial={o['precio_eur']}")
        print(f"    potencia:      bronze='{b['potencia']}'  →  spec_kw={s['potencia_kw']} cv={s['potencia_cv']}")
        print(f"    transmision:   bronze='{b['transmision']}'  →  tipo={s['transmision_tipo']} marchas={s['marchas']}")
        print(f"    combustible:   bronze='{b['combustible']}'  →  spec='{s['combustible']}'")
        print(f"    cp:            bronze={b['cp']!r}  →  oferta={o['cp']!r}")
        print(f"    lifecycle:     primer={l['primer_visto'].date()}  ultimo={l['ultimo_visto'].date()}  "
              f"apariciones={l['num_apariciones']}  activo={l['activo']}")
    check("3 matrículas comunes para spot-check", True)


def check_regex_finance(tablas: dict[str, pd.DataFrame]) -> None:
    section("B.5 Validación regex de financiación (3 muestras)")
    oc = tablas["oferta_comercial"]
    ot = tablas["oferta_textos"]
    # Tomar las 3 ofertas más recientes con TIN extraído
    oc_fin = oc[oc["tin_porcentaje"].notna()].sort_values("scraped_at", ascending=False).head(3)
    if oc_fin.empty:
        check("Hay al menos 3 ofertas con TIN extraído", False)
        return

    cobertura_tin = oc["tin_porcentaje"].notna().mean()
    cobertura_tae = oc["tae_porcentaje"].notna().mean()
    cobertura_plazo = oc["plazo_meses"].notna().mean()
    cobertura_cuota = oc["cuota_mensual_eur"].notna().mean()
    print(f"  Cobertura de extracción (sobre {len(oc)} filas oferta_comercial):")
    print(f"    TIN:    {cobertura_tin:.1%}")
    print(f"    TAE:    {cobertura_tae:.1%}")
    print(f"    Plazo:  {cobertura_plazo:.1%}")
    print(f"    Cuota:  {cobertura_cuota:.1%}")

    ot_idx = ot.set_index(["matricula", "scraped_at"])
    for _, r in oc_fin.iterrows():
        key = (r["matricula"], r["scraped_at"])
        try:
            t = ot_idx.loc[key]
            if isinstance(t, pd.DataFrame):
                t = t.iloc[0]
        except KeyError:
            print(f"\n  --- {key} (sin texto en oferta_textos!) ---")
            continue
        raw = (t["financiacion_extendida"] or "")[:400]
        print(f"\n  --- {r['matricula']} @ {r['scraped_at']} ---")
        print(f"    TEXTO RAW (400 chars): {raw}…")
        print(f"    TIN={r['tin_porcentaje']}  TAE={r['tae_porcentaje']}  "
              f"plazo={r['plazo_meses']}  cuota={r['cuota_mensual_eur']}  "
              f"final={r['cuota_final_eur']}  entrada={r['entrada_inicial_eur']}")

    check("Cobertura TIN >= 70%", cobertura_tin >= 0.70, f"{cobertura_tin:.1%}")
    check("Cobertura TAE >= 70%", cobertura_tae >= 0.70, f"{cobertura_tae:.1%}")


def check_nan_distribution(tablas: dict[str, pd.DataFrame]) -> None:
    section("B.6 Distribución de NaN por tabla (solo columnas con NaN)")
    for nombre in ["vehiculo", "especificaciones", "oferta_comercial", "oferta_textos", "lifecycle"]:
        df = tablas[nombre]
        if df.empty:
            continue
        rows = []
        for col in df.columns:
            n_nan = int(df[col].isna().sum())
            if n_nan > 0:
                rows.append((col, n_nan, 100 * n_nan / len(df)))
        rows.sort(key=lambda r: -r[2])
        print(f"\n  {nombre} ({len(df)} filas):")
        if not rows:
            print("    (ninguna columna tiene NaN)")
        else:
            for col, n, pct in rows:
                print(f"    {col:25s}: {n:6d} NaN  ({pct:5.1f}%)")


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--silver-dir", default=str(DEFAULT_SILVER))
    p.add_argument("--bronze-dir", default=str(DEFAULT_BRONZE_DIR))
    args = p.parse_args()

    silver_dir = Path(args.silver_dir)
    bronze_dir = Path(args.bronze_dir)

    print(f"Silver dir: {silver_dir}")
    print(f"Bronze dir: {bronze_dir}")

    tablas = load_silver(silver_dir)
    df_bronze, bronze_name = load_latest_bronze(bronze_dir)

    print(f"\nTamaños cargados:")
    for n, df in tablas.items():
        print(f"  {n:18s} {len(df):6d} filas")
    print(f"  bronze ({bronze_name}): {len(df_bronze)} filas")

    # A) Invariantes del schema
    check_invariantes_scd2(tablas)
    check_invariantes_lifecycle(tablas)
    check_invariantes_append(tablas)

    # B) Calidad de datos
    check_motorizacion(tablas)
    check_sanity_stats(tablas)
    check_obligatorias_no_nan(tablas)
    check_spotcheck_bronze_silver(tablas, df_bronze, bronze_name)
    check_regex_finance(tablas)
    check_nan_distribution(tablas)

    print("\n" + "=" * 70)
    print(f"  Resultado: {_OK} OK, {_KO} FAIL")
    print("=" * 70)
    return 0 if _KO == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
