"""
Verificar datos del scraping: duplicados, nulos, sanity checks.
"""
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
PARQUET = BASE / "data" / "raw" / "coches_seat.parquet"

df = pd.read_parquet(PARQUET)

print("=" * 70)
print("VERIFICACIÓN DE DATOS SCRAPEADOS")
print("=" * 70)

# 1. Estructura básica
print(f"\n1. ESTRUCTURA BÁSICA")
print(f"   Filas: {len(df)}")
print(f"   Columnas: {len(df.columns)}")
print(f"   Columnas: {list(df.columns)}")

# 2. Duplicados por URL
print(f"\n2. DUPLICADOS POR URL")
n_urls_totales = len(df["url"])
n_urls_unicas = df["url"].nunique()
print(f"   URLs totales: {n_urls_totales}")
print(f"   URLs únicas: {n_urls_unicas}")
print(f"   Duplicados: {n_urls_totales - n_urls_unicas}")

# 3. Duplicados por matrícula
print(f"\n3. DUPLICADOS POR MATRÍCULA")
matriculas_validas = df["matricula"].fillna("").astype(str).str.strip() != ""
n_mats = matriculas_validas.sum()
n_mats_unicas = df.loc[matriculas_validas, "matricula"].nunique()
print(f"   Matrículas válidas: {n_mats}")
print(f"   Matrículas únicas: {n_mats_unicas}")
dups_mats = df.loc[matriculas_validas, "matricula"].duplicated().sum()
print(f"   Matrículas duplicadas: {dups_mats}")

# 4. Valores nulos por columna
print(f"\n4. VALORES NULOS/VACÍOS POR COLUMNA")
for col in df.columns:
    nulos = int(df[col].isna().sum())
    vacios = int((df[col].astype(str).str.strip() == "").sum()) if df[col].dtype == "object" else 0
    if nulos > 0 or vacios > 0:
        print(f"   {col:30s}: {nulos:4d} NaN, {vacios:4d} vacíos")

# 5. Cobertura de campos clave
print(f"\n5. COBERTURA DE CAMPOS CLAVE")
for col in ["financiacion_texto", "financiacion_extendida", "financiacion_cuotas",
            "precio_eur", "km", "combustible", "tipo_carroceria", "transmision",
            "potencia", "fecha_matricula", "matricula"]:
    validos = df[col].notna() & (df[col].astype(str).str.strip() != "")
    pct = 100 * validos.sum() / len(df)
    print(f"   {col:30s}: {int(validos.sum()):5d} / {len(df)} ({pct:5.1f}%)")

# 6. Sanity checks
print(f"\n6. SANITY CHECKS")

# Precio
precios = pd.to_numeric(df["precio_eur"], errors="coerce").dropna()
print(f"   PRECIO: min={precios.min():,.0f}€, max={precios.max():,.0f}€, media={precios.mean():,.0f}€")

# Kilómetros
kms_raw = df["km"].fillna("").astype(str).str.replace(r"[^\d]", "", regex=True)
kms_num = pd.to_numeric(kms_raw[kms_raw != ""], errors="coerce").dropna()
print(f"   KM: min={kms_num.min():,.0f}, max={kms_num.max():,.0f}, media={kms_num.mean():,.0f}")

# Año modelo
años = pd.to_numeric(df["año_modelo"], errors="coerce").dropna()
print(f"   AÑO MODELO: min={años.min():.0f}, max={años.max():.0f}")

# 7. Ejemplos de coches
print(f"\n7. EJEMPLOS DE COCHES (primeras 3 filas)")
for i, row in df.head(3).iterrows():
    print(f"\n   --- Coche {i+1} ---")
    print(f"   URL: {str(row['url'])[:60]}...")
    print(f"   Matrícula: {row['matricula']}")
    print(f"   {row['fabricante']} {row['modelo']} - {str(row['descripcion'])[:50]}...")
    print(f"   Precio: {row['precio_eur']}€")
    print(f"   Km: {row['km']}")
    print(f"   Año: {row['año_modelo']}")
    print(f"   Combustible: {row['combustible']}")
    print(f"   Financiación: {str(row['financiacion_texto'])[:80]}...")

# 8. Distribución por fabricante
print(f"\n8. DISTRIBUCIÓN POR FABRICANTE")
print(df["fabricante"].value_counts().head(10).to_string())

print("\n" + "=" * 70)
print("VERIFICACIÓN COMPLETADA")
print("=" * 70)
