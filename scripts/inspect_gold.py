"""Inspeccion rapida del gold tras la primera generacion."""
import json
import pandas as pd
from pathlib import Path

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

GOLD = Path("data/gold")

catalogo  = pd.read_parquet(GOLD / "gold_catalogo_estructurado.parquet")
fichas    = pd.read_parquet(GOLD / "gold_ficha_vehiculo.parquet")
metricas  = pd.read_parquet(GOLD / "gold_metricas_mercado.parquet")
taxonomia = pd.read_parquet(GOLD / "gold_taxonomia.parquet")

print("=== TAMAÑOS ===")
print(f"  catalogo:  {len(catalogo):5d} filas x {len(catalogo.columns):2d} cols")
print(f"  fichas:    {len(fichas):5d} filas x {len(fichas.columns):2d} cols")
print(f"  metricas:  {len(metricas):5d} filas x {len(metricas.columns):2d} cols")
print(f"  taxonomia: {len(taxonomia):5d} filas x {len(taxonomia.columns):2d} cols")

print("\n=== INVARIANTES ===")
ok = 0
ko = 0
def check(label, cond):
    global ok, ko
    if cond:
        ok += 1
        print(f"  OK  {label}")
    else:
        ko += 1
        print(f"  KO  {label}")

check("catalogo.matricula es PK unica",        catalogo["matricula"].is_unique)
check("fichas.matricula es PK unica",          fichas["matricula"].is_unique)
check("fichas.matricula == catalogo.matricula",
      set(fichas["matricula"]) == set(catalogo["matricula"]))
check("catalogo.precio_eur sin NaN",           catalogo["precio_eur"].notna().all())
check("catalogo.matricula sin NaN",            catalogo["matricula"].notna().all())
check("fichas.documento_texto sin NaN",        fichas["documento_texto"].notna().all())
check("fichas.documento_meta sin NaN",         fichas["documento_meta"].notna().all())
check("metricas tiene exactamente 1 fila",     len(metricas) == 1)
check("taxonomia.conteo > 0 siempre",          (taxonomia["conteo"] > 0).all())

print(f"\nResultado: {ok} OK, {ko} KO")

print("\n=== FICHA DE EJEMPLO (1 coche) ===")
sample = fichas.iloc[100]
print(f"Matricula: {sample['matricula']}")
print(f"\n--- documento_texto ---")
print(sample["documento_texto"])
print(f"\n--- documento_meta (JSON parseado) ---")
print(json.dumps(json.loads(sample["documento_meta"]), indent=2, ensure_ascii=False))

print("\n=== METRICAS DEL MERCADO ===")
for col, val in metricas.iloc[0].items():
    print(f"  {col:30s}: {val}")

print("\n=== TAXONOMIA: muestras de cada categoria ===")
for cat, sub in taxonomia.groupby("categoria"):
    top3 = sub.sort_values("conteo", ascending=False).head(3)
    valores = ", ".join(f"{row.valor} ({row.conteo})" for _, row in top3.iterrows())
    print(f"  {cat:22s} top-3: {valores}")
