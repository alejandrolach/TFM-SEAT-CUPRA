"""
scraper_finance.py — Fase 2 optimizada del scraping (financiación).

Lee coches_seat.csv (resultado de la fase 1) y visita cada URL individual
para extraer la financiación, sobrescribiendo el CSV/Parquet final.

DIAGNÓSTICO PREVIO (test_block.py):
  - El sitio usa Turbo Drive y JS dinámico: 'domcontentloaded' / 'load' se
    disparan antes de que el bloque <p class="financeDatesBis"> tenga texto.
  - 'networkidle' funciona pero con 10 páginas concurrentes nunca llega
    porque trackers reactivan el tráfico (deadlock).
  - El bloqueo de recursos rompe el render de finance (necesita su JS).

ESTRATEGIA aplicada:
  - wait_until='commit' (vuelta del primer byte) — la navegación retorna
    inmediatamente sin esperar a recursos.
  - Después wait_for_function que espera a que p.financeDatesBis tenga
    texto (timeout 10s). El JS rellena el campo en ~1-2s con 1 worker.
  - Concurrencia configurable (--workers N). Default 4 (más conservador
    para evitar la zona muerta del anti-bot que vimos el 09/05 y 10/05;
    8 workers es óptimo cuando el anti-bot está calmado pero arriesgado).

CLI:
  --workers N        Concurrencia de fase 2. Default 4.
  --solo-vacias      Procesa solo las URLs cuya `financiacion_texto` esté
                     vacía en el CSV actual y mergea preservando el resto
                     (no sobrescribe finance ya capturada).

ETA: ~40 min con 4 workers para 1700 URLs vacías; ~45 min con 8 workers
para las 3578 completas.
"""

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L77   def   extraer_finance()
#   L110  def   fase2_finance()
#   L151  def   run()  — Ejecuta la fase 2 de financiación. Retorna stats.
#   L227  def   main()
# ╚═══ fin del índice ═══

import argparse
import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup
from playwright.async_api import async_playwright, BrowserContext, Page

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CSV_OUT = OUTPUT_DIR / "coches_seat.csv"
PARQUET_OUT = OUTPUT_DIR / "coches_seat.parquet"
CHECKPOINT_CSV = OUTPUT_DIR / "_finance_checkpoint.csv"

TIMEOUT_PAGINA = int(os.environ.get("SCRAPER_TIMEOUT", 45_000))

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/121.0.0.0 Safari/537.36"
)

COLUMNAS_FINALES = [
    "fabricante", "carline", "modelo", "descripcion", "linea_equipamiento",
    "año_modelo", "matricula", "fecha_matricula", "km", "num_puertas",
    "num_asientos", "propietarios", "tipo_vehiculo", "tipo_carroceria",
    "combustible", "potencia", "cilindrada", "eficiencia", "transmision",
    "color", "año_produccion", "precio_eur", "consumo_l100km", "co2_g_km",
    "concesionario", "ciudad", "cp", "url",
    "financiacion_texto", "financiacion_extendida", "financiacion_cuotas",
    "scraped_at",
]


FIN_READY_JS = (
    "() => { const p = document.querySelector('p.financeDatesBis'); "
    "return p && p.textContent.trim().length > 0; }"
)


async def extraer_finance(ctx: BrowserContext, url: str) -> tuple[str, dict]:
    page = await ctx.new_page()
    try:
        await page.goto(url, wait_until="commit", timeout=TIMEOUT_PAGINA)
        try:
            await page.wait_for_function(FIN_READY_JS, timeout=10_000)
        except Exception:
            # No se rellena en 10s -> probablemente el coche no tiene finance
            pass
        html = await page.content()
        soup = BeautifulSoup(html, "html.parser")
        fin_p = soup.find("p", class_="financeDatesBis")
        fin_h = soup.find(class_="simHeightFinance")
        fin_c = soup.find(class_="financeConfig")
        return url, {
            "financiacion_texto":     fin_p.get_text(" ", strip=True) if fin_p else "",
            "financiacion_extendida": fin_h.get_text(" ", strip=True) if fin_h else "",
            "financiacion_cuotas":    fin_c.get_text(" ", strip=True) if fin_c else "",
        }
    except Exception as e:
        return url, {
            "financiacion_texto": "",
            "financiacion_extendida": "",
            "financiacion_cuotas": "",
            "_error": str(e)[:160],
        }
    finally:
        try:
            await page.close()
        except Exception:
            pass


async def fase2_finance(ctx: BrowserContext, urls: list[str], workers: int | None = None) -> dict[str, dict]:
    workers = workers or int(os.environ.get("SCRAPER_WORKERS", 4))
    print(f"FASE 2 — finance de {len(urls)} URLs (workers={workers})")
    print("-" * 60)

    sem = asyncio.Semaphore(workers)
    resultados: dict[str, dict] = {}
    procesados = [0]
    total = len(urls)
    t_start = time.time()

    async def worker(u: str) -> None:
        async with sem:
            url, datos = await extraer_finance(ctx, u)
            resultados[url] = datos
            procesados[0] += 1
            n = procesados[0]
            if n % 100 == 0 or n == total:
                con_fin = sum(1 for d in resultados.values() if d.get("financiacion_texto"))
                elapsed = time.time() - t_start
                rate = n / elapsed
                eta_min = (total - n) / rate / 60 if rate > 0 else 0
                print(
                    f"  [{n}/{total}] {con_fin} con finance ({con_fin*100/n:.0f}%) "
                    f"- {rate:.1f} URL/s - ETA {eta_min:.1f} min"
                )
            if n % 500 == 0:
                df_ck = (
                    pd.DataFrame.from_dict(resultados, orient="index")
                    .reset_index()
                    .rename(columns={"index": "url"})
                )
                df_ck.to_csv(CHECKPOINT_CSV, index=False, encoding="utf-8-sig")

    await asyncio.gather(*[worker(u) for u in urls])
    return resultados


FIN_COLS = ["financiacion_texto", "financiacion_extendida", "financiacion_cuotas"]


async def run(workers: int = 4, solo_vacias: bool = False) -> dict[str, Any]:
    """Ejecuta la fase 2 de financiación. Retorna stats."""
    t0 = time.time()
    scraped_at = datetime.now(timezone.utc).isoformat()
    df_base = pd.read_csv(CSV_OUT)
    print(f"Cargado {CSV_OUT.name}: {len(df_base)} filas")

    if solo_vacias and "financiacion_texto" in df_base.columns:
        fin_actual = df_base["financiacion_texto"].fillna("").astype(str).str.strip()
        urls = df_base.loc[fin_actual == "", "url"].tolist()
        print(f"--solo-vacias: {len(urls)} URLs sin finance a reintentar "
              f"(de {len(df_base)} totales).")
    else:
        urls = df_base["url"].tolist()

    if not urls:
        print("Nada que procesar.")
        return {"final": 0, "con_finance": 0}

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        ctx = await browser.new_context(ignore_https_errors=True, user_agent=UA)

        # Warm-up: cargar la home para coger cookies
        warm = await ctx.new_page()
        await warm.goto("https://www.dasweltauto.es/esp/seat", wait_until="domcontentloaded", timeout=60_000)
        await warm.close()

        finance = await fase2_finance(ctx, urls, workers)
        await ctx.close()
        await browser.close()

    df_fin = (
        pd.DataFrame.from_dict(finance, orient="index")
        .reset_index()
        .rename(columns={"index": "url"})
    )

    if solo_vacias:
        df = df_base.copy()
        df_idx = df.set_index("url")
        fin_idx = df_fin.set_index("url")
        for col in FIN_COLS:
            if col in fin_idx.columns:
                if col not in df_idx.columns:
                    df_idx[col] = ""
                df_idx.loc[fin_idx.index, col] = fin_idx[col]
        df = df_idx.reset_index()
    else:
        df = df_base.drop(columns=[c for c in FIN_COLS if c in df_base.columns])
        df = df.merge(df_fin, on="url", how="left")
        df["scraped_at"] = scraped_at

    cols = [c for c in COLUMNAS_FINALES if c in df.columns]
    df = df[cols]

    df.to_csv(CSV_OUT, index=False, encoding="utf-8-sig")
    df.to_parquet(PARQUET_OUT, index=False)

    if CHECKPOINT_CSV.exists():
        CHECKPOINT_CSV.unlink()

    t = time.time() - t0
    n_total = len(df)
    n_con_fin = (df["financiacion_texto"].fillna("").astype(str).str.strip() != "").sum()
    print(
        f"\n=== TOTAL: {t:.0f}s ({t/60:.1f} min) — "
        f"{n_total} coches, {n_con_fin} con finance ({n_con_fin*100/n_total:.1f}%) ==="
    )
    if solo_vacias:
        recuperadas = (df_fin["financiacion_texto"].fillna("").astype(str).str.strip() != "").sum()
        print(f"Recuperadas en este retry: {recuperadas} de {len(urls)}")

    return {"final": n_total, "con_finance": n_con_fin, "tiempo_s": t}


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4,
                    help="concurrencia fase 2 (default 4)")
    ap.add_argument("--solo-vacias", action="store_true",
                    help="reprocesa solo URLs cuya financiacion_texto este vacia y preserva el resto")
    args = ap.parse_args()
    await run(workers=args.workers, solo_vacias=args.solo_vacias)


if __name__ == "__main__":
    asyncio.run(main())
