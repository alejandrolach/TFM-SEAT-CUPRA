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
  - 8 workers concurrentes (test_concurrency.py: óptimo en este equipo,
    1.33 URL/s; a más concurrencia hay contención local CPU/Chrome y el
    throughput agregado baja).

ETA: ~45 min para 3578 URLs.
"""
import asyncio
import json
import time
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

WORKERS = 8
TIMEOUT_PAGINA = 45_000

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


async def fase2_finance(ctx: BrowserContext, urls: list[str]) -> dict[str, dict]:
    print(f"FASE 2 — finance de {len(urls)} URLs (workers={WORKERS})")
    print("-" * 60)

    sem = asyncio.Semaphore(WORKERS)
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


async def main() -> None:
    t0 = time.time()
    df_base = pd.read_csv(CSV_OUT)
    print(f"Cargado {CSV_OUT.name}: {len(df_base)} filas")

    urls = df_base["url"].tolist()

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        ctx = await browser.new_context(ignore_https_errors=True, user_agent=UA)

        # Warm-up: cargar la home para coger cookies
        warm = await ctx.new_page()
        await warm.goto("https://www.dasweltauto.es/esp/seat", wait_until="domcontentloaded", timeout=60_000)
        await warm.close()

        finance = await fase2_finance(ctx, urls)
        await ctx.close()
        await browser.close()

    df_fin = (
        pd.DataFrame.from_dict(finance, orient="index")
        .reset_index()
        .rename(columns={"index": "url"})
    )

    # Sobrescribir financiacion_texto con el de fase 2 (más completo)
    df = df_base.drop(columns=[c for c in ["financiacion_texto"] if c in df_base.columns])
    df = df.merge(df_fin, on="url", how="left")

    cols = [c for c in COLUMNAS_FINALES if c in df.columns]
    df = df[cols]

    df.to_csv(CSV_OUT, index=False, encoding="utf-8-sig")
    df.to_parquet(PARQUET_OUT, index=False)

    if CHECKPOINT_CSV.exists():
        CHECKPOINT_CSV.unlink()

    t = time.time() - t0
    n_total = len(df)
    n_con_fin = (df["financiacion_texto"].astype(str).str.strip() != "").sum()
    print(
        f"\n=== TOTAL: {t:.0f}s ({t/60:.1f} min) — "
        f"{n_total} coches, {n_con_fin} con finance ({n_con_fin*100/n_total:.1f}%) ==="
    )


if __name__ == "__main__":
    asyncio.run(main())
