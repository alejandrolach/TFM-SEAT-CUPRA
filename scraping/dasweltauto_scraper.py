"""
scraper_final.py — Scraping del inventario SEAT/CUPRA en Das WeltAuto España.

==============================================================================
JUSTIFICACIÓN TÉCNICA (decisiones del scraper)
==============================================================================
La web https://www.dasweltauto.es/esp/seat lista 3.589+ coches paginados de
23 en 23 con un botón "Ver más" que apila articles en el DOM. Cargar todo
en una sola sesión satura el navegador (lo verificamos: con >300 articles
se vuelve inestable). Tampoco se puede paginar con `?pagina=N`: la query
string es ignorada y siempre devuelve la página 1.

Investigación de los endpoints:

  1) /esp/seat (HTML inicial): renderiza los 23 primeros coches incluyendo
     el bloque <p class="financeDatesBis"> con el texto de financiación.
  2) /esp/seat/show-more-anuncios?...&pagina=N (AJAX): devuelve <article>
     con todos los datos JSON, pero el bloque <p class="financeDatesBis">
     viene VACÍO (solo se renderiza server-side en la primera carga).
  3) /esp/seat/.../{id} (página individual): contiene la financiación
     completa (texto resumido + bloque extendido + tabla de cuotas).

El CSV anterior tenía 3566 coches y solo 20 con financiación: los 23 de la
página 1, porque las siguientes se obtuvieron del endpoint AJAX.

ESTRATEGIA:

  FASE 1 — Listado (≈1-2 min):
     - Cargar /esp/seat con Playwright (capturamos los primeros 23 con todo).
     - Paginar el endpoint AJAX vía fetch dentro del browser (hereda
       cookies y user-agent reales) hasta agotar inventario.

  FASE 2 — Financiación (≈10-15 min, paralelo):
     - Para cada URL única, visitar la página individual del coche con
       N páginas concurrentes y extraer:
         · financiacion_texto      → resumen corto (Entrada / Cuota final…)
         · financiacion_extendida  → bloque server-rendered con TIN/TAE
         · financiacion_cuotas     → tabla de cuotas para cada plazo

Salida (deduplicada por URL):
  · coches_seat.csv     — UTF-8 con BOM, formato analítico
  · coches_seat.parquet — formato columnar para análisis posterior
==============================================================================
"""

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L86   def   construir_url_ajax()  — URL del endpoint interno que sirve los 'Ver más' del listado S
#   L105  def   parsear_card()  — Mapea un <article data-configuration='{...}'> a un dict plano.
#   L145  def   aceptar_cookies()
#   L160  def   fase1_listado()
#   L251  def   extraer_finance()
#   L284  def   fase2_finance()
#   L320  def   guardar()
#   L329  def   main()
# ╚═══ fin del índice ═══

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
BASE_URL = "https://www.dasweltauto.es/esp/seat"
PER_PAGE = int(os.environ.get("SCRAPER_PER_PAGE", 100))           # coches por petición AJAX
WORKERS_FASE2 = int(os.environ.get("SCRAPER_WORKERS", 8))        # concurrencia fase 2
TIMEOUT_PAGINA = int(os.environ.get("SCRAPER_TIMEOUT", 45_000))  # ms timeout por página

CSV_OUT = OUTPUT_DIR / "coches_seat.csv"
PARQUET_OUT = OUTPUT_DIR / "coches_seat.parquet"
CHECKPOINT_CSV = OUTPUT_DIR / "_finance_checkpoint.csv"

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


def construir_url_ajax(pagina: int, por_pagina: int = PER_PAGE) -> str:
    """URL del endpoint interno que sirve los 'Ver más' del listado SEAT/CUPRA."""
    return (
        "https://www.dasweltauto.es/esp/seat/show-more-anuncios"
        "?condicion%5Btipo%5D="
        "&condicion%5Bnum_asientos%5D=-1"
        "&condicion%5Bdescuento_desde%5D=-1"
        "&condicion%5Bdescuento_hasta%5D=-1"
        "&condicion%5Bmarca_facturacion_dwa%5D%5B%5D=16"   # SEAT
        "&condicion%5Bmarca_facturacion_dwa%5D%5B%5D=58"   # CUPRA
        f"&por_pagina={por_pagina}"
        f"&pagina={pagina}"
        "&ordenacion=dasweltauto"
        "&slug_concesionarios_especiales=seat"
        "&address="
        "&url_actual=seat"
    )


def parsear_card(article) -> dict[str, Any]:
    """Mapea un <article data-configuration='{...}'> a un dict plano."""
    c = json.loads(article.get("data-configuration", "{}"))
    p = json.loads(article.get("data-partner", "{}"))
    fin_p = article.find("p", class_="financeDatesBis")

    return {
        "fabricante":          c.get("VehicleManufacturer", ""),
        "carline":             c.get("Carline", {}).get("Name", ""),
        "modelo":              c.get("Model", {}).get("Name", ""),
        "descripcion":         c.get("Model", {}).get("Description", ""),
        "linea_equipamiento":  c.get("Model", {}).get("EquipmentLine", ""),
        "año_modelo":          c.get("Model", {}).get("Year", ""),
        "matricula":           c.get("Vehicle", {}).get("Registration", ""),
        "fecha_matricula":     c.get("Vehicle", {}).get("RegistrationDate", ""),
        "km":                  c.get("Vehicle", {}).get("Milage", ""),
        "num_puertas":         c.get("Vehicle", {}).get("Doornumber", ""),
        "num_asientos":        c.get("Vehicle", {}).get("Seats", ""),
        "propietarios":        c.get("Vehicle", {}).get("Owner", ""),
        "tipo_vehiculo":       c.get("Vehicle", {}).get("Type", ""),
        "tipo_carroceria":     c.get("BodyType", {}).get("Name", ""),
        "combustible":         c.get("Engine", {}).get("FuelType", {}).get("Main", ""),
        "potencia":            c.get("Engine", {}).get("Power", {}).get("HPKW", ""),
        "cilindrada":          c.get("Engine", {}).get("Capacity", ""),
        "eficiencia":          c.get("Engine", {}).get("Efficiency", ""),
        "transmision":         c.get("Gear", {}).get("NumberType", ""),
        "color":               c.get("Exterior", {}).get("Color", {}).get("Name", ""),
        "año_produccion":      c.get("Production", {}).get("Year", ""),
        "precio_eur":          c.get("Budget", {}).get("Price", {}).get("price", ""),
        "consumo_l100km":      c.get("Consumption", {}).get("Primary", {}).get("Combined", ""),
        "co2_g_km":            c.get("Emission", {}).get("Co2", {}).get("Combined", ""),
        "concesionario":       p.get("InformationName", ""),
        "ciudad":              p.get("InformationCity", ""),
        "cp":                  p.get("InformationZIP", ""),
        "url":                 "https://www.dasweltauto.es" + article.get("data-url", ""),
        # finance del listado: solo viene poblada en la página inicial
        "financiacion_texto":  fin_p.get_text().strip() if fin_p else "",
    }


async def aceptar_cookies(page: Page) -> None:
    try:
        btn = await page.query_selector(
            ".dwa-cms-ui-cookie__container .dwa-cms-ui-cookie__accept-all"
        )
        if btn:
            await btn.click()
            await page.wait_for_timeout(1000)
    except Exception:
        pass


# ──────────────────────────────────────────────────────────────────────────────
# FASE 1 — Listado completo del inventario
# ──────────────────────────────────────────────────────────────────────────────
async def fase1_listado(ctx: BrowserContext) -> list[dict]:
    print("\n" + "=" * 60)
    print("FASE 1 — Listado completo del inventario")
    print("=" * 60)

    page = await ctx.new_page()
    await page.goto(BASE_URL, wait_until="networkidle", timeout=60_000)
    await aceptar_cookies(page)
    await page.wait_for_timeout(2_000)

    todos: list[dict] = []
    urls_vistas: set[str] = set()

    # Página 1: la cogemos del HTML inicial (incluye finance renderizada server-side)
    soup = BeautifulSoup(await page.content(), "html.parser")
    arts = soup.find_all("article", attrs={"data-configuration": True})
    for a in arts:
        c = parsear_card(a)
        if c["url"] not in urls_vistas:
            urls_vistas.add(c["url"])
            todos.append(c)
    print(f"  pagina=1 (HTML inicial): +{len(todos)} -> total {len(todos)}")

    # Páginas siguientes: AJAX vía fetch dentro del browser (hereda cookies)
    pagina = 2
    sin_nuevos_consec = 0
    while True:
        url = construir_url_ajax(pagina, PER_PAGE)
        try:
            html = await page.evaluate(
                "async (u) => {"
                "  const r = await fetch(u, {headers: {'X-Requested-With':'XMLHttpRequest'}});"
                "  return await r.text();"
                "}",
                url,
            )
        except Exception as e:
            print(f"  pagina={pagina}: ERROR fetch ({e}) — fin de fase 1")
            break

        soup = BeautifulSoup(html, "html.parser")
        arts = soup.find_all("article", attrs={"data-configuration": True})
        if not arts:
            print(f"  pagina={pagina}: 0 articles -> fin del inventario")
            break

        nuevos = 0
        for a in arts:
            c = parsear_card(a)
            if c["url"] not in urls_vistas:
                urls_vistas.add(c["url"])
                todos.append(c)
                nuevos += 1
        print(
            f"  pagina={pagina} (por_pagina={PER_PAGE}): "
            f"+{nuevos} nuevos / {len(arts)} en respuesta -> total {len(todos)}"
        )

        if nuevos == 0:
            sin_nuevos_consec += 1
            if sin_nuevos_consec >= 2:
                print("  2 paginas consecutivas sin novedades -> fin")
                break
        else:
            sin_nuevos_consec = 0

        pagina += 1
        if pagina > 250:
            print("  Límite de seguridad alcanzado (250 páginas)")
            break

    await page.close()
    print(f"\nFASE 1 — total coches únicos: {len(todos)}")
    return todos


# ──────────────────────────────────────────────────────────────────────────────
# FASE 2 — Financiación desde la página individual (paralelo)
# ──────────────────────────────────────────────────────────────────────────────
# Espera explícita a que el JS rellene el bloque de financiación. La web usa
# Turbo Drive: los eventos `domcontentloaded` / `load` disparan demasiado
# pronto y no garantizan que el bloque esté renderizado. Por eso usamos
# `wait_until="commit"` (vuelta del primer byte) y luego `wait_for_function`
# que espera a que `p.financeDatesBis` tenga texto (timeout 10 s; si no
# llega, ese coche no tiene oferta financiera).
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
            # No se rellena en 10 s -> probablemente el coche no tiene finance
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
    workers = workers or WORKERS_FASE2
    print("\n" + "=" * 60)
    print(f"FASE 2 — Financiación de {len(urls)} URLs (workers={workers})")
    print("=" * 60)

    sem = asyncio.Semaphore(workers)
    resultados: dict[str, dict] = {}
    procesados = [0]
    total = len(urls)

    async def worker(u: str) -> None:
        async with sem:
            url, datos = await extraer_finance(ctx, u)
            resultados[url] = datos
            procesados[0] += 1
            n = procesados[0]
            if n % 50 == 0 or n == total:
                con_fin = sum(1 for d in resultados.values() if d.get("financiacion_texto"))
                print(f"  [{n}/{total}] — {con_fin} con finance ({con_fin*100/n:.0f}%)")
            # Checkpoint cada 250 visitas
            if n % 250 == 0:
                df_ck = (
                    pd.DataFrame.from_dict(resultados, orient="index")
                    .reset_index()
                    .rename(columns={"index": "url"})
                )
                df_ck.to_csv(CHECKPOINT_CSV, index=False, encoding="utf-8-sig")

    await asyncio.gather(*[worker(u) for u in urls])
    return resultados


# ──────────────────────────────────────────────────────────────────────────────
# Persistencia
# ──────────────────────────────────────────────────────────────────────────────
def guardar(df: pd.DataFrame, etiqueta: str = "") -> None:
    df.to_csv(CSV_OUT, index=False, encoding="utf-8-sig")
    df.to_parquet(PARQUET_OUT, index=False)
    print(f"  {etiqueta} -> {CSV_OUT.name} y {PARQUET_OUT.name} ({len(df)} filas)")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
async def main(workers: int | None = None) -> None:
    t0 = time.time()
    workers = workers or WORKERS_FASE2

    scraped_at = datetime.now(timezone.utc).isoformat()
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        ctx = await browser.new_context(ignore_https_errors=True, user_agent=UA)

        # FASE 1
        coches = await fase1_listado(ctx)
        df = (
            pd.DataFrame(coches)
            .drop_duplicates(subset=["url"])
            .reset_index(drop=True)
        )
        df["scraped_at"] = scraped_at
        guardar(df, "[fase 1, finance solo de página 1]")

        # FASE 2
        finance = await fase2_finance(ctx, df["url"].tolist(), workers=workers)
        df_fin = (
            pd.DataFrame.from_dict(finance, orient="index")
            .reset_index()
            .rename(columns={"index": "url"})
        )
        # La finance correcta es la de fase 2 → descartamos la de fase 1
        df = df.drop(columns=["financiacion_texto"]).merge(df_fin, on="url", how="left")

        # Mantener solo las columnas oficiales (descartar columna interna _error)
        cols = [c for c in COLUMNAS_FINALES if c in df.columns]
        df = df[cols]

        guardar(df, "[fase 2, finance completa]")

        if CHECKPOINT_CSV.exists():
            CHECKPOINT_CSV.unlink()

        await ctx.close()
        await browser.close()

    t = time.time() - t0
    n_total = len(df)
    n_con_fin = (df["financiacion_texto"].fillna("").astype(str).str.strip() != "").sum()
    print(
        f"\n=== TOTAL: {t:.0f}s ({t/60:.1f} min) — "
        f"{n_total} coches únicos, "
        f"{n_con_fin} con financiación ({n_con_fin*100/n_total:.1f}%) ==="
    )


if __name__ == "__main__":
    asyncio.run(main())
