"""
docker_entrypoint.py — Entrypoint para la imagen Docker del scraper.

Orquesta scraper + upload a S3. Configurable vía variables de entorno.

Modes:
  full          Pipeline completo (fase 1 + fase 2 + upload) [default]
  solo-vacias   Solo retry de finance sobre CSV existente + upload

Env vars:
  SCRAPER_MODE       full | solo-vacias    (default: full)
  SCRAPER_WORKERS    int                   (default: 8 en full, 4 en solo-vacias)
  SKIP_UPLOAD        true | false          (default: false)
  DRY_RUN            true | false          (default: false)
  AWS_BUCKET         str                   (default: tfm-seatcode-bronze)
  AWS_PREFIX         str                   (default: dasweltauto/seat)
  AWS_REGION         str                   (default: eu-west-1)

Para uso local con volumen mount:
  docker run --rm -e DRY_RUN=true -v /ruta/local/data/raw:/app/data/raw tfm-scraper
"""
import asyncio
import os
import sys
from pathlib import Path

# ── Configuración desde env vars ───────────────────────────────────────
SCRAPER_MODE = os.environ.get("SCRAPER_MODE", "full").strip().lower()
SCRAPER_WORKERS = int(os.environ.get("SCRAPER_WORKERS", "0"))
SKIP_UPLOAD = os.environ.get("SKIP_UPLOAD", "false").strip().lower() == "true"
DRY_RUN = os.environ.get("DRY_RUN", "false").strip().lower() == "true"

OUTPUT_DIR = Path("/app/data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHROME_FLAGS = [
    "--no-sandbox",
    "--disable-gpu",
    "--disable-dev-shm-usage",
    "--disable-setuid-sandbox",
    "--disable-extensions",
]


def patch_chrome_launch():
    """Monkey-patch Playwright para usar flags de Docker en chromium.launch().

    Sobrescribe playwright.async_api.BrowserType.launch para inyectar
    --no-sandbox y otros flags necesarios en contenedores.
    """
    import playwright.async_api

    original_launch = playwright.async_api.BrowserType.launch

    async def patched_launch(self, **kwargs):
        existing = kwargs.pop("args", [])
        kwargs["args"] = list(existing) + CHROME_FLAGS
        return await original_launch(self, **kwargs)

    playwright.async_api.BrowserType.launch = patched_launch


async def main():
    print("=" * 60)
    print(f"Modo:     {SCRAPER_MODE}")
    print(f"Workers:  {SCRAPER_WORKERS or 'default'}")
    print(f"Dry run:  {DRY_RUN}")
    print(f"Upload:   {'SKIP' if SKIP_UPLOAD else 'S3'}")
    print("=" * 60)

    # Parchar Playwright para entornos Docker
    patch_chrome_launch()

    # Propagar env vars a los módulos (se leen al importarse)
    if SCRAPER_WORKERS > 0:
        os.environ["SCRAPER_WORKERS"] = str(SCRAPER_WORKERS)

    if SCRAPER_MODE == "solo-vacias":
        # ── Retry de finance ────────────────────────────────────────
        csv_path = OUTPUT_DIR / "coches_seat.csv"
        if not csv_path.exists():
            print(f"ERROR: {csv_path} no existe. Monta un volumen con datos previos.")
            sys.exit(2)

        import scraping.dasweltauto_finance as finance

        workers = SCRAPER_WORKERS if SCRAPER_WORKERS > 0 else 4
        await finance.run(workers=workers, solo_vacias=True)

    else:
        # ── Pipeline completo (default) ─────────────────────────────
        import scraping.dasweltauto_scraper as scraper

        workers = SCRAPER_WORKERS if SCRAPER_WORKERS > 0 else None
        await scraper.main(workers=workers)

    # ── Upload a S3 ─────────────────────────────────────────────────
    if not SKIP_UPLOAD:
        parquet_path = OUTPUT_DIR / "coches_seat.parquet"
        if not parquet_path.exists():
            print(f"AVISO: {parquet_path} no existe, salto upload.")
        else:
            from scraping.upload_s3 import subir

            bucket = os.environ.get("AWS_BUCKET", "tfm-seatcode-bronze")
            prefix = os.environ.get("AWS_PREFIX", "dasweltauto/seat")
            region = os.environ.get("AWS_REGION", "eu-west-1")

            subidos = subir(
                bucket=bucket,
                prefix=prefix,
                region=region,
                data_dir=OUTPUT_DIR,
                dry_run=DRY_RUN,
            )
            if DRY_RUN:
                print(f"[DRY RUN] Se subirían {len(subidos)} archivos")
            else:
                print(f"Subidos: {len(subidos)} archivos a s3://{bucket}/{prefix}")
    else:
        print("SKIP_UPLOAD=true: no se sube nada a S3.")

    print("\n=== docker_entrypoint: FIN ===")


if __name__ == "__main__":
    asyncio.run(main())
