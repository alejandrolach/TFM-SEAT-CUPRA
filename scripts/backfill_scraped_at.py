"""
backfill_scraped_at.py — Inyecta `scraped_at` en parquet y CSV existentes.

Uso una sola vez para retro-rellenar la columna en snapshots generados
antes de que el scraper la incluyera. El timestamp se deriva del mtime
del parquet (aproxima el momento del scraping).
"""
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent / "data" / "raw"
PQ = BASE / "coches_seat.parquet"
CSV = BASE / "coches_seat.csv"


def main() -> None:
    mtime_utc = datetime.fromtimestamp(PQ.stat().st_mtime, tz=timezone.utc)
    scraped_at = mtime_utc.isoformat()
    print(f"scraped_at -> {scraped_at}")

    df = pd.read_parquet(PQ)
    print(f"parquet: {len(df)} filas, presente antes: {'scraped_at' in df.columns}")
    df["scraped_at"] = scraped_at
    df.to_parquet(PQ, index=False)
    print(f"parquet escrito: {len(df.columns)} cols")

    df = pd.read_csv(CSV)
    print(f"csv: {len(df)} filas, presente antes: {'scraped_at' in df.columns}")
    df["scraped_at"] = scraped_at
    df.to_csv(CSV, index=False, encoding="utf-8-sig")
    print(f"csv escrito: {len(df.columns)} cols")


if __name__ == "__main__":
    main()
