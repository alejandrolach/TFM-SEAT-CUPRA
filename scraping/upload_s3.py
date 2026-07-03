"""
upload_s3.py — Sube el parquet del scraping al bucket bronze de S3.

Destino:
  s3://tfm-seatcode-bronze/dasweltauto/seat/YYYY/MM/DD/coches_seat_YYYYMMDDTHHMMSSZ.parquet

El bucket identifica la capa medallion (bronze) y dentro se organiza por
fuente / dataset / fecha. No se repite "raw/" en el path porque ya lo
implica el nombre del bucket.

Por qué esta organización:
  - Partición por la fecha de SCRAPING (no de upload) → si se re-sube
    un parquet viejo no aparece en la partición de hoy mintiendo sobre el
    momento de los datos. La fecha sale de la columna `scraped_at` del
    parquet (con fallback al mtime del archivo si la columna no existe).
  - Timestamp en el nombre → si se relanza el scraping varias veces el
    mismo día, las versiones no se pisan.
  - El campo `scraped_at` viaja además como columna en el propio parquet
    (trazabilidad fila a fila). El momento del upload queda registrado en
    los metadatos S3 (`ingested-at` y el `LastModified` del objeto).
  - Solo se sube el parquet — el CSV se mantiene en local para inspección.

Uso:
    python upload_s3.py
    python upload_s3.py --bucket otro-bucket --prefix dasweltauto/cupra
    python upload_s3.py --dry-run  # solo muestra qué subiría

Credenciales: usa la cadena estándar de boto3 (variables de entorno
AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY, AWS_PROFILE, IAM role, etc.).
Para uso local, se carga .env si existe.
"""

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L60   def   construir_keys()  — Devuelve {nombre_local: key_s3} con partición por fecha de scr
#   L70   def   leer_scraped_at()  — Lee la columna `scraped_at` del parquet y la devuelve como dat
#   L98   def   subir()
#   L150  def   main()
# ╚═══ fin del índice ═══

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import boto3
import pyarrow.parquet as pq
from botocore.exceptions import BotoCoreError, ClientError

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass


DEFAULTS = {
    "bucket": "tfm-seatcode-bronze",
    "prefix": "dasweltauto/seat",
    "region": "eu-west-1",
}

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def construir_keys(prefix: str, scraped_at: datetime) -> dict[str, str]:
    """Devuelve {nombre_local: key_s3} con partición por fecha de scraping."""
    fecha = scraped_at.strftime("%Y/%m/%d")
    stamp = scraped_at.strftime("%Y%m%dT%H%M%SZ")
    base = f"{prefix.rstrip('/')}/{fecha}"
    return {
        "coches_seat.parquet": f"{base}/coches_seat_{stamp}.parquet",
    }


def leer_scraped_at(parquet_path: Path) -> datetime:
    """Lee la columna `scraped_at` del parquet y la devuelve como datetime UTC.

    Si la columna no existe o está vacía, recae en el mtime del archivo
    (útil para parquets generados antes de que la columna existiera).
    """
    try:
        schema = pq.read_schema(parquet_path)
        if "scraped_at" in schema.names:
            tbl = pq.read_table(parquet_path, columns=["scraped_at"])
            val = tbl["scraped_at"][0].as_py() if len(tbl) else None
            if val:
                dt = datetime.fromisoformat(val)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.astimezone(timezone.utc)
    except Exception as e:
        print(f"AVISO: no se pudo leer scraped_at del parquet ({e})", file=sys.stderr)

    mtime = parquet_path.stat().st_mtime
    print(
        f"AVISO: usando mtime de {parquet_path.name} como scraped_at "
        "(la columna no existe en el parquet)",
        file=sys.stderr,
    )
    return datetime.fromtimestamp(mtime, tz=timezone.utc)


def subir(
    bucket: str = DEFAULTS["bucket"],
    prefix: str = DEFAULTS["prefix"],
    region: str = DEFAULTS["region"],
    data_dir: Path = DATA_DIR,
    dry_run: bool = False,
) -> dict[str, str]:
    parquet_path = data_dir / "coches_seat.parquet"
    if not parquet_path.exists():
        print(f"ERROR: {parquet_path} no existe.", file=sys.stderr)
        return {}

    scraped_at = leer_scraped_at(parquet_path)
    ingested_at = datetime.now(timezone.utc)
    mapping = construir_keys(prefix, scraped_at)

    print(f"  scraped_at:  {scraped_at.isoformat()}")
    print(f"  ingested_at: {ingested_at.isoformat()}")
    print()

    s3 = boto3.client("s3", region_name=region)

    subidos: dict[str, str] = {}
    for fname, key in mapping.items():
        path = data_dir / fname
        if not path.exists():
            print(f"AVISO: {path} no existe, salto.", file=sys.stderr)
            continue

        size_mb = path.stat().st_size / 1024 / 1024
        print(f"  {path.name} ({size_mb:.2f} MB) -> s3://{bucket}/{key}")

        if dry_run:
            continue

        try:
            s3.upload_file(
                str(path), bucket, key,
                ExtraArgs={"Metadata": {
                    "source": "dasweltauto.es",
                    "scraped-at": scraped_at.isoformat(),
                    "ingested-at": ingested_at.isoformat(),
                }},
            )
        except (BotoCoreError, ClientError) as e:
            print(f"ERROR subiendo {path.name}: {e}", file=sys.stderr)
            continue
        subidos[fname] = f"s3://{bucket}/{key}"

    return subidos


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--bucket", default=DEFAULTS["bucket"])
    p.add_argument("--prefix", default=DEFAULTS["prefix"])
    p.add_argument("--region", default=DEFAULTS["region"])
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if not args.data_dir.is_dir():
        print(f"ERROR: data dir {args.data_dir} no existe.", file=sys.stderr)
        return 2

    print(f"Bucket : s3://{args.bucket}/{args.prefix}/")
    print(f"Region : {args.region}")
    print(f"Dir    : {args.data_dir}")
    print(f"DryRun : {args.dry_run}")
    print()

    subidos = subir(
        bucket=args.bucket, prefix=args.prefix, region=args.region,
        data_dir=args.data_dir, dry_run=args.dry_run,
    )

    if not args.dry_run:
        print(f"\nArchivos subidos: {len(subidos)}")
        for k, v in subidos.items():
            print(f"  {k} -> {v}")
    return 0 if subidos or args.dry_run else 1


if __name__ == "__main__":
    sys.exit(main())
