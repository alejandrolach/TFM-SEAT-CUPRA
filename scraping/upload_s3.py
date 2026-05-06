"""
upload_s3.py — Sube los archivos del scraping al bucket bronze de S3.

Convención de nombres (historificado por timestamp UTC):
  raw/dasweltauto/seat/YYYY/MM/DD/coches_seat_YYYYMMDDTHHMMSSZ.parquet
  raw/dasweltauto/seat/YYYY/MM/DD/coches_seat_YYYYMMDDTHHMMSSZ.csv

Por qué esta organización:
  - Particionado por fecha (YYYY/MM/DD) → eficiente para Athena/Glue cuando
    se quiera consultar histórico ("dame los listados de octubre").
  - Timestamp en el nombre → si se relanza el scraping varias veces el
    mismo día, las versiones no se pisan.
  - Cada subida queda en bronze (raw, sin transformar). Las capas
    silver (normalizada) y gold (filtros de negocio) se generan después
    desde la bronze, no aquí.

Uso:
    python upload_s3.py
    python upload_s3.py --bucket otro-bucket --prefix raw/dasweltauto/cupra
    python upload_s3.py --dry-run  # solo muestra qué subiría

Credenciales: usa la cadena estándar de boto3 (variables de entorno
AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY, AWS_PROFILE, IAM role, etc.).
Para uso local, se carga .env si existe.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import BotoCoreError, ClientError

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass


DEFAULTS = {
    "bucket": "tfm-dasweltauto-seat-cupra-skoda",
    "prefix": "raw/dasweltauto/seat",
    "region": "eu-west-1",
}

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def construir_keys(prefix: str, ts: datetime) -> dict[str, str]:
    """Devuelve {nombre_local: key_s3} con la convención de partición por fecha."""
    fecha = ts.strftime("%Y/%m/%d")
    stamp = ts.strftime("%Y%m%dT%H%M%SZ")
    base = f"{prefix.rstrip('/')}/{fecha}"
    return {
        "coches_seat.parquet": f"{base}/coches_seat_{stamp}.parquet",
        "coches_seat.csv": f"{base}/coches_seat_{stamp}.csv",
    }


def subir(
    bucket: str = DEFAULTS["bucket"],
    prefix: str = DEFAULTS["prefix"],
    region: str = DEFAULTS["region"],
    data_dir: Path = DATA_DIR,
    dry_run: bool = False,
) -> dict[str, str]:
    ts = datetime.now(timezone.utc)
    mapping = construir_keys(prefix, ts)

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
                    "scraped-at": ts.isoformat(),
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
