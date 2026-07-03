"""
docker_entrypoint_gold.py — Entrypoint para la task ECS Fargate
`tfm-gold-promoter`.

Disparada por una regla EventBridge cuando S3 ObjectCreated en
`s3://tfm-seatcode-silver/dasweltauto/seat/vehiculo_lifecycle.parquet`.
Ese archivo se escribe como ÚLTIMO paso del silver-promoter, por lo que
sirve de "marker file" para garantizar que el silver está completo
antes de regenerar el gold.

El script:
  1. Lee las 6 tablas del silver desde S3.
  2. Aplica el pipeline `silver_to_gold.process(...)`.
  3. Escribe las 4 tablas gold de vuelta a S3.
  4. Emite métricas custom a CloudWatch (namespace TFM/Gold).

A diferencia del silver-promoter, NO recibe ningún URI por variable de
entorno: el pipeline silver→gold no es incremental, regenera el gold
entero a partir del silver completo en cada ejecución (idempotente).

Variables de entorno:
  SILVER_DIR    (opcional)  default: s3://tfm-seatcode-silver/dasweltauto/seat
  GOLD_DIR      (opcional)  default: s3://tfm-seatcode-gold/dasweltauto/seat
  CW_NAMESPACE  (opcional)  default: TFM/Gold
  AWS_REGION    (opcional)  default: eu-west-1
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone

import boto3

from processing.silver_to_gold import process

DEFAULT_SILVER_DIR = "s3://tfm-seatcode-silver/dasweltauto/seat"
DEFAULT_GOLD_DIR   = "s3://tfm-seatcode-gold/dasweltauto/seat"
DEFAULT_NAMESPACE  = "TFM/Gold"


def emit_metric(cw, namespace: str, name: str, value: float, unit: str = "Count") -> None:
    try:
        cw.put_metric_data(
            Namespace=namespace,
            MetricData=[{
                "MetricName": name,
                "Value":      float(value),
                "Unit":       unit,
                "Timestamp":  datetime.now(timezone.utc),
            }],
        )
    except Exception as e:
        print(f"[WARN] no se pudo emitir métrica '{name}': {e}", file=sys.stderr)


def main() -> int:
    silver_dir = os.environ.get("SILVER_DIR", DEFAULT_SILVER_DIR).strip()
    gold_dir   = os.environ.get("GOLD_DIR",   DEFAULT_GOLD_DIR).strip()
    namespace  = os.environ.get("CW_NAMESPACE", DEFAULT_NAMESPACE).strip()
    region     = os.environ.get("AWS_REGION", "eu-west-1").strip()

    print("=" * 60)
    print(f" gold-promoter")
    print(f" silver: {silver_dir}")
    print(f" gold:   {gold_dir}")
    print(f" region: {region}")
    print("=" * 60)

    cw = boto3.client("cloudwatch", region_name=region)
    start = datetime.now(timezone.utc)

    try:
        result = process(silver_dir, gold_dir, dry_run=False)
    except Exception as e:
        duracion = (datetime.now(timezone.utc) - start).total_seconds()
        emit_metric(cw, namespace, "PromotionFailed",          1)
        emit_metric(cw, namespace, "PromotionDurationSeconds", duracion, "Seconds")
        print(f"\nERROR en pipeline: {e}", file=sys.stderr)
        raise

    duracion = (datetime.now(timezone.utc) - start).total_seconds()

    # ── Métricas custom para CloudWatch ───────────────────────────────
    emit_metric(cw, namespace, "PromotionSucceeded",        1)
    emit_metric(cw, namespace, "PromotionDurationSeconds",  duracion, "Seconds")
    emit_metric(cw, namespace, "GoldCatalogoFilas",         result["n_catalogo"])
    emit_metric(cw, namespace, "GoldFichaFilas",            result["n_fichas"])
    emit_metric(cw, namespace, "GoldTaxonomiaValores",      result["n_taxonomia"])

    print(f"\n[gold-promoter] OK en {duracion:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
