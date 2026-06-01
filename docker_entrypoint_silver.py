"""
docker_entrypoint_silver.py — Entrypoint para la task ECS Fargate
`tfm-silver-promoter`.

Disparada por una regla EventBridge cuando S3 ObjectCreated en
`s3://tfm-seatcode-bronze/dasweltauto/seat/*/.parquet`. La regla pasa
en el evento la URI del parquet recién subido, que llega aquí vía la
variable de entorno `BRONZE_URI` (override de containerOverrides en
RunTask).

El script:
  1. Lee el parquet bronze de S3.
  2. Lee el silver actual de S3 (las 6 tablas).
  3. Aplica el pipeline `bronze_to_silver_v2.process(...)`.
  4. Escribe el silver actualizado de vuelta a S3.
  5. Emite métricas custom a CloudWatch (TFM/Silver namespace) para
     poder construir dashboards y alarmas (cobertura, churn, duración).

Variables de entorno:
  BRONZE_URI         (obligatoria)  e.g. s3://tfm-seatcode-bronze/dasweltauto/seat/2026/05/25/coches_seat_*.parquet
  SILVER_DIR         (opcional)     default: s3://tfm-seatcode-silver/dasweltauto/seat
  CW_NAMESPACE       (opcional)     default: TFM/Silver
  AWS_REGION         (opcional)     default: eu-west-1
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone

import boto3

from processing.bronze_to_silver_v2 import process

DEFAULT_SILVER_DIR = "s3://tfm-seatcode-silver/dasweltauto/seat"
DEFAULT_NAMESPACE  = "TFM/Silver"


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
    bronze_uri = os.environ.get("BRONZE_URI", "").strip()
    silver_dir = os.environ.get("SILVER_DIR", DEFAULT_SILVER_DIR).strip()
    namespace  = os.environ.get("CW_NAMESPACE", DEFAULT_NAMESPACE).strip()
    region     = os.environ.get("AWS_REGION", "eu-west-1").strip()

    # Guardrail anti-scrape-parcial (ver incidente 01/06/2026). Si el lote
    # limpio es < max(MIN_FILAS_ABS, MIN_FILAS_RATIO × activos_previos) se
    # rechaza la promoción para no corromper el estado bueno.
    min_filas_abs   = int(os.environ.get("SILVER_MIN_FILAS_ABS", "2000"))
    min_filas_ratio = float(os.environ.get("SILVER_MIN_FILAS_RATIO", "0.5"))

    if not bronze_uri:
        print("ERROR: variable BRONZE_URI no definida", file=sys.stderr)
        return 2

    print("=" * 60)
    print(f" silver-promoter")
    print(f" bronze: {bronze_uri}")
    print(f" silver: {silver_dir}")
    print(f" region: {region}")
    print("=" * 60)

    cw = boto3.client("cloudwatch", region_name=region)
    start = datetime.now(timezone.utc)

    try:
        result = process(
            bronze_uri, silver_dir, dry_run=False,
            min_filas_abs=min_filas_abs, min_filas_ratio=min_filas_ratio,
        )
    except Exception as e:
        duracion = (datetime.now(timezone.utc) - start).total_seconds()
        emit_metric(cw, namespace, "PromotionFailed",          1)
        emit_metric(cw, namespace, "PromotionDurationSeconds", duracion, "Seconds")
        print(f"\nERROR en pipeline: {e}", file=sys.stderr)
        raise

    duracion = (datetime.now(timezone.utc) - start).total_seconds()

    # ── Guardrail: el lote era demasiado pequeño, NO se escribió silver ──
    # No es un fallo (exit 0) pero tampoco un éxito de promoción: emitimos
    # una métrica propia para alarmar sin marcar la task como fallida y sin
    # disparar el gold-promoter (que escucha el PUT de vehiculo_lifecycle).
    if result.get("skipped"):
        emit_metric(cw, namespace, "PromotionSkipped",          1)
        emit_metric(cw, namespace, "PromotionDurationSeconds",  duracion, "Seconds")
        emit_metric(cw, namespace, "BronzeFilasLimpias",        result["n_bronze_clean"])
        print(f"\n[silver-promoter] PROMOCION OMITIDA en {duracion:.1f}s")
        print(f"  {result['skip_reason']}")
        return 0

    stats = result["stats"]

    # ── Métricas custom para CloudWatch ───────────────────────────────
    emit_metric(cw, namespace, "PromotionSucceeded",                    1)
    emit_metric(cw, namespace, "PromotionDurationSeconds",              duracion, "Seconds")
    emit_metric(cw, namespace, "BronzeFilasLimpias",                    result["n_bronze_clean"])

    emit_metric(cw, namespace, "VehiculoInsertadosNuevos",              stats["vehiculo"]["insertados_nuevos"])
    emit_metric(cw, namespace, "VehiculoVersionadosPorCambio",          stats["vehiculo"]["versionados_por_cambio"])
    emit_metric(cw, namespace, "VehiculoSinCambios",                    stats["vehiculo"]["sin_cambios"])

    emit_metric(cw, namespace, "EspecificacionesVersionadosPorCambio",  stats["especificaciones_tecnicas"]["versionados_por_cambio"])

    emit_metric(cw, namespace, "OfertaComercialAniadidas",              stats["oferta_comercial"]["añadidas"])
    emit_metric(cw, namespace, "OfertaComercialDuplicadasDescartadas",  stats["oferta_comercial"]["duplicadas_descartadas"])

    emit_metric(cw, namespace, "LifecycleInsertadas",                   stats["vehiculo_lifecycle"]["insertadas"])
    emit_metric(cw, namespace, "LifecycleDesactivadas",                 stats["vehiculo_lifecycle"]["desactivadas"])
    emit_metric(cw, namespace, "LifecycleTotalAcumulado",               stats["vehiculo_lifecycle"]["total"])

    print(f"\n[silver-promoter] OK en {duracion:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
