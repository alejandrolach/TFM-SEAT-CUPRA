"""
docker_entrypoint_indexer.py — Entrypoint de la task ECS `tfm-rag-indexer`.

Regenera el índice FAISS con embeddings **Titan** (Bedrock) a partir del gold de
S3 y sube el índice resultante de vuelta a S3. Se dispara event-driven cuando el
gold-promoter escribe `gold_ficha_vehiculo.parquet` (mismo patrón que silver/gold
promoter). Cierra la automatización end-to-end de la capa de conocimiento en cloud.

Flujo:
  1. Descarga gold_ficha_vehiculo.parquet de s3://<GOLD_BUCKET>/<GOLD_PREFIX>/
  2. Ejecuta rag.indexer (EMBED_PROVIDER=bedrock → Titan) en un dir temporal
  3. Sube index.faiss + metadata.pkl + index_meta.json a
     s3://<GOLD_BUCKET>/<VECTOR_STORE_PREFIX>/
  4. Emite métricas CloudWatch en el namespace TFM/RAG

Variables de entorno (con defaults):
  GOLD_BUCKET           tfm-seatcode-gold
  GOLD_PREFIX           dasweltauto/seat
  VECTOR_STORE_PREFIX   dasweltauto/seat/vector_store
  AWS_REGION            eu-west-1
  EMBED_PROVIDER        bedrock (forzado aquí)
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile
import time

import boto3

GOLD_BUCKET = os.getenv("GOLD_BUCKET", "tfm-seatcode-gold")
GOLD_PREFIX = os.getenv("GOLD_PREFIX", "dasweltauto/seat")
VS_PREFIX   = os.getenv("VECTOR_STORE_PREFIX", "dasweltauto/seat/vector_store")
REGION      = os.getenv("AWS_REGION", "eu-west-1")

FICHA   = "gold_ficha_vehiculo.parquet"
OUTPUTS = ["index.faiss", "metadata.pkl", "index_meta.json"]


def _put_metric(cw, name: str, value: float, unit: str = "Count") -> None:
    try:
        cw.put_metric_data(Namespace="TFM/RAG", MetricData=[
            {"MetricName": name, "Value": value, "Unit": unit}])
    except Exception as e:  # la métrica no debe tumbar el job
        print(f"[warn] no se pudo emitir métrica {name}: {e}")


def main() -> int:
    t0 = time.time()
    s3 = boto3.client("s3", region_name=REGION)
    cw = boto3.client("cloudwatch", region_name=REGION)

    tmp       = pathlib.Path(tempfile.mkdtemp())
    gold_dir  = tmp / "gold";  gold_dir.mkdir()
    index_dir = tmp / "index"; index_dir.mkdir()

    try:
        # 1. Descargar el gold que alimenta el índice
        key = f"{GOLD_PREFIX}/{FICHA}"
        print(f"Descargando s3://{GOLD_BUCKET}/{key} …")
        s3.download_file(GOLD_BUCKET, key, str(gold_dir / FICHA))

        # 2. Reindexar con Titan (reutiliza rag.indexer; el adaptador usa Bedrock)
        env = {**os.environ, "EMBED_PROVIDER": "bedrock", "BEDROCK_REGION": REGION}
        print("Generando índice FAISS con Titan…")
        subprocess.run(
            [sys.executable, "-m", "rag.indexer",
             "--gold-dir", str(gold_dir), "--index-dir", str(index_dir)],
            check=True, env=env,
        )

        # 3. Subir el índice a S3
        for fn in OUTPUTS:
            dst = f"{VS_PREFIX}/{fn}"
            print(f"Subiendo s3://{GOLD_BUCKET}/{dst}")
            s3.upload_file(str(index_dir / fn), GOLD_BUCKET, dst)

        dur = time.time() - t0
        _put_metric(cw, "IndexerSucceeded", 1)
        _put_metric(cw, "IndexerDurationSeconds", dur, "Seconds")
        print(f"OK — índice regenerado y subido en {dur:.0f}s a "
              f"s3://{GOLD_BUCKET}/{VS_PREFIX}/")
        return 0

    except Exception as e:
        _put_metric(cw, "IndexerFailed", 1)
        print(f"ERROR en el indexer: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
