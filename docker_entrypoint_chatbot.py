"""
docker_entrypoint_chatbot.py — Arranque del contenedor del chatbot.

Antes de lanzar Streamlit, sincroniza desde S3 el **gold** (catálogo, fichas,
métricas, taxonomía) y el **índice FAISS** que el indexer event-driven
(tfm-rag-indexer) deja en s3://<GOLD_BUCKET>/<VECTOR_STORE_PREFIX>/. Así el
chatbot usa siempre el último índice (Titan) generado tras el gold más reciente,
en vez del que viene horneado en la imagen.

Es robusto: si el sync falla (sin permisos, sin red, índice aún no en S3) o
SYNC_FROM_S3=false, usa los datos **horneados** en la imagen como fallback y
arranca igual. En local (sin credenciales AWS) basta con SYNC_FROM_S3=false.

Variables (con defaults):
    SYNC_FROM_S3          true | false   (default: true)
    GOLD_BUCKET           tfm-seatcode-gold
    GOLD_PREFIX           dasweltauto/seat
    VECTOR_STORE_PREFIX   dasweltauto/seat/vector_store
    AWS_REGION            eu-west-1
"""
from __future__ import annotations

import os
import sys

GOLD_BUCKET = os.getenv("GOLD_BUCKET", "tfm-seatcode-gold")
GOLD_PREFIX = os.getenv("GOLD_PREFIX", "dasweltauto/seat")
VS_PREFIX   = os.getenv("VECTOR_STORE_PREFIX", "dasweltauto/seat/vector_store")
REGION      = os.getenv("AWS_REGION", "eu-west-1")
SYNC        = os.getenv("SYNC_FROM_S3", "true").lower() == "true"

GOLD_DIR  = "/app/data/gold"
INDEX_DIR = "/app/data/faiss_index"

GOLD_FILES = [
    "gold_catalogo_estructurado.parquet",
    "gold_ficha_vehiculo.parquet",
    "gold_metricas_mercado.parquet",
    "gold_taxonomia.parquet",
]
INDEX_FILES = ["index.faiss", "metadata.pkl", "index_meta.json"]


def _sync_from_s3() -> None:
    import boto3
    s3 = boto3.client("s3", region_name=REGION)
    for fn in GOLD_FILES:
        s3.download_file(GOLD_BUCKET, f"{GOLD_PREFIX}/{fn}", f"{GOLD_DIR}/{fn}")
    for fn in INDEX_FILES:
        s3.download_file(GOLD_BUCKET, f"{VS_PREFIX}/{fn}", f"{INDEX_DIR}/{fn}")


def main() -> None:
    if SYNC:
        try:
            print("Sincronizando gold + índice FAISS desde S3…", flush=True)
            _sync_from_s3()
            print(f"OK — datos frescos de s3://{GOLD_BUCKET}/{GOLD_PREFIX}/ "
                  f"y .../{VS_PREFIX.split('/')[-1]}/", flush=True)
        except Exception as e:
            print(f"[warn] sync desde S3 falló ({type(e).__name__}: {e}); "
                  f"uso los datos horneados en la imagen.", file=sys.stderr, flush=True)
    else:
        print("SYNC_FROM_S3=false → uso los datos horneados en la imagen.", flush=True)

    # Reemplaza el proceso por Streamlit (PID 1 correcto en el contenedor).
    os.execvp("streamlit", [
        "streamlit", "run", "frontend/app.py",
        "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true",
    ])


if __name__ == "__main__":
    main()
