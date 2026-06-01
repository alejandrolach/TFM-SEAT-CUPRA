"""
indexer.py — Construye el índice FAISS a partir de gold_ficha_vehiculo.

Lee documento_texto de cada coche activo (SEAT/CUPRA), genera embeddings
con bge-m3 vía Ollama local (localhost:11434), y persiste el índice en
data/faiss_index/.

Prereqs:
    ollama pull bge-m3

Uso:
    python -m rag.indexer
    python -m rag.indexer --gold-dir data/gold --index-dir data/faiss_index
    python -m rag.indexer --dry-run   # muestra stats sin embeddear
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import faiss
import numpy as np
import ollama
import pandas as pd

_HERE = Path(__file__).resolve().parent
ROOT  = _HERE.parent

DEFAULT_GOLD_DIR  = str(ROOT / "data" / "gold")
DEFAULT_INDEX_DIR = str(ROOT / "data" / "faiss_index")

EMBEDDING_MODEL = "bge-m3"
BATCH_SIZE      = 50  # documentos por llamada a ollama.embed()


# ─── Estructuras de datos ──────────────────────────────────────────────────────

def load_fichas(gold_dir: str) -> pd.DataFrame:
    path = Path(gold_dir) / "gold_ficha_vehiculo.parquet"
    df = pd.read_parquet(path)
    print(f"  {len(df)} fichas leídas de {path}")
    return df


def build_metadata(df: pd.DataFrame) -> list[dict]:
    """Extrae metadata estructurada para cada documento."""
    metas = []
    for _, row in df.iterrows():
        meta: dict = {}
        if pd.notna(row.get("documento_meta")):
            try:
                meta = json.loads(row["documento_meta"])
            except Exception:
                pass
        meta["matricula"]     = row["matricula"]
        meta["url"]           = row.get("url")
        meta["dias_en_venta"] = row.get("dias_en_venta")
        meta["texto"]         = row["documento_texto"]
        metas.append(meta)
    return metas


# ─── Embeddings ───────────────────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> np.ndarray:
    """Genera embeddings para una lista de textos usando ollama local."""
    response = ollama.embed(model=EMBEDDING_MODEL, input=texts)
    return np.array(response.embeddings, dtype=np.float32)


def embed_all(texts: list[str]) -> np.ndarray:
    """Embeddea todos los textos en batches, con progreso."""
    total     = len(texts)
    n_batches = (total - 1) // BATCH_SIZE + 1
    all_vecs: list[np.ndarray] = []

    for i in range(0, total, BATCH_SIZE):
        batch     = texts[i : i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        done      = min(i + BATCH_SIZE, total)
        print(f"  [{batch_num:3d}/{n_batches}] docs {i+1:4d}–{done:4d}…", end=" ", flush=True)
        vecs = embed_texts(batch)
        all_vecs.append(vecs)
        print(f"OK  shape={vecs.shape}")

    return np.vstack(all_vecs)


# ─── Índice FAISS ─────────────────────────────────────────────────────────────

def build_and_save_index(
    vectors:  np.ndarray,
    metadata: list[dict],
    index_dir: str,
) -> None:
    dim   = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(dim)  # Inner Product (cosine sobre vectores normalizados)
    index.add(vectors)

    out = Path(index_dir)
    out.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(out / "index.faiss"))
    with open(out / "metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)

    print(f"\n  OK  Índice FAISS guardado en {index_dir}")
    print(f"      {index.ntotal} vectores × {dim} dimensiones")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gold-dir",  default=DEFAULT_GOLD_DIR)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--dry-run",   action="store_true")
    args = p.parse_args()

    print(f"\n=== RAG Indexer — {EMBEDDING_MODEL} ===")
    print(f"Gold:  {args.gold_dir}")
    print(f"Index: {args.index_dir}\n")

    df     = load_fichas(args.gold_dir)
    texts  = df["documento_texto"].tolist()
    metas  = build_metadata(df)

    if args.dry_run:
        print(f"[DRY RUN] {len(texts)} documentos. Muestra del primero:")
        print(f"  {texts[0][:300]}…")
        print(f"  metadata keys: {list(metas[0].keys())}")
        print("\n[DRY RUN] No se generan embeddings.\n")
        return 0

    print(f"  Generando embeddings ({len(texts)} docs, modelo {EMBEDDING_MODEL})…\n")
    vectors = embed_all(texts)
    print(f"\n  Matriz de vectores: {vectors.shape}")

    build_and_save_index(vectors, metas, args.index_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
