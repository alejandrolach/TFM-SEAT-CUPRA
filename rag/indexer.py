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

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L44   def   load_fichas()
#   L51   def   gold_signature()  — Firma del contenido del gold que alimenta el índice. Cambia si
#   L62   def   read_index_meta()
#   L72   def   write_index_meta()
#   L84   def   build_metadata()  — Extrae metadata estructurada para cada documento.
#   L104  def   embed_all()  — Embeddea todos los textos en batches, con progreso.
#   L124  def   build_and_save_index()
#   L148  def   main()
# ╚═══ fin del índice ═══

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from rag.embeddings import embed_texts, embed_model_name

_HERE = Path(__file__).resolve().parent
ROOT  = _HERE.parent

DEFAULT_GOLD_DIR  = str(ROOT / "data" / "gold")
DEFAULT_INDEX_DIR = str(ROOT / "data" / "faiss_index")

EMBEDDING_MODEL = embed_model_name()  # según EMBED_PROVIDER (ollama=bge-m3 | bedrock=Titan)
BATCH_SIZE      = 50  # documentos por lote de embeddings


# ─── Estructuras de datos ──────────────────────────────────────────────────────

def load_fichas(gold_dir: str) -> pd.DataFrame:
    path = Path(gold_dir) / "gold_ficha_vehiculo.parquet"
    df = pd.read_parquet(path)
    print(f"  {len(df)} fichas leídas de {path}")
    return df


def gold_signature(df: pd.DataFrame) -> dict:
    """Firma del contenido del gold que alimenta el índice. Cambia si se añaden,
    eliminan o modifican fichas (hash de matrícula + texto narrado). Permite
    detectar si el índice está al día sin reconstruirlo."""
    pares = sorted(
        f"{m}|{t}" for m, t in zip(df["matricula"].astype(str), df["documento_texto"].astype(str))
    )
    h = hashlib.sha256("\n".join(pares).encode("utf-8")).hexdigest()
    return {"n_docs": len(df), "fichas_hash": h, "embed_model": EMBEDDING_MODEL}


def read_index_meta(index_dir: str) -> dict | None:
    p = Path(index_dir) / "index_meta.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_index_meta(index_dir: str, sig: dict, n_vectors: int) -> None:
    out = Path(index_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        **sig,
        "n_vectors":  n_vectors,
        "built_at":   datetime.now(timezone.utc).isoformat(),
    }
    (out / "index_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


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
    p.add_argument("--if-changed", action="store_true",
                   help="Reconstruir solo si el gold cambió respecto a index_meta.json.")
    p.add_argument("--sync-meta", action="store_true",
                   help="Escribir index_meta.json para el índice EXISTENTE sin reconstruir "
                        "(marca el índice actual como al día con el gold actual).")
    args = p.parse_args()

    print(f"\n=== RAG Indexer — {EMBEDDING_MODEL} ===")
    print(f"Gold:  {args.gold_dir}")
    print(f"Index: {args.index_dir}\n")

    df     = load_fichas(args.gold_dir)
    texts  = df["documento_texto"].tolist()
    metas  = build_metadata(df)
    sig    = gold_signature(df)

    # --sync-meta: marca el índice existente como al día sin reconstruir.
    if args.sync_meta:
        write_index_meta(args.index_dir, sig, len(metas))
        print(f"  index_meta.json escrito (n_docs={sig['n_docs']}, "
              f"modelo={sig['embed_model']}). Índice marcado como al día.")
        return 0

    # --if-changed: salta el rebuild si el gold no cambió.
    if args.if_changed:
        prev = read_index_meta(args.index_dir)
        if prev and all(prev.get(k) == sig[k] for k in ("n_docs", "fichas_hash", "embed_model")):
            print(f"  Índice AL DÍA ({sig['n_docs']} docs, hash coincide). "
                  f"No se reconstruye.")
            return 0
        motivo = "no hay index_meta.json" if not prev else "el gold cambió"
        print(f"  Reconstrucción necesaria ({motivo}).")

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
    write_index_meta(args.index_dir, sig, len(metas))
    print(f"  index_meta.json actualizado (n_docs={sig['n_docs']}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
