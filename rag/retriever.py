"""
retriever.py — Carga el índice FAISS y provee búsqueda semántica.

Uso como módulo:
    from rag.retriever import Retriever
    r = Retriever()
    docs = r.search("SUV eléctrico barato", k=5)

Uso directo (test rápido):
    python -m rag.retriever "busco un SEAT León diésel por menos de 15000 euros"
"""

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L30   class Retriever()  — Búsqueda semántica sobre el índice FAISS de vehículos.
#     L33   def   __init__()
#     L41   def   _embed()
#     L46   def   search()  — Devuelve los k documentos más relevantes con su metadata.
#   L60   def   main()
# ╚═══ fin del índice ═══

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import faiss
import numpy as np

from rag.embeddings import embed_texts, embed_model_name

_HERE = Path(__file__).resolve().parent
ROOT  = _HERE.parent

DEFAULT_INDEX_DIR = str(ROOT / "data" / "faiss_index")
EMBEDDING_MODEL   = embed_model_name()


class Retriever:
    """Búsqueda semántica sobre el índice FAISS de vehículos."""

    def __init__(self, index_dir: str = DEFAULT_INDEX_DIR):
        idx_path  = Path(index_dir) / "index.faiss"
        meta_path = Path(index_dir) / "metadata.pkl"
        self._index    = faiss.read_index(str(idx_path))
        with open(meta_path, "rb") as f:
            self._metadata: list[dict] = pickle.load(f)
        print(f"Índice FAISS cargado: {self._index.ntotal} vectores")

    def _embed(self, query: str) -> np.ndarray:
        vec = embed_texts([query])
        faiss.normalize_L2(vec)
        return vec

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Devuelve los k documentos más relevantes con su metadata."""
        vec          = self._embed(query)
        scores, idxs = self._index.search(vec, k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            meta = dict(self._metadata[idx])
            meta["_score"] = float(score)
            results.append(meta)
        return results


def main() -> int:
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "SUV automático por menos de 20000 euros"
    k     = 5

    print(f"\n=== RAG Retriever — test ===")
    print(f"Query: \"{query}\"\n")

    r    = Retriever()
    hits = r.search(query, k=k)

    for i, doc in enumerate(hits, 1):
        modelo = doc.get("modelo", "?")
        mat    = doc.get("matricula", "?")
        precio = doc.get("precio_eur")
        precio_str = f"{int(precio):,}".replace(",", ".") + " EUR" if precio else "?"
        score  = doc.get("_score", 0)
        print(f"  [{i}] {modelo:30s} | {mat} | {precio_str:>12s} | score={score:.4f}")
        texto = doc.get("texto", "")
        print(f"       {texto[:150]}…\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
