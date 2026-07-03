"""
embeddings.py — Adaptador de embeddings con switch de proveedor.

Permite cambiar el modelo de embeddings con una variable de entorno, sin tocar
el indexer ni el retriever (análogo a agents/llm.py para el LLM):

    EMBED_PROVIDER=ollama   (por defecto)  → bge-m3 vía Ollama local (localhost:11434)
    EMBED_PROVIDER=bedrock                 → Amazon Titan Text Embeddings v2 (serverless)

Variables de entorno relevantes:
    EMBED_PROVIDER        ollama | bedrock           (default: ollama)
    OLLAMA_EMBED_MODEL    modelo Ollama              (default: bge-m3)
    BEDROCK_EMBED_MODEL   modelo Bedrock             (default: amazon.titan-embed-text-v2:0)
    BEDROCK_REGION        región AWS de Bedrock      (default: AWS_REGION o eu-west-1)
    EMBED_DIM             dimensiones del vector     (default: 1024)

Interfaz pública (la usan rag/indexer.py y rag/retriever.py):
    embed_texts(texts: list[str]) -> np.ndarray   # (N, EMBED_DIM), float32, SIN normalizar
    embed_model_name() -> str                     # nombre del modelo activo (para la firma del índice)

Nota de consistencia: el índice y la consulta DEBEN usar el mismo modelo. La firma
del índice (index_meta.json) guarda embed_model_name(), de modo que reconstruir con
otro proveedor se detecta como "cambio" y no se mezclan vectores de modelos distintos.
La normalización L2 (para usar IndexFlatIP ≈ coseno) la siguen haciendo el indexer y
el retriever, igual que antes; aquí devolvemos los vectores crudos.
"""

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L44   def   embed_model_name()  — Identificador del modelo de embeddings activo (va a la firma d
#   L53   def   _embed_ollama()
#   L64   def   _get_bedrock()  — Cliente bedrock-runtime cacheado. SSL: con Avast sin escaneo H
#   L73   def   _embed_bedrock()  — Titan Text Embeddings v2: una llamada por texto (no tiene batc
#   L91   def   embed_texts()  — Genera embeddings (N, EMBED_DIM) float32 SIN normalizar, según
# ╚═══ fin del índice ═══

from __future__ import annotations

import json
import os

import numpy as np
from dotenv import load_dotenv

load_dotenv()

EMBED_PROVIDER      = os.getenv("EMBED_PROVIDER", "ollama").lower()
OLLAMA_EMBED_MODEL  = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3")
BEDROCK_EMBED_MODEL = os.getenv("BEDROCK_EMBED_MODEL", "amazon.titan-embed-text-v2:0")
BEDROCK_REGION      = os.getenv("BEDROCK_REGION", os.getenv("AWS_REGION", "eu-west-1"))
EMBED_DIM           = int(os.getenv("EMBED_DIM", "1024"))


def embed_model_name() -> str:
    """Identificador del modelo de embeddings activo (va a la firma del índice)."""
    if EMBED_PROVIDER == "bedrock":
        return BEDROCK_EMBED_MODEL
    return OLLAMA_EMBED_MODEL


# ─── Proveedor: Ollama (bge-m3 local) ───────────────────────────────────────────

def _embed_ollama(texts: list[str]) -> np.ndarray:
    import ollama
    resp = ollama.embed(model=OLLAMA_EMBED_MODEL, input=texts)
    return np.array(resp.embeddings, dtype=np.float32)


# ─── Proveedor: Amazon Bedrock Titan ────────────────────────────────────────────

_bedrock_client = None


def _get_bedrock():
    """Cliente bedrock-runtime cacheado. SSL: con Avast sin escaneo HTTPS, verify=True."""
    global _bedrock_client
    if _bedrock_client is None:
        import boto3
        _bedrock_client = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)
    return _bedrock_client


def _embed_bedrock(texts: list[str]) -> np.ndarray:
    """Titan Text Embeddings v2: una llamada por texto (no tiene batch API)."""
    client = _get_bedrock()
    vecs: list[list[float]] = []
    for t in texts:
        body = json.dumps({
            "inputText":  t,
            "dimensions": EMBED_DIM,
            "normalize":  False,   # normalizamos con faiss.normalize_L2 fuera, como bge-m3
        })
        resp = client.invoke_model(modelId=BEDROCK_EMBED_MODEL, body=body)
        out  = json.loads(resp["body"].read())
        vecs.append(out["embedding"])
    return np.array(vecs, dtype=np.float32)


# ─── Interfaz pública ───────────────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> np.ndarray:
    """Genera embeddings (N, EMBED_DIM) float32 SIN normalizar, según EMBED_PROVIDER."""
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    if EMBED_PROVIDER == "bedrock":
        return _embed_bedrock(texts)
    return _embed_ollama(texts)
