"""refresh_chatbot.py — Refresca el catálogo local del chatbot en un comando.

El gold de S3 se regenera automáticamente cada lunes (gold-promoter event-driven),
pero la demo local lee de `data/gold/` y el índice FAISS de `data/faiss_index/`.
Este script encadena los dos pasos necesarios para poner la demo al día:

  1. Sincroniza el gold de S3 hacia data/gold/ (rápido).
  2. Reconstruye el índice FAISS desde gold_ficha_vehiculo (usa Ollama local).

Requisitos para el reindex: el daemon de Ollama en marcha y el modelo de
embeddings descargado.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT      = Path(__file__).resolve().parent.parent
GOLD_S3   = "s3://tfm-seatcode-gold/dasweltauto/seat/"
GOLD_DIR  = ROOT / "data" / "gold"
REGION    = "eu-west-1"


def _run(cmd: list[str]) -> int:
    print(f"\n$ {' '.join(cmd)}")
    return subprocess.call(cmd)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--solo-sync", action="store_true",
                   help="Solo descargar el gold de S3, sin reconstruir el índice FAISS.")
    p.add_argument("--no-verify-ssl", action="store_true",
                   help="Pasa --no-verify-ssl al AWS CLI (entornos con verificación TLS problemática).")
    p.add_argument("--force", action="store_true",
                   help="Reconstruir FAISS aunque el gold no haya cambiado (por defecto: solo si cambió).")
    args = p.parse_args()

    GOLD_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Sync del gold de S3 ────────────────────────────────────────────
    print("=" * 60)
    print(" [1/2] Sincronizando gold de S3 → data/gold/")
    print("=" * 60)
    sync_cmd = ["aws", "s3", "sync", GOLD_S3, str(GOLD_DIR), "--region", REGION]
    if args.no_verify_ssl:
        sync_cmd.append("--no-verify-ssl")
    if _run(sync_cmd) != 0:
        print("\nERROR: el `aws s3 sync` falló. ¿Credenciales / SSL?", file=sys.stderr)
        return 1

    if args.solo_sync:
        print("\n[OK] Gold sincronizado. (--solo-sync: no se reconstruye FAISS).")
        return 0

    # ── 2. Rebuild del índice FAISS (solo si el gold cambió, salvo --force) ─
    print("\n" + "=" * 60)
    print(" [2/2] Índice FAISS" + ("" if args.force else " (solo si el gold cambió)"))
    print("=" * 60)
    idx_cmd = [sys.executable, "-m", "rag.indexer"]
    if not args.force:
        idx_cmd.append("--if-changed")
    rc = _run(idx_cmd)
    if rc != 0:
        print("\nERROR: el rebuild de FAISS falló. ¿Daemon de Ollama + bge-m3?", file=sys.stderr)
        return 1

    print("\n[OK] Chatbot local refrescado: gold + índice FAISS al día.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
