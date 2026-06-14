"""Evaluador del golden set de NLU (evaluation/golden_nlu.yaml).

Mide cuánto acierta el Interpretador (agents/interpretador.py) al extraer filtros
estructurados de lenguaje natural. Métricas estándar de dialogue state tracking / NLU:
  - Joint accuracy (exact match): % de casos donde TODOS los slots son exactamente
    los esperados (ni de más ni de menos). Métrica dura y la más informativa.
  - Slot precision / recall / F1: a nivel de pares (campo, valor).
  - Acierto por campo: para diagnosticar qué slots falla más el LLM.

Genera evaluation/resultados_nlu.{json,md} (citable en el cap. 6 del TFM).

Uso:
    set PYTHONPATH=D:\\TFM\\TFM
    venv\\Scripts\\python.exe scripts\\evaluar_nlu.py
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.interpretador import Interpretador, LLM_MODEL  # noqa: E402

# Campos que el Interpretador (LLM) NO produce (los rellenan las reglas de perfilado):
EXCLUIR = {"texto_libre", "advertencias", "tipo_carroceria_in", "combustible_in"}


def norm(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        return v.strip().lower()
    return v


def obtenido(filtros) -> dict:
    return {k: v for k, v in filtros.como_dict().items() if k not in EXCLUIR}


def main() -> int:
    casos = yaml.safe_load((ROOT / "evaluation" / "golden_nlu.yaml").read_text(encoding="utf-8"))
    interp = Interpretador()

    tp = fp = fn = 0
    exactos = 0
    filas = []
    campo_stats: dict[str, list[int]] = {}   # campo -> [aciertos, total_esperado]

    for caso in casos:
        esp_raw = caso.get("esperado") or {}
        esp = {k: norm(v) for k, v in esp_raw.items()}
        obt_raw = obtenido(interp.interpretar(caso["mensaje"]))
        obt = {k: norm(v) for k, v in obt_raw.items()}

        for k, v in esp.items():
            cs = campo_stats.setdefault(k, [0, 0])
            cs[1] += 1
            if obt.get(k) == v:
                tp += 1
                cs[0] += 1
            else:
                fn += 1
        for k, v in obt.items():
            if esp.get(k) != v:
                fp += 1

        exact = (esp == obt)
        exactos += int(exact)
        falt = {k: esp_raw.get(k) for k in esp if obt.get(k) != esp[k]}
        sob = {k: obt_raw.get(k) for k in obt if esp.get(k) != obt[k]}
        filas.append({"id": caso["id"], "exacto": exact, "esperaba": falt, "obtuvo": sob})
        print(f"  {'✅' if exact else '❌'} {caso['id']:28s}"
              + ("" if exact else f" | esperaba {falt} | obtuvo {sob}"))

    n = len(casos)
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    joint = exactos / n if n else 0.0

    print(f"\n{'='*60}")
    print(f"  Casos:            {n}")
    print(f"  Joint accuracy:   {joint:.3f}  ({exactos}/{n} exactos)")
    print(f"  Slot precision:   {prec:.3f}")
    print(f"  Slot recall:      {rec:.3f}")
    print(f"  Slot F1:          {f1:.3f}")
    print(f"  (TP={tp}, FP={fp}, FN={fn})")

    # ── Guardar resultados (json + md) ──────────────────────────────────────────
    resumen = {
        "fecha": str(date.today()), "modelo": LLM_MODEL, "n_casos": n,
        "joint_accuracy": round(joint, 4), "slot_precision": round(prec, 4),
        "slot_recall": round(rec, 4), "slot_f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn,
        "por_campo": {k: {"aciertos": a, "total": t} for k, (a, t) in sorted(campo_stats.items())},
        "casos": filas,
    }
    (ROOT / "evaluation" / "resultados_nlu.json").write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")

    lineas = [
        "# Evaluación de NLU — extracción de filtros del Interpretador", "",
        f"- **Fecha:** {date.today()}", f"- **Modelo (LLM):** `{LLM_MODEL}`",
        f"- **Casos:** {n}", "",
        "## Métricas globales", "",
        "| Métrica | Valor |", "|---|---|",
        f"| **Joint accuracy** (caso exacto) | **{joint:.3f}** ({exactos}/{n}) |",
        f"| Slot precision | {prec:.3f} |",
        f"| Slot recall | {rec:.3f} |",
        f"| Slot F1 | {f1:.3f} |",
        "", "## Acierto por campo", "", "| Campo | Aciertos / total |", "|---|---|",
    ]
    for k, (a, t) in sorted(campo_stats.items()):
        lineas.append(f"| `{k}` | {a}/{t} |")
    fallidos = [f for f in filas if not f["exacto"]]
    lineas += ["", f"## Casos fallidos ({len(fallidos)})", ""]
    if fallidos:
        lineas += ["| Caso | Esperaba (no logrado) | Obtuvo (de más / mal) |", "|---|---|---|"]
        for f in fallidos:
            lineas.append(f"| `{f['id']}` | {f['esperaba'] or '—'} | {f['obtuvo'] or '—'} |")
    else:
        lineas.append("Ninguno: joint accuracy = 1.0 🎉")
    (ROOT / "evaluation" / "resultados_nlu.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")

    print(f"\n  Guardado: evaluation/resultados_nlu.json y .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
