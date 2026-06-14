"""
evaluar_guiada_vs_oneshot.py — Experimento de evaluación: captura de filtros
GUIADA (perfilado conversacional) vs ONE-SHOT (Interpretador LLM solo).

Pregunta de investigación (cap. 6 de la memoria):
    ¿La capa de perfilado conversacional (traducción por REGLAS de necesidad→filtro)
    captura filtros más correctos/completos que la extracción ONE-SHOT del LLM, y eso
    se traduce en mejor recuperación?

Motivación: la evaluación A–G (01/06) concluyó que el cuello de botella del sistema
es el Interpretador/NLU. El rediseño del 06/06 (perfilado) ataca justo eso. Este
experimento lo MIDE.

Dos estrategias comparadas (misma consulta, mismo Buscador pandas):
  - OS (one-shot): filtros = Interpretador.interpretar(consulta).
  - GU (guiada)  : filtros = Interpretador.interpretar(consulta)
                            + traducir_necesidades + enriquecer_filtros (reglas).
    (La parte INTERACTIVA del perfilado —preguntar los slots que faltan— no se puede
     simular sobre consultas de una sola frase sin sesgar; este experimento aísla la
     contribución AUTOMATIZABLE: la traducción por reglas necesidad→filtro.)

Ambas pasan por el MISMO Buscador (pandas puro, sin embeddings) → el experimento es
INDEPENDIENTE del modelo de embeddings y NO hay que repetirlo al migrar a Titan
(bloque 4). Lo que sí cambia con Titan es la evaluación A–G (usa FAISS), no esta.

Métricas:
  1. Recuperación (Buscador estructural vs criterio_relevancia): P@1, P@3, P@5, MRR,
     y tasa de no-respuesta (consultas con 0 resultados).
  2. Calidad del NLU (si la consulta tiene `filtros_esperados`): recall de filtros
     = fracción de filtros esperados que la estrategia captura.

Uso:
    python -m scripts.evaluar_guiada_vs_oneshot
    python -m scripts.evaluar_guiada_vs_oneshot --k 5 --limit 0

Salida:
    - tabla en stdout
    - evaluation/resultados_guiada_vs_oneshot.json
    - evaluation/resultados_guiada_vs_oneshot.md  (citable en la memoria)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yaml

_HERE = Path(__file__).resolve().parent
ROOT  = _HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Reutilizamos métricas y utilidades del evaluador principal.
from scripts.evaluar_recomendador import (
    precision_at_k, reciprocal_rank, consulta_efectiva, N_FUSION,
)

DEFAULT_GOLDEN   = ROOT / "evaluation" / "golden_set.yaml"
DEFAULT_OUT_JSON = ROOT / "evaluation" / "resultados_guiada_vs_oneshot.json"
DEFAULT_OUT_MD   = ROOT / "evaluation" / "resultados_guiada_vs_oneshot.md"
DEFAULT_GOLD     = ROOT / "data" / "gold"


# ─── Calidad del NLU: recall de filtros esperados ───────────────────────────────

def _coincide(got, esperado) -> bool:
    """¿El valor extraído `got` satisface el filtro esperado?"""
    if got is None:
        return False
    if isinstance(got, list):
        objetivo = str(esperado).strip().lower()
        return objetivo in [str(x).strip().lower() for x in got]
    if isinstance(got, str) and isinstance(esperado, str):
        return got.strip().lower() == esperado.strip().lower()
    try:
        return float(got) == float(esperado)
    except (TypeError, ValueError):
        return str(got).strip().lower() == str(esperado).strip().lower()


def filtros_capturados(filtros, esperados: dict | None) -> tuple[int, int]:
    """(nº de filtros esperados capturados, nº de filtros esperados)."""
    if not esperados:
        return 0, 0
    cap = sum(1 for campo, val in esperados.items()
              if _coincide(getattr(filtros, campo, None), val))
    return cap, len(esperados)


# ─── Captura de filtros por estrategia ──────────────────────────────────────────

def _enriquecer(f, consulta):
    """Aplica las reglas de perfilado (necesidad→filtro) sobre una COPIA de f."""
    from agents.perfilado import traducir_necesidades, enriquecer_filtros
    derivados, _ = traducir_necesidades(consulta)
    return enriquecer_filtros(copy.deepcopy(f), derivados)


def capturar_filtros(interp, consulta, consulta_t1):
    """Devuelve (f_os, f_gu) interpretando con el LLM UNA sola vez por turno.

    OS = Interpretador solo; GU = Interpretador + reglas de perfilado. La fusión de
    turnos (refinamiento) replica la lógica del grafo. `_enriquecer` copia f, así que
    f_os (el crudo) no se ve afectado por la enriquecida.
    """
    from agents.grafo import _merge_filtros
    f_raw = interp.interpretar(consulta)                 # 1 llamada al LLM
    if consulta_t1 is None:
        return f_raw, _enriquecer(f_raw, consulta)

    f_raw_1 = interp.interpretar(consulta_t1)            # 1 llamada (solo multi-turno)
    f_os = _merge_filtros(f_raw_1, f_raw) if f_raw.tiene_filtros() else f_raw_1
    g, g1 = _enriquecer(f_raw, consulta), _enriquecer(f_raw_1, consulta_t1)
    f_gu = _merge_filtros(g1, g) if g.tiene_filtros() else g1
    return f_os, f_gu


def _preds(buscador, filtros, k):
    resultado = buscador.buscar(filtros)
    return list(resultado.vehiculos["matricula"].astype(str).head(N_FUSION))[:k]


# ─── Agregación ─────────────────────────────────────────────────────────────────

def _mean(xs):
    return round(sum(xs) / len(xs), 4) if xs else 0.0


def aggregate(rows, k):
    estrategias = ["OS", "GU"]
    metricas = [f"P@{kk}" for kk in (1, 3, 5)] + ["MRR"]
    out = {"global": {e: {} for e in estrategias}, "por_categoria": {}}

    for e in estrategias:
        for m in metricas:
            out["global"][e][m] = _mean([r[e][m] for r in rows])
        out["global"][e]["no_respuesta_pct"] = round(
            100 * sum(1 for r in rows if r[e]["n_pred"] == 0) / max(1, len(rows)), 2)
        # recall de filtros (solo sobre consultas con filtros_esperados)
        con_exp = [r for r in rows if r[e]["n_esperados"] > 0]
        out["global"][e]["filtro_recall"] = _mean(
            [r[e]["n_capturados"] / r[e]["n_esperados"] for r in con_exp])

    cats = defaultdict(list)
    for r in rows:
        cats[r["categoria"]].append(r)
    for cat, rs in cats.items():
        out["por_categoria"][cat] = {"n": len(rs)}
        for e in estrategias:
            out["por_categoria"][cat][e] = {m: _mean([r[e][m] for r in rs]) for m in metricas}
    return out


def tabla_global_md(agg):
    g = agg["global"]
    lines = ["| Estrategia | P@1 | P@3 | P@5 | MRR | Recall filtros | No resp. (%) |",
             "|---|---|---|---|---|---|---|"]
    for label, key in [("One-shot (LLM)", "OS"), ("Guiada (LLM+reglas)", "GU")]:
        m = g[key]
        lines.append(f"| {label} | {m['P@1']:.3f} | {m['P@3']:.3f} | {m['P@5']:.3f} "
                     f"| {m['MRR']:.3f} | {m['filtro_recall']:.3f} | {m['no_respuesta_pct']:.1f} |")
    return "\n".join(lines)


def tabla_categoria_md(agg):
    lines = ["| Categoría | n | OS P@5 | GU P@5 | Δ P@5 | OS MRR | GU MRR |",
             "|---|---|---|---|---|---|---|"]
    for cat in sorted(agg["por_categoria"]):
        d = agg["por_categoria"][cat]
        os_, gu = d["OS"], d["GU"]
        delta = gu["P@5"] - os_["P@5"]
        lines.append(f"| {cat} | {d['n']} | {os_['P@5']:.3f} | {gu['P@5']:.3f} "
                     f"| {delta:+.3f} | {os_['MRR']:.3f} | {gu['MRR']:.3f} |")
    return "\n".join(lines)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--golden",   default=str(DEFAULT_GOLDEN))
    parser.add_argument("--gold-dir", default=str(DEFAULT_GOLD))
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-md",   default=str(DEFAULT_OUT_MD))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    print(f"[1/4] Cargando golden set: {args.golden}")
    with open(args.golden, encoding="utf-8") as f:
        consultas = yaml.safe_load(f)["consultas"]

    print("[2/4] Cargando catálogo y agentes…")
    from agents.interpretador import Interpretador
    from agents.buscador      import Buscador
    df_cat   = pd.read_parquet(Path(args.gold_dir) / "gold_catalogo_estructurado.parquet")
    interp   = Interpretador(gold_dir=args.gold_dir)
    buscador = Buscador(gold_dir=args.gold_dir)

    consultas_eval = [c for c in consultas if c["categoria"] != "general"]
    if args.limit:
        consultas_eval = consultas_eval[: args.limit]
    print(f"      catálogo: {len(df_cat)} coches; {len(consultas_eval)} consultas evaluables")

    print(f"[3/4] Evaluando OS vs GU…")
    K = args.k
    rows = []
    mejoras, empeora = [], []
    t0 = time.time()

    for i, q in enumerate(consultas_eval, 1):
        relevantes = set(df_cat.query(q["criterio_relevancia"])["matricula"].astype(str))
        consulta, consulta_t1 = consulta_efectiva(q)
        esperados = q.get("filtros_esperados") or {}

        try:
            f_os, f_gu = capturar_filtros(interp, consulta, consulta_t1)
        except Exception as e:
            print(f"  [{i:>2}/{len(consultas_eval)}] {q['id']}  ERROR: {type(e).__name__}: {e}")
            continue

        row = {"id": q["id"], "categoria": q["categoria"], "n_relevantes": len(relevantes)}
        for key, filt in (("OS", f_os), ("GU", f_gu)):
            preds = _preds(buscador, filt, K)
            cap, n_exp = filtros_capturados(filt, esperados)
            row[key] = {
                "n_pred": len(preds),
                "P@1": precision_at_k(preds, relevantes, 1),
                "P@3": precision_at_k(preds, relevantes, 3),
                "P@5": precision_at_k(preds, relevantes, 5),
                "MRR": reciprocal_rank(preds, relevantes),
                "n_capturados": cap, "n_esperados": n_exp,
                "filtros": filt.como_dict(),
                "preds": preds,
            }
        rows.append(row)

        d = row["GU"]["P@5"] - row["OS"]["P@5"]
        flag = "  <<< GU mejor" if d > 0 else ("  <<< OS mejor" if d < 0 else "")
        if d > 0: mejoras.append(q["id"])
        elif d < 0: empeora.append(q["id"])
        print(f"  [{i:>2}/{len(consultas_eval)}] {q['id']} ({q['categoria']:13s}) "
              f"OS={row['OS']['P@5']:.2f} GU={row['GU']['P@5']:.2f}{flag}")

    elapsed = time.time() - t0
    print(f"\n[4/4] Agregando (tiempo: {elapsed:.1f}s)")
    agg = aggregate(rows, K)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"resultados": rows, "agregados": agg,
                   "mejora_GU": mejoras, "empeora_GU": empeora,
                   "config": {"k": K, "n": len(rows), "tiempo_s": round(elapsed, 1)}},
                  f, ensure_ascii=False, indent=2, default=str)

    md = [
        "# Experimento: captura de filtros GUIADA vs ONE-SHOT — TFM\n",
        f"**Consultas evaluadas:** {len(rows)} (excluidas las de tipo `general`).  ",
        f"**K:** {K}.  **Catálogo:** {len(df_cat)} coches.  **Tiempo:** {elapsed:.1f}s.\n",
        "**OS** = Interpretador LLM solo (one-shot). **GU** = Interpretador + reglas de "
        "perfilado (necesidad→filtro). Mismo Buscador pandas (sin embeddings → "
        "independiente de Titan/bloque 4).\n",
        "## Resultados globales\n",
        tabla_global_md(agg) + "\n",
        "## Por categoría\n",
        tabla_categoria_md(agg) + "\n",
        f"\n**Consultas donde GU mejora a OS (P@5):** {len(mejoras)} — {', '.join(mejoras) or '—'}.  ",
        f"\n**Consultas donde GU empeora (P@5):** {len(empeora)} — {', '.join(empeora) or '—'}.\n",
    ]
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print("\n" + "=" * 70)
    print(" GUIADA vs ONE-SHOT — resultados globales")
    print("=" * 70)
    print(tabla_global_md(agg))
    print(f"\nGU mejora en {len(mejoras)} consultas; empeora en {len(empeora)}.")
    print(f"JSON: {args.out_json}\nMD:   {args.out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
