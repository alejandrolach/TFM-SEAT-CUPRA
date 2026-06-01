"""
evaluar_recomendador.py — Evaluación cuantitativa del sistema de retrieval.

Compara los 5 modos de retrieval del TFM contra un golden set anotado:

  A. Buscador solo  — filtros pandas extraídos por el Interpretador.
  B. FAISS solo     — búsqueda semántica pura sobre todo el catálogo.
  C. Híbrido        — Buscador + reranking con FAISS (sistema actual,
                      "filter-then-rerank": FAISS solo reordena el top-K del
                      Buscador, no puede recuperar coches fuera de ese conjunto).
  D. Late fusion    — Buscador y FAISS se ejecutan EN PARALELO e independientes,
                      y sus dos rankings se combinan con Reciprocal Rank Fusion
                      (RRF). A diferencia de C, FAISS puede aportar coches que el
                      Buscador no devolvió. Propuesto como trabajo futuro tras
                      observar A=C en la evaluación del 25/05/2026.
  E. Late fusion pond — como D pero con RRF PONDERADO (más peso al Buscador que
                      a FAISS, 0.7/0.3): busca rescatar lo semántico sin diluir
                      la precisión del retriever estructural.
  F. Condicional     — router adaptativo DURO: si el Interpretador extrajo filtros
                      usa el Buscador (estructural); si no, usa FAISS (semántica).
  G. Cond. ponderada — router SUAVE: mezcla ambos rankings (RRF) con pesos según
                      la confianza del Interpretador (nº de filtros extraídos:
                      0→FAISS, 1→0.6/0.4, ≥2→0.85/0.15). Suaviza los errores de
                      enrutado de F sin perder la idea de "peso por-consulta".

Para cada modo se calculan: precision@1, precision@3, precision@5, MRR.
Resultados agregados globales y por categoría de consulta.

Uso:
    python -m scripts.evaluar_recomendador
    python -m scripts.evaluar_recomendador --golden evaluation/golden_set.yaml \
                                          --out    evaluation/resultados.json \
                                          --k 5

Salida:
    - tabla en stdout
    - JSON con resultados por consulta y agregados
    - Markdown con tabla resumen para citar en la memoria del TFM
"""
from __future__ import annotations

import argparse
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

DEFAULT_GOLDEN   = ROOT / "evaluation" / "golden_set.yaml"
DEFAULT_OUT_JSON = ROOT / "evaluation" / "resultados.json"
DEFAULT_OUT_MD   = ROOT / "evaluation" / "resultados.md"
DEFAULT_GOLD     = ROOT / "data" / "gold"
DEFAULT_INDEX    = ROOT / "data" / "faiss_index"


# ─── Métricas ─────────────────────────────────────────────────────────────────

def precision_at_k(preds: list[str], relevantes: set[str], k: int) -> float:
    """Fracción de los top-k predichos que están en el conjunto relevante."""
    top_k = preds[:k]
    if not top_k:
        return 0.0
    return sum(1 for m in top_k if m in relevantes) / len(top_k)


def reciprocal_rank(preds: list[str], relevantes: set[str]) -> float:
    """1/posición de la primera predicción relevante. 0 si ninguna lo es."""
    for i, m in enumerate(preds, 1):
        if m in relevantes:
            return 1.0 / i
    return 0.0


# ─── Late fusion (Reciprocal Rank Fusion) ──────────────────────────────────────

# Nº de candidatos que aporta cada retriever a la fusión. 50 = tope que devuelve
# el Buscador, para que ambas listas tengan el mismo presupuesto de candidatos.
N_FUSION = 50
# Constante de amortiguación del RRF. 60 es el valor canónico (Cormack et al. 2009):
# resta peso a las primeras posiciones para que ninguna lista domine en exceso.
RRF_K = 60


# Pesos del modo E (RRF ponderado): se da más peso al Buscador estructural
# (retriever fuerte, P@5≈0,74) que a FAISS (débil, ≈0,42) para que la fusión
# rescate consultas semánticas sin diluir las que el Buscador ya clava.
W_BUSCADOR = 0.7
W_FAISS    = 0.3


def rrf_fusion(
    list_a: list[str], list_b: list[str],
    w_a: float = 1.0, w_b: float = 1.0, rrf_k: int = RRF_K,
) -> list[str]:
    """Reciprocal Rank Fusion (ponderada) de dos listas ordenadas de matrículas.

    Cada coche suma w · 1/(rrf_k + posición) por cada lista en la que aparece; se
    ordena por la suma. Un coche bien posicionado en CUALQUIERA de las dos listas
    sube, así que FAISS puede rescatar coches que el Buscador no devolvió (y
    viceversa). No mezcla puntuaciones heterogéneas, solo posiciones.

    Con w_a = w_b = 1 es el RRF clásico (modo D). Con w_a > w_b se favorece la
    lista A (modo E: Buscador sobre FAISS).
    """
    scores: dict[str, float] = defaultdict(float)
    for rank, m in enumerate(list_a):
        if m:
            scores[m] += w_a * 1.0 / (rrf_k + rank + 1)
    for rank, m in enumerate(list_b):
        if m:
            scores[m] += w_b * 1.0 / (rrf_k + rank + 1)
    return sorted(scores, key=lambda m: scores[m], reverse=True)


# ─── Pipeline por consulta ────────────────────────────────────────────────────

def consulta_efectiva(q: dict) -> tuple[str, str | None]:
    """Devuelve (consulta_actual, consulta_previa_para_refinamiento)."""
    if "consulta_turno1" in q:
        return q["consulta_turno2"], q["consulta_turno1"]
    return q["consulta"], None


def evaluar_consulta(
    q: dict,
    df_cat: pd.DataFrame,
    interp,
    buscador,
    recom,
    retriever,
    k: int,
) -> dict:
    """Ejecuta los 3 modos sobre una consulta y devuelve sus predicciones."""
    from agents.grafo import _merge_filtros

    consulta, consulta_t1 = consulta_efectiva(q)

    # ── Modo A — Buscador puro (con Interpretador) ───────────────────────
    t0 = time.time()
    filtros = interp.interpretar(consulta)
    if consulta_t1 is not None:
        filtros_t1 = interp.interpretar(consulta_t1)
        if filtros.tiene_filtros():
            filtros = _merge_filtros(filtros_t1, filtros)
        else:
            filtros = filtros_t1
    resultado = buscador.buscar(filtros)
    # Lista ordenada completa del Buscador (hasta N_FUSION) para la fusión;
    # pred_A es su top-k.
    list_buscador = list(resultado.vehiculos["matricula"].head(N_FUSION))
    pred_A = list_buscador[:k]
    t_A = time.time() - t0

    # ── Modo B — FAISS puro (sin Interpretador) ──────────────────────────
    # Pedimos N_FUSION candidatos de una vez: pred_B es su top-k y la lista
    # completa alimenta la fusión (evita una segunda llamada de embeddings).
    t0 = time.time()
    try:
        hits = retriever.search(consulta, k=N_FUSION)
        list_faiss = [h["matricula"] for h in hits if h.get("matricula")]
    except Exception:
        list_faiss = []
    pred_B = list_faiss[:k]
    t_B = time.time() - t0

    # ── Modo C — Híbrido secuencial (= sistema actual) ───────────────────
    t0 = time.time()
    if resultado.vacio():
        cands_C = recom._busqueda_semantica_pura(consulta, k)
    else:
        cands_C = recom._rerank_con_faiss(resultado.vehiculos, consulta, k)
    pred_C = list(cands_C["matricula"].head(k)) if not cands_C.empty else []
    t_C = time.time() - t0

    # ── Modo D — Late fusion RRF clásico (pesos iguales) ─────────────────
    t0 = time.time()
    pred_D = rrf_fusion(list_buscador, list_faiss)[:k]
    t_D = time.time() - t0

    # ── Modo E — Late fusion RRF PONDERADO (Buscador > FAISS) ────────────
    t0 = time.time()
    pred_E = rrf_fusion(list_buscador, list_faiss, w_a=W_BUSCADOR, w_b=W_FAISS)[:k]
    t_E = time.time() - t0

    # ── Modo F — Fusión CONDICIONAL (router por filtros del Interpretador) ─
    # Si el Interpretador extrajo filtros → la consulta es estructural → usa el
    # Buscador. Si no extrajo nada → la consulta es semántica → usa FAISS. Es la
    # hipótesis "el peso óptimo es por-consulta" llevada a su forma más simple
    # (router duro). Mide cuánto techo da un buen enrutado.
    t0 = time.time()
    tiene_filtros = bool(filtros and filtros.tiene_filtros())
    pred_F = list_buscador[:k] if tiene_filtros else list_faiss[:k]
    t_F = time.time() - t0

    # ── Modo G — Fusión condicional PONDERADA (router SUAVE por confianza) ─
    # En vez del switch binario de F, mezcla ambos rankings con pesos que
    # dependen de cuántos filtros extrajo el Interpretador (proxy de confianza
    # estructural): 0 filtros → FAISS manda; 1 → equilibrado a favor estructural;
    # ≥2 → Buscador domina pero FAISS aún puede rescatar un match semántico que
    # el Buscador dejó abajo. Suaviza los errores de enrutado de F.
    t0 = time.time()
    n_filtros = sum(1 for kk, vv in (filtros.como_dict().items() if filtros else [])
                    if kk != "advertencias" and vv is not None)
    if n_filtros == 0:
        wg_a, wg_b = 0.0, 1.0      # sin señal estructural → FAISS
    elif n_filtros == 1:
        wg_a, wg_b = 0.6, 0.4
    else:
        wg_a, wg_b = 0.85, 0.15    # filtros nítidos → Buscador domina, FAISS desempata
    pred_G = rrf_fusion(list_buscador, list_faiss, w_a=wg_a, w_b=wg_b)[:k]
    t_G = time.time() - t0

    return {
        "A_buscador": {"preds": pred_A, "tiempo": t_A},
        "B_faiss":    {"preds": pred_B, "tiempo": t_B},
        "C_hibrido":  {"preds": pred_C, "tiempo": t_C},
        "D_fusion":   {"preds": pred_D, "tiempo": t_D},
        "E_fusion_pond": {"preds": pred_E, "tiempo": t_E},
        "F_condicional": {"preds": pred_F, "tiempo": t_F},
        "G_cond_pond": {"preds": pred_G, "tiempo": t_G},
        "ruta_F": "estructural" if tiene_filtros else "semantica",
        "filtros_extraidos": filtros.como_dict() if filtros else {},
    }


# ─── Agregación ──────────────────────────────────────────────────────────────

def aggregate(metricas_por_consulta: list[dict], k: int) -> dict:
    """Agrega métricas globales y por categoría."""
    modos = ["A_buscador", "B_faiss", "C_hibrido", "D_fusion", "E_fusion_pond", "F_condicional", "G_cond_pond"]
    metric_names = [f"P@{kk}" for kk in (1, 3, 5)] + ["MRR", "tiempo_s"]

    out = {"global": {m: {} for m in modos}, "por_categoria": {}}
    cats = defaultdict(list)
    for r in metricas_por_consulta:
        cats[r["categoria"]].append(r)

    def _mean(values):
        return round(sum(values) / len(values), 4) if values else 0.0

    # global
    for modo in modos:
        for metric in metric_names:
            vals = [r[modo][metric] for r in metricas_por_consulta if metric in r[modo]]
            out["global"][modo][metric] = _mean(vals)

    # por categoría
    for cat, rows in cats.items():
        out["por_categoria"][cat] = {"n": len(rows)}
        for modo in modos:
            out["por_categoria"][cat][modo] = {
                metric: _mean([r[modo][metric] for r in rows if metric in r[modo]])
                for metric in metric_names
            }

    # tasa de no respuesta (consultas con 0 predicciones)
    for modo in modos:
        no_resp = sum(1 for r in metricas_por_consulta if r[modo]["n_pred"] == 0)
        out["global"][modo]["no_respuesta_pct"] = round(100 * no_resp / max(1, len(metricas_por_consulta)), 2)

    return out


# ─── Tablas legibles ─────────────────────────────────────────────────────────

def tabla_global_md(agg: dict, k_max: int) -> str:
    modos = [("A. Buscador",        "A_buscador"),
             ("B. FAISS",           "B_faiss"),
             ("C. Híbrido",         "C_hibrido"),
             ("D. Late fusion",     "D_fusion"),
             ("E. Late fusion pond","E_fusion_pond"),
             ("F. Condicional",     "F_condicional"),
             ("G. Cond. ponderada", "G_cond_pond")]
    lines = []
    lines.append("| Modo | P@1 | P@3 | P@5 | MRR | No resp. (%) | Tiempo medio (s) |")
    lines.append("|---|---|---|---|---|---|---|")
    for label, key in modos:
        m = agg["global"][key]
        lines.append(
            f"| {label} | {m['P@1']:.3f} | {m['P@3']:.3f} | {m['P@5']:.3f} "
            f"| {m['MRR']:.3f} | {m['no_respuesta_pct']:.1f} | {m['tiempo_s']:.2f} |"
        )
    return "\n".join(lines)


def tabla_por_categoria_md(agg: dict) -> str:
    lines = ["| Categoría | n | Modo | P@3 | P@5 | MRR |", "|---|---|---|---|---|---|"]
    for cat in sorted(agg["por_categoria"]):
        data = agg["por_categoria"][cat]
        n = data["n"]
        for label, key in [("A. Buscador","A_buscador"),("B. FAISS","B_faiss"),
                            ("C. Híbrido","C_hibrido"),("D. Late fusion","D_fusion"),
                            ("E. Late fusion pond","E_fusion_pond"),
                            ("F. Condicional","F_condicional"),
                            ("G. Cond. ponderada","G_cond_pond")]:
            m = data[key]
            lines.append(
                f"| {cat} | {n} | {label} | {m['P@3']:.3f} | {m['P@5']:.3f} | {m['MRR']:.3f} |"
            )
    return "\n".join(lines)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--golden",  default=str(DEFAULT_GOLDEN))
    parser.add_argument("--gold-dir", default=str(DEFAULT_GOLD))
    parser.add_argument("--index-dir", default=str(DEFAULT_INDEX))
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-md",   default=str(DEFAULT_OUT_MD))
    parser.add_argument("--k", type=int, default=5,
                        help="K para precision@K y tope de candidatos a comparar")
    parser.add_argument("--limit", type=int, default=0,
                        help="Procesar solo las N primeras consultas (debug). 0 = todas.")
    args = parser.parse_args()

    print(f"[1/5] Cargando golden set: {args.golden}")
    with open(args.golden, encoding="utf-8") as f:
        gs = yaml.safe_load(f)
    consultas = gs["consultas"]
    print(f"      {len(consultas)} consultas cargadas")

    print(f"[2/5] Cargando catálogo y agentes…")
    from agents.interpretador import Interpretador
    from agents.buscador      import Buscador
    from agents.recomendador  import Recomendador
    from rag.retriever        import Retriever
    df_cat = pd.read_parquet(Path(args.gold_dir) / "gold_catalogo_estructurado.parquet")
    interp    = Interpretador(gold_dir=args.gold_dir)
    buscador  = Buscador(gold_dir=args.gold_dir)
    recom     = Recomendador(index_dir=args.index_dir, buscador=buscador)
    retriever = Retriever(index_dir=args.index_dir)
    print(f"      catálogo: {len(df_cat)} coches; índice FAISS: {retriever._index.ntotal} vectores")

    # Filtrar consultas evaluables (no las 'general' que no tienen retrieval)
    consultas_eval = [c for c in consultas if c["categoria"] != "general"]
    if args.limit:
        consultas_eval = consultas_eval[: args.limit]
    print(f"[3/5] Evaluando {len(consultas_eval)} consultas (excluidas categoria=general)…")

    resultados_por_consulta = []
    K = args.k
    t_global = time.time()

    for i, q in enumerate(consultas_eval, 1):
        relevantes = set(df_cat.query(q["criterio_relevancia"])["matricula"].astype(str))
        n_rel = len(relevantes)

        try:
            out = evaluar_consulta(q, df_cat, interp, buscador, recom, retriever, K)
        except Exception as e:
            print(f"  [{i:>2}/{len(consultas_eval)}] {q['id']}  ERROR: {type(e).__name__}: {e}")
            continue

        row = {"id": q["id"], "categoria": q["categoria"], "n_relevantes": n_rel}
        for modo in ("A_buscador", "B_faiss", "C_hibrido", "D_fusion", "E_fusion_pond", "F_condicional", "G_cond_pond"):
            preds = out[modo]["preds"]
            row[modo] = {
                "n_pred":   len(preds),
                "P@1":      precision_at_k(preds, relevantes, 1),
                "P@3":      precision_at_k(preds, relevantes, 3),
                "P@5":      precision_at_k(preds, relevantes, 5),
                "MRR":      reciprocal_rank(preds, relevantes),
                "tiempo_s": round(out[modo]["tiempo"], 2),
                "preds":    preds[:K],
            }
        resultados_por_consulta.append(row)

        # Línea por consulta (compacta)
        a = row["A_buscador"]; b = row["B_faiss"]
        d = row["D_fusion"]; e = row["E_fusion_pond"]; fcond = row["F_condicional"]; g = row["G_cond_pond"]
        print(f"  [{i:>2}/{len(consultas_eval)}] {q['id']} ({q['categoria']:14s}) "
              f"rel={n_rel:>4}  A={a['P@5']:.2f} B={b['P@5']:.2f} "
              f"D={d['P@5']:.2f} E={e['P@5']:.2f} F={fcond['P@5']:.2f} G={g['P@5']:.2f}")

    elapsed = time.time() - t_global
    print(f"\n[4/5] Agregando métricas (tiempo total evaluación: {elapsed:.1f}s)")
    agg = aggregate(resultados_por_consulta, K)

    print(f"\n[5/5] Guardando resultados")
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"resultados": resultados_por_consulta, "agregados": agg,
                   "config": {"k": K, "tiempo_total_s": round(elapsed, 1),
                              "n_consultas": len(resultados_por_consulta)}},
                  f, ensure_ascii=False, indent=2, default=str)
    print(f"      JSON: {args.out_json}")

    md = []
    md.append(f"# Evaluación cuantitativa del Recomendador — TFM\n")
    md.append(f"**Consultas evaluadas:** {len(resultados_por_consulta)} (de {len(consultas)} totales; "
              f"se excluyen {len(consultas)-len(resultados_por_consulta)} de tipo `general`).\n")
    md.append(f"**K:** {K} (precision@1, precision@3, precision@5).\n")
    md.append(f"**Tiempo total:** {elapsed:.1f}s.\n")
    md.append(f"**Catálogo:** {len(df_cat)} coches; **índice FAISS:** {retriever._index.ntotal} vectores.\n\n")
    md.append("## Resultados globales\n")
    md.append(tabla_global_md(agg, K) + "\n\n")
    md.append("## Por categoría\n")
    md.append(tabla_por_categoria_md(agg) + "\n")
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"      MD:   {args.out_md}")

    print()
    print("=" * 70)
    print(" Resultados globales")
    print("=" * 70)
    print(tabla_global_md(agg, K))

    return 0


if __name__ == "__main__":
    sys.exit(main())
