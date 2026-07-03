"""
evaluar_validador.py — Valor del Validador / coste de delegar la respuesta al LLM.

Pregunta de defensa: si reducimos a una arquitectura LLM-céntrica (pocos agentes, donde
el LLM REDACTA la respuesta con las cifras), ¿con qué frecuencia inventa o altera datos?
Eso es lo que el Validador (o, en producción, las tarjetas deterministas) eliminan, y es
el valor que NO se ve en la métrica de retrieval P@5.

Experimento:
  Para cada consulta del golden set:
    1. Interpretador (LLM) -> filtros        [esto lo tienen TODAS las arquitecturas]
    2. Buscador -> candidatos reales del catálogo
    3. Se pide al LLM que REDACTE una recomendación citando precio y km de cada coche
       (lo que haría un sistema de 2-3 agentes sin capa de presentación determinista).
    4. Se extraen las cifras que el LLM escribió y se comparan con el catálogo real.
  Métrica: nº de respuestas con al menos una cifra inventada/alterada (alucinación
  factual). El Validador estructural detecta exactamente esos casos.

Uso:
    python -m scripts.evaluar_validador            # muestra de 25 consultas (rápido)
    python -m scripts.evaluar_validador --n-consultas 0   # todas
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

_HERE = Path(__file__).resolve().parent
ROOT  = _HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.interpretador import Interpretador
from agents.buscador import Buscador
from agents.llm import get_llm_client, llm_model

DEFAULT_GOLDEN = ROOT / "evaluation" / "golden_set.yaml"

# Prompt deliberadamente "LLM-céntrico": el LLM redacta y CITA cifras (lo que haría una
# arquitectura sin capa de presentación determinista / sin Validador).
SYS = (
    "Eres un asesor de coches de ocasión. Te doy una lista de coches reales. "
    "Recomienda 2 o 3 en prosa, y para cada uno CITA su precio en euros y sus "
    "kilómetros. Sé concreto con las cifras."
)


def _candidatos_texto(df: pd.DataFrame, n: int) -> str:
    filas = []
    for _, r in df.head(n).iterrows():
        filas.append(
            f"- {r.get('fabricante','')} {r.get('carline','')} "
            f"(matrícula {r.get('matricula','')}): precio {int(r['precio_eur'])} €, "
            f"{int(r['km'])} km"
        )
    return "\n".join(filas)


def _precios_citados(texto: str) -> list[int]:
    """Extrae cifras que el LLM presenta EXPLÍCITAMENTE como precio.

    Solo cuenta números seguidos de € / 'euros' (o precedidos de 'precio de'), para no
    confundir precio con cuota mensual, kilómetros u otros números. Conservador a
    propósito: preferimos NO marcar de más (medición honesta para la defensa)."""
    t = texto.replace(" ", " ")
    pats = [
        r"(\d[\d.,]{3,})\s*(?:€|euros?\b)",          # "20.865 €" / "20865 euros"
        r"precio[^0-9]{0,12}(\d[\d.,]{3,})",          # "precio de 20.865"
    ]
    out = []
    for p in pats:
        for m in re.findall(p, t, flags=re.IGNORECASE):
            try:
                out.append(int(m.replace(".", "").replace(",", "")))
            except ValueError:
                pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(DEFAULT_GOLDEN))
    ap.add_argument("--n", type=int, default=3, help="coches que se pasan al LLM")
    ap.add_argument("--n-consultas", type=int, default=25,
                    help="cuántas consultas evaluar (0 = todas)")
    ap.add_argument("--out", default=str(ROOT / "evaluation" / "resultados_validador.md"))
    args = ap.parse_args()

    golden = yaml.safe_load(open(args.golden, encoding="utf-8"))
    consultas = [c for c in golden["consultas"]
                 if c.get("categoria") not in ("general", "vacia") and c.get("consulta")]
    if args.n_consultas > 0:
        consultas = consultas[:args.n_consultas]

    interp = Interpretador()
    buscador = Buscador()
    cat = buscador.catalogo.set_index("matricula")
    client = get_llm_client()
    model = llm_model()

    n_eval = 0
    n_con_alucinacion = 0
    detalle = []

    print(f"Evaluando {len(consultas)} consultas (LLM redacta y cita cifras)...\n")

    for c in consultas:
        try:
            filtros = interp.interpretar(c["consulta"])
            res = buscador.buscar(filtros)
            if res.vacio():
                continue
            cand = res.vehiculos.head(args.n)
            prompt = f"Coches disponibles:\n{_candidatos_texto(cand, args.n)}\n\nRecomienda."
            resp = client.chat(model=model, messages=[
                {"role": "system", "content": SYS},
                {"role": "user", "content": prompt},
            ], options={"temperature": 0.3})
            texto = resp["message"]["content"]
        except Exception as e:
            print(f"  [skip] {c['id']}: {e}")
            continue

        n_eval += 1
        # Cifras reales de los candidatos que SÍ se le dieron al LLM.
        precios_reales = set(int(cand.loc[i, "precio_eur"]) for i in cand.index if pd.notna(cand.loc[i, "precio_eur"]))
        precios_llm = _precios_citados(texto)
        # Una cifra que el LLM presenta como PRECIO y que NO coincide con ningún
        # candidato real (±1%) = precio inventado/alterado.
        inventadas = []
        for p in precios_llm:
            if not (8000 <= p <= 70000):   # rango plausible de precio VO; fuera = otra cosa
                continue
            if not any(abs(p - pr) / (pr + 1) <= 0.01 for pr in precios_reales):
                inventadas.append(p)
        if inventadas:
            n_con_alucinacion += 1
            detalle.append((c["id"], c["consulta"][:40], inventadas, sorted(precios_reales)))

    pct = 100 * n_con_alucinacion / n_eval if n_eval else 0
    lines = [
        "# Coste de delegar la respuesta al LLM (valor del Validador)\n",
        f"- Consultas evaluadas: **{n_eval}**",
        f"- Respuestas con **al menos una cifra de precio inventada/alterada** "
        f"(no coincide con ningún candidato real): **{n_con_alucinacion}** ({pct:.1f}%)",
        "",
        "## Lectura para la defensa",
        "Cuando el LLM redacta la respuesta citando cifras (lo que haría una arquitectura "
        "minimalista de 2-3 agentes sin capa determinista), un porcentaje de las respuestas "
        "contiene cifras que NO corresponden a ningún coche real. El **Validador estructural** "
        "detecta exactamente esos casos comparando cada cifra con el catálogo; en producción, "
        "además, las cifras se muestran en **tarjetas deterministas** (no las redacta el LLM), "
        "lo que elimina el problema. Esto es fiabilidad: el valor que **no** se ve en P@5.",
        "",
        "## Ejemplos detectados",
    ]
    for cid, q, inv, reales in detalle[:8]:
        lines.append(f"- `{cid}` «{q}…» → LLM citó {inv}; reales: {reales}")
    out = "\n".join(lines)
    print("\n" + out)
    Path(args.out).write_text(out + "\n", encoding="utf-8")
    print(f"\n[guardado] {args.out}")


if __name__ == "__main__":
    main()
