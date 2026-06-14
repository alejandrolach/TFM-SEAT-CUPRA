"""Banco de pruebas E2E (LLM real) de gestión de estado conversacional, CON ASERCIONES.

Ejecuta conversaciones completas (petición inicial → responder preguntas → cambio
importante de criterio) contra el grafo + LLM real y, en lugar de requerir lectura
manual, comprueba AUTOMÁTICAMENTE el estado de filtros resultante con una aserción por
caso. Imprime una tabla PASA/FALLA al final → veredicto objetivo y reproducible
(regresión de integración).

Complementa a tests/test_perfilado.py (lógica de estado sin LLM, instantánea) con una
validación realista de extremo a extremo. Donde el banco mide el ESTADO (determinista),
es fiable; la narración del LLM no se asevera (no es garantizable).

Uso:
    set PYTHONPATH=D:\\TFM\\TFM   (o $env:PYTHONPATH="D:\\TFM\\TFM")
    venv\\Scripts\\python.exe scripts\\banco_conversacional.py

Requiere Ollama (embeddings) y OLLAMA_API_KEY en .env (LLM cloud). Si Ollama local no
responde, el reranking cae al orden del Buscador (no afecta a las aserciones de estado).
Para añadir un caso de regresión: copia un bloque conv(...) con su check(estado, ...).
"""
from agents.grafo import GrafoConversacion

g = GrafoConversacion()
RESULTADOS: list[tuple[str, bool, str]] = []


def conv(titulo, mensajes, esperado, check):
    print(f"\n{'='*74}\n{titulo}\n   ESPERADO: {esperado}\n{'='*74}")
    hist, fp, yap = [], None, set()
    estado, esp, ncand = {}, False, 0
    for m in mensajes:
        resp, avisos, filtros, cand, esp = g.ejecutar_turno(m, hist, fp, yap)
        hist += [{"role": "user", "content": m}, {"role": "assistant", "content": resp}]
        if filtros is not None and filtros.tiene_filtros():
            fp = filtros
        yap = set(getattr(g, "last_ya_preguntados", yap))
        estado = {k: v for k, v in (filtros.como_dict().items() if filtros else {})
                  if k not in ("advertencias", "texto_libre") and v not in (None, [], "")}
        ncand = 0 if cand is None or cand.empty else len(cand)
        marca = "❓PREG" if esp else (f"🔍{ncand}" if ncand else "⛔BLOQ/GEN")
        print(f"\n[{marca}] 👤 {m}\n   estado: {estado}\n   🤖 {resp[:150]}")
    # Aserción automática sobre el estado del ÚLTIMO turno (el del cambio de criterio)
    ok, detalle = check(estado, esp, ncand)
    RESULTADOS.append((titulo.split('—')[0].strip(), ok, detalle))
    print(f"\n   >>> {'✅ PASA' if ok else '❌ FALLA'} — {detalle}")


# Cada check recibe (estado:dict de filtros no-None, es_pregunta:bool, ncand:int)
conv("CASO 1 — deportivo 2 plazas → ¿y de 5 plazas?",
     ["quiero un coche deportivo de 2 plazas con muchos caballos", "menos de 50000 euros",
      "gasolina", "automatico", "¿y de 5 plazas?"],
     "cambia plazas 2→5 y recomienda",
     lambda e, p, n: ("plazas_max" not in e and n > 0,
                      f"plazas_max={e.get('plazas_max')}, candidatos={n}"))

conv("CASO 2 — deportivo 2 plazas → olvida lo de 2 plazas",
     ["busco un coche deportivo de 2 plazas", "menos de 50000 euros", "gasolina",
      "automatico", "vale, olvida lo de 2 plazas"],
     "elimina plazas y recomienda",
     lambda e, p, n: ("plazas_max" not in e and n > 0,
                      f"plazas_max={e.get('plazas_max')}, candidatos={n}"))

conv("CASO 4 — SUV automatico <30k → mejor hasta 40000",
     ["quiero un SUV automatico", "menos de 30000 euros", "gasolina",
      "kilometraje indiferente", "mejor hasta 40000 euros"],
     "precio_max pasa a 40000",
     lambda e, p, n: (e.get("precio_max") == 40000, f"precio_max={e.get('precio_max')}"))

conv("CASO 6 — diésel para viajar → busca gasolina también",
     ["quiero un coche diésel para viajar", "menos de 35000 euros",
      "kilometraje indiferente", "automatico", "pues busca gasolina también"],
     "combustible deja de ser diésel obligatorio (indiferente)",
     lambda e, p, n: ("combustible" not in e and n > 0,
                      f"combustible={e.get('combustible')}, candidatos={n}"))

conv("CASO 10 — automatico ciudad → manual también me vale",
     ["quiero un coche automatico para ciudad", "menos de 20000 euros", "gasolina",
      "kilometraje indiferente", "manual también me vale"],
     "transmisión pasa a indiferente; combustible_in saneado",
     lambda e, p, n: ("transmision_tipo" not in e and "combustible_in" not in e,
                      f"transmision={e.get('transmision_tipo')}, comb_in={e.get('combustible_in')}"))

conv("CASO 11 — deportivo 25k → mejor algo familiar",
     ["quiero un coche deportivo", "menos de 25000 euros", "gasolina",
      "kilometraje indiferente", "automatico", "entonces mejor algo familiar"],
     "quita potencia (deportivo) y pone familiar",
     lambda e, p, n: ("potencia_min" not in e and e.get("tipo_carroceria") == "Familiar",
                      f"potencia_min={e.get('potencia_min')}, carroceria={e.get('tipo_carroceria')}"))

conv("CASO 12 — premium automatico → algo más barato",
     ["quiero un coche premium automatico", "menos de 50000 euros", "gasolina",
      "kilometraje indiferente", "algo más barato"],
     "baja el techo de precio (<50000)",
     lambda e, p, n: (e.get("precio_max", 1e9) < 50000, f"precio_max={e.get('precio_max')}"))

conv("CASO 13 — gasolina automatico → busca algo más potente",
     ["quiero un coche gasolina automatico para ciudad", "menos de 40000 euros",
      "kilometraje indiferente", "busca algo más potente"],
     "sube potencia_min (>150)",
     lambda e, p, n: (e.get("potencia_min", 0) > 150, f"potencia_min={e.get('potencia_min')}"))

conv("CASO 21 — deportivo 40k → olvida todo, ahora SUV familiar",
     ["quiero un coche deportivo gasolina", "menos de 40000 euros",
      "kilometraje indiferente", "automatico", "olvida todo, ahora quiero un SUV familiar"],
     "reset total: sin potencia/fabricante/precio viejos, solo lo nuevo",
     lambda e, p, n: ("potencia_min" not in e and "precio_max" not in e
                      and e.get("tipo_carroceria") == "SUV",
                      f"estado={e}"))

conv("CASO 30 — muchos filtros → mantén solo automatico y <25000",
     ["quiero un cupra automatico gasolina con menos de 40000 km por menos de 25000 euros",
      "kilometraje indiferente", "mantén solo que sea automatico y menos de 25000"],
     "solo quedan transmisión=automatico y precio_max=25000",
     lambda e, p, n: (e.get("transmision_tipo") == "automatico" and e.get("precio_max") == 25000
                      and "fabricante" not in e and "combustible" not in e,
                      f"estado={e}"))

# ─── Resumen PASA/FALLA ──────────────────────────────────────────────────────────
print(f"\n{'='*74}\nRESUMEN\n{'='*74}")
n_ok = sum(1 for _, ok, _ in RESULTADOS if ok)
for nombre, ok, detalle in RESULTADOS:
    print(f"  {'✅' if ok else '❌'} {nombre:9s} | {detalle}")
print(f"\n  {n_ok}/{len(RESULTADOS)} casos PASAN")
print("\nFIN")
