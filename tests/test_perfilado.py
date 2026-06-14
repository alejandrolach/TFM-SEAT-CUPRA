"""Tests del perfilado conversacional: reglas necesidad→filtro, slots críticos y
los nuevos filtros del Buscador (plazas_min, sin_entrada, *_in).
Usa datos sintéticos — sin parquet ni red."""
import pandas as pd

from agents.interpretador import Filtros
from agents.buscador import Buscador
from agents.perfilado import (
    traducir_necesidades,
    enriquecer_filtros,
    siguiente_slot,
    siguiente_pregunta,
    aplicar_cambio_combustible,
    sanear_filtros,
)


# ─── Reglas necesidad→filtro ────────────────────────────────────────────────────

def test_regla_ciudad_da_combustible_eco():
    d, reglas = traducir_necesidades("busco un coche para la ciudad")
    assert "ciudad" in reglas
    assert set(d["combustible_in"]) == {"Eléctrico", "Híbrido"}


def test_regla_montana_da_carroceria_y_potencia():
    d, reglas = traducir_necesidades("lo quiero para montaña y nieve")
    assert "montana" in reglas
    assert {"SUV", "Todo Terreno"}.issubset(set(d["tipo_carroceria_in"]))
    assert d["potencia_min"] == 150


def test_regla_familia_no_usa_plazas():
    # "familia" sin número → carrocería, NO plazas_min (el 99% del catálogo tiene 5)
    d, reglas = traducir_necesidades("somos una familia y necesito algo espacioso")
    assert "familia" in reglas
    assert "plazas_min" not in d
    assert "Familiar" in d["tipo_carroceria_in"]


def test_regla_familia_numerosa_si_usa_plazas():
    d, _ = traducir_necesidades("somos familia numerosa, necesitamos 7 plazas")
    assert d["plazas_min"] == 7


def test_regla_grande_da_carrocerias_amplias():
    # "coche grande" → SUV/Todo Terreno/Monovolumen (no un compacto), sin plazas_min
    d, reglas = traducir_necesidades("quiero un coche grande")
    assert "espacioso" in reglas
    assert {"SUV", "Todo Terreno", "Monovolumen"}.issubset(set(d["tipo_carroceria_in"]))
    assert "plazas_min" not in d


def test_regla_grande_con_hijos_une_familiar():
    # "grande" + "hijos" → unión de carrocerías amplias y de familia (incluye Familiar)
    d, reglas = traducir_necesidades("un coche grande porque tengo 3 hijos")
    assert "espacioso" in reglas and "familia" in reglas
    cs = set(d["tipo_carroceria_in"])
    assert {"SUV", "Todo Terreno", "Monovolumen", "Familiar"}.issubset(cs)
    assert "plazas_min" not in d        # 3 hijos = familia de 5, no fuerza 7 plazas


def test_regla_deportivo_da_cupra():
    d, _ = traducir_necesidades("quiero algo deportivo y potente")
    assert d["fabricante"] == "CUPRA"
    assert d["potencia_min"] == 180


def test_regla_economico_solo_por_consumo_no_por_precio():
    # "barato" es PRECIO, no consumo → NO debe forzar electrificado (lección 07/06).
    d, reglas = traducir_necesidades("un compacto barato")
    assert "economico" not in reglas
    assert "combustible_in" not in d
    # "sin ahorros" = sin dinero, tampoco.
    d2, reglas2 = traducir_necesidades("alguien sin ahorros")
    assert "economico" not in reglas2


def test_regla_economico_si_por_consumo_o_combustible():
    # Señales reales de consumo/eficiencia SÍ → electrificado.
    for txt in ["coches eficientes", "ahorrador de combustible", "que gaste poco",
                "de bajo consumo"]:
        d, reglas = traducir_necesidades(txt)
        assert "economico" in reglas, txt
        assert set(d["combustible_in"]) == {"Híbrido", "Eléctrico"}, txt


def test_regla_sin_entrada():
    d, _ = traducir_necesidades("no tengo ahorros, quiero financiarlo sin entrada")
    assert d["sin_entrada"] is True


def test_sin_necesidades_blandas_no_deriva_nada():
    d, reglas = traducir_necesidades("busco un Cupra Formentor rojo automático")
    assert d == {} and reglas == []


def test_union_de_conjuntos_entre_reglas():
    # "viajes" + "familia" → unión de carrocerías, sin duplicados
    d, reglas = traducir_necesidades("para viajes largos en familia")
    assert "viajes" in reglas and "familia" in reglas
    cs = d["tipo_carroceria_in"]
    assert len(cs) == len(set(cs))                 # sin duplicados
    assert {"SUV", "Familiar", "Berlina"}.issubset(set(cs))


# ─── enriquecer_filtros: prioridad de lo explícito ──────────────────────────────

def test_enriquecer_no_pisa_carroceria_explicita():
    f = Filtros(tipo_carroceria="Berlina")
    d, _ = traducir_necesidades("para montaña")    # querría SUV/Todo Terreno
    f = enriquecer_filtros(f, d)
    assert f.tipo_carroceria == "Berlina"          # se respeta lo explícito
    assert f.tipo_carroceria_in is None            # no se añade el conjunto en conflicto
    assert f.potencia_min == 150                   # lo que no choca, sí se aplica


def test_enriquecer_rellena_si_vacio():
    f = Filtros(precio_max=30000)
    d, _ = traducir_necesidades("para la ciudad")
    f = enriquecer_filtros(f, d)
    assert set(f.combustible_in) == {"Eléctrico", "Híbrido"}


# ─── Slots de perfilado (orden, cobertura, refinado, ya_preguntados) ─────────────

def test_primer_slot_es_presupuesto():
    assert siguiente_slot(Filtros(), set())["nombre"] == "presupuesto"


def test_presupuesto_cubierto_pasa_a_uso():
    assert siguiente_slot(Filtros(precio_max=25000), set())["nombre"] == "uso"


def test_carroceria_cubre_uso_y_ocupantes():
    # con carrocería, uso y ocupantes quedan cubiertos → el siguiente es presupuesto
    assert siguiente_slot(Filtros(tipo_carroceria="SUV"), set())["nombre"] == "presupuesto"


def test_criticos_cubiertos_pasan_a_refinado():
    f = Filtros(precio_max=30000, tipo_carroceria="SUV")
    assert siguiente_slot(f, set())["nombre"] == "combustible"


def test_slot_ya_preguntado_no_se_repite():
    # presupuesto sin cubrir pero ya preguntado → salta a uso
    assert siguiente_slot(Filtros(), {"presupuesto"})["nombre"] == "uso"


def test_sin_slots_pendientes_es_none():
    f = Filtros(precio_max=30000, tipo_carroceria="SUV")
    assert siguiente_slot(f, {"combustible", "km", "transmision"}) is None


def test_km_cubierto_no_se_pregunta():
    # con km_max ya fijado, el slot km no debe ofrecerse
    f = Filtros(precio_max=30000, tipo_carroceria="SUV", combustible="Gasolina", km_max=50000)
    assert siguiente_slot(f, {"transmision"}) is None


def test_cada_slot_tiene_opciones():
    slot = siguiente_slot(Filtros(), set())
    labels = [o[0] for o in slot["opciones"]]
    assert len(labels) >= 2 and all(isinstance(t, str) and t for _, t in slot["opciones"])


def test_siguiente_pregunta_devuelve_texto_presupuesto():
    p = siguiente_pregunta(Filtros(), set()).lower()
    assert "presupuesto" in p or "precio" in p


# ─── Buscador con los nuevos filtros ────────────────────────────────────────────

def _catalogo():
    return pd.DataFrame([
        {"matricula": "A", "tipo_carroceria": "SUV",      "combustible": "Híbrido",
         "num_asientos": 5, "entrada_inicial_eur": 0,    "precio_eur": 30000,
         "km": 10000, "anio_modelo": 2023, "potencia_cv": 150, "cuota_mensual_eur": 300},
        {"matricula": "B", "tipo_carroceria": "Familiar", "combustible": "Gasolina",
         "num_asientos": 7, "entrada_inicial_eur": 2000, "precio_eur": 25000,
         "km": 20000, "anio_modelo": 2022, "potencia_cv": 110, "cuota_mensual_eur": 250},
        {"matricula": "C", "tipo_carroceria": "Compacto", "combustible": "Eléctrico",
         "num_asientos": 5, "entrada_inicial_eur": 0,    "precio_eur": 28000,
         "km": 5000,  "anio_modelo": 2024, "potencia_cv": 204, "cuota_mensual_eur": 280},
    ])


def test_buscador_plazas_min():
    r = Buscador(catalogo=_catalogo()).buscar(Filtros(plazas_min=7))
    assert list(r.vehiculos["matricula"]) == ["B"]


def test_buscador_sin_entrada():
    r = Buscador(catalogo=_catalogo()).buscar(Filtros(sin_entrada=True))
    assert set(r.vehiculos["matricula"]) == {"A", "C"}


def test_buscador_combustible_in():
    r = Buscador(catalogo=_catalogo()).buscar(Filtros(combustible_in=["Eléctrico", "Híbrido"]))
    assert set(r.vehiculos["matricula"]) == {"A", "C"}


def test_buscador_carroceria_in():
    r = Buscador(catalogo=_catalogo()).buscar(Filtros(tipo_carroceria_in=["SUV", "Familiar"]))
    assert set(r.vehiculos["matricula"]) == {"A", "B"}


def test_buscador_carroceria_explicita_ignora_conjunto():
    # Si hay valor único explícito, el conjunto _in no se aplica (evita conflicto).
    r = Buscador(catalogo=_catalogo()).buscar(
        Filtros(tipo_carroceria="SUV", tipo_carroceria_in=["Familiar"])
    )
    assert list(r.vehiculos["matricula"]) == ["A"]


def test_buscador_reporta_filtros_relajados():
    # km_max=1 vaciaría → se relaja y se reporta como (columna, valor) en .relajados
    r = Buscador(catalogo=_catalogo()).buscar(Filtros(plazas_min=7, km_max=1))
    assert ("km", 1) in r.relajados
    assert list(r.vehiculos["matricula"]) == ["B"]   # el de 7 plazas sí se mantiene


# ─── Fix prioridad de reglas: gana el mínimo MÁS restrictivo ─────────────────────

def test_prioridad_potencia_max_entre_reglas():
    # "deportivo"(180) + "montaña"(150) sobre el mismo campo → debe quedar 180 (máximo)
    d, reglas = traducir_necesidades("quiero algo deportivo para la montaña")
    assert "montana" in reglas and "deportivo" in reglas
    assert d["potencia_min"] == 180


# ─── Validador de coherencia (candidato vs filtros pedidos) ──────────────────────

def test_validador_coherencia_detecta_incumplimientos():
    from agents.validador import Validador
    cat = _catalogo()
    val = Validador(catalogo=cat)
    cand = cat[cat["matricula"] == "A"]   # SUV Híbrido 150 CV, 30.000 €
    avisos = val.validar(cand, Filtros(potencia_min=200, precio_max=25000))
    assert any("potencia" in a for a in avisos)
    assert any("precio" in a for a in avisos)


def test_validador_coherencia_ok_si_cumple():
    from agents.validador import Validador
    cat = _catalogo()
    val = Validador(catalogo=cat)
    cand = cat[cat["matricula"] == "A"]
    avisos = val.validar(cand, Filtros(potencia_min=100, precio_max=35000, tipo_carroceria="SUV"))
    assert avisos == []


def test_buscador_ranking_potencia_si_se_pide():
    # Con potencia_min pedida, el primero debe ser el más potente (no el más nuevo/barato)
    r = Buscador(catalogo=_catalogo()).buscar(Filtros(potencia_min=100))
    assert int(r.vehiculos.iloc[0]["potencia_cv"]) == 204   # el C (204 CV) primero


# ─── Refinamientos relativos (mejora D) ──────────────────────────────────────────

def test_refinamiento_mas_barato_quita_min():
    from agents.perfilado import aplicar_refinamiento_relativo
    f = Filtros(precio_min=45000, potencia_min=180)
    f, aplic = aplicar_refinamiento_relativo("hay alguno de un precio menor?", f)
    assert "mas_barato" in aplic
    assert f.precio_min is None          # quita el suelo que bloqueaba bajar de precio


def test_refinamiento_mas_km_quita_tope():
    from agents.perfilado import aplicar_refinamiento_relativo
    f = Filtros(km_max=10000)
    f, _ = aplicar_refinamiento_relativo("con más km tienes?", f)
    assert f.km_max is None


def test_refinamiento_mas_potente_sube_potencia():
    from agents.perfilado import aplicar_refinamiento_relativo
    f = Filtros(potencia_min=150)
    f, _ = aplicar_refinamiento_relativo("algo más potente", f)
    assert f.potencia_min == 210


def test_refinamiento_no_aplica_sin_patron():
    from agents.perfilado import aplicar_refinamiento_relativo
    f = Filtros(precio_max=30000)
    f, aplic = aplicar_refinamiento_relativo("quiero un SUV rojo", f)
    assert aplic == [] and f.precio_max == 30000


# ── Cobertura de vocabulario de los refinamientos (bug 14/06: "más potencia"/"más
#    motor" eran no-ops porque el patrón solo casaba "más potente") ────────────────

def test_refinamiento_mas_potencia_palabra_real():
    # "más potencia" (la palabra que de verdad usa el usuario) DEBE subir potencia.
    from agents.perfilado import aplicar_refinamiento_relativo
    f = Filtros(potencia_min=150)
    f, aplic = aplicar_refinamiento_relativo("con más potencia?", f)
    assert "mas_potente" in aplic and f.potencia_min == 210


def test_refinamiento_mas_motor_y_sinonimos():
    from agents.perfilado import aplicar_refinamiento_relativo
    for frase in ["con más motor?", "que tenga más potencia", "más fuerte", "más rápido"]:
        f = Filtros(potencia_min=150)
        f, aplic = aplicar_refinamiento_relativo(frase, f)
        assert "mas_potente" in aplic, f"no detectó refuerzo de potencia en: {frase!r}"


def test_refinamiento_mas_potente_desde_cero_es_umbral_util():
    # Sin potencia previa, el 1er "más potencia" debe fijar un umbral que FILTRE de
    # verdad (excluye motores de acceso), no saltar a un valor que vacíe y se relaje.
    from agents.perfilado import aplicar_refinamiento_relativo
    f = Filtros()
    f, _ = aplicar_refinamiento_relativo("más potencia", f)
    assert f.potencia_min == 150


def test_refinamiento_menos_potencia():
    from agents.perfilado import aplicar_refinamiento_relativo
    f = Filtros(potencia_min=210)
    f, aplic = aplicar_refinamiento_relativo("mejor con menos potencia", f)
    assert "menos_potente" in aplic and f.potencia_min == 150


# ── Refinamientos ANCLADOS a los candidatos mostrados (mejora 14/06) ─────────────
# "más potencia" = más que el más potente que se recomendó, no una constante ciega.

def test_refinamiento_mas_potencia_anclado_a_lo_mostrado():
    from agents.perfilado import aplicar_refinamiento_relativo
    # Se mostraron coches de hasta 115 CV → "más potencia" pide > 115 (no 150 ni 210).
    f = Filtros()
    ref = {"potencia_max": 115, "potencia_min": 110}
    f, _ = aplicar_refinamiento_relativo("con más potencia?", f, ref)
    assert f.potencia_min == 116


def test_refinamiento_mas_barato_anclado_a_lo_mostrado():
    from agents.perfilado import aplicar_refinamiento_relativo
    # El más barato mostrado era 25.900 € → "más barato" pide < 25.900.
    f = Filtros(precio_min=20000, precio_max=30000)
    ref = {"precio_min": 25900, "precio_max": 28900}
    f, _ = aplicar_refinamiento_relativo("hay más baratos?", f, ref)
    assert f.precio_max == 25899 and f.precio_min is None


def test_refinamiento_mas_caro_anclado_a_lo_mostrado():
    from agents.perfilado import aplicar_refinamiento_relativo
    f = Filtros(precio_max=30000)
    ref = {"precio_min": 25900, "precio_max": 28900}
    f, _ = aplicar_refinamiento_relativo("algo más premium", f, ref)
    assert f.precio_min == 28901 and f.precio_max is None


def test_refinamiento_menos_potencia_anclado_pone_techo():
    # Se mostraron 390 CV → "no necesito tanta potencia" pone un TECHO < 390 (no toca el suelo).
    from agents.perfilado import aplicar_refinamiento_relativo
    f = Filtros(potencia_min=150)
    ref = {"potencia_max": 390, "potencia_min": 390}
    f, aplic = aplicar_refinamiento_relativo("no necesito tanta potencia", f, ref)
    assert "menos_potente" in aplic and f.potencia_max == 389 and f.potencia_min == 150


def test_buscador_aplica_potencia_max():
    # Catálogo: A=150, B=110, C=204 CV. Techo de 130 → solo B (110); A y C fuera.
    r = Buscador(catalogo=_catalogo()).buscar(Filtros(potencia_max=130))
    assert list(r.vehiculos["matricula"]) == ["B"]


def test_sanear_potencia_suelo_supera_techo_descarta_suelo():
    f = Filtros(potencia_min=200, potencia_max=150)
    sanear_filtros(f)
    assert f.potencia_min is None and f.potencia_max == 150


def test_refinamiento_sin_referencia_usa_fallback():
    # Sin referencia (1ª búsqueda) sigue funcionando el heurístico anterior.
    from agents.perfilado import aplicar_refinamiento_relativo
    f = Filtros(potencia_min=150)
    f, _ = aplicar_refinamiento_relativo("más potencia", f, None)
    assert f.potencia_min == 210


def test_aplicar_refinamiento_por_nombre():
    # El fallback LLM devuelve un nombre del conjunto cerrado; debe aplicar el mismo delta.
    from agents.perfilado import aplicar_refinamiento_por_nombre, REFINAMIENTOS_POR_NOMBRE
    assert {"mas_potente", "menos_potente", "mas_barato", "mas_caro",
            "mas_km", "menos_km", "mas_nuevo"} <= set(REFINAMIENTOS_POR_NOMBRE)
    f = Filtros(potencia_min=150)
    ok = aplicar_refinamiento_por_nombre("mas_potente", f, {"potencia_max": 200})
    assert ok and f.potencia_min == 201
    assert aplicar_refinamiento_por_nombre("intent_inexistente", f) is False


def test_deteccion_pregunta_vehiculo():
    # Preguntas factuales sobre el coche en foco → True (van al modo Q&A, no re-buscan).
    from agents.grafo import _es_pregunta_vehiculo
    for si in ["¿se puede financiar?", "cuántas plazas tiene?", "de qué color es?",
               "qué consumo tiene", "¿de qué año es?", "tiene maletero grande?"]:
        assert _es_pregunta_vehiculo(si), f"debería ser pregunta de vehículo: {si!r}"
    # Nuevas búsquedas / refinamientos NO deben confundirse con preguntas factuales.
    for no in ["quiero un CUPRA", "de gasolina", "más barato"]:
        assert not _es_pregunta_vehiculo(no), f"NO es pregunta de vehículo: {no!r}"


def test_gate_comparativo_solo_dispara_con_comparativo():
    # El LLM de fallback solo se llama si la frase trae un comparativo (control de latencia).
    from agents.grafo import _COMPARATIVO
    for si in ["uno con mejor motor", "que corra más", "no tan caro", "algo menos potente",
               "bastante más barato"]:
        assert _COMPARATIVO.search(si), f"debería detectar comparativo: {si!r}"
    for no in ["de gasolina", "cerca de Madrid", "un SUV rojo", "quiero un CUPRA"]:
        assert not _COMPARATIVO.search(no), f"NO debería disparar fallback: {no!r}"


def test_referencia_de_candidatos_extrae_agregados():
    import pandas as pd
    from agents.grafo import _referencia_de_candidatos
    df = pd.DataFrame({
        "potencia_cv": [110, 115, 150],
        "precio_eur":  [18290, 20400, 24000],
        "km":          [11200, 17900, 11983],
        "anio_modelo": [2024, 2025, 2025],
    })
    ref = _referencia_de_candidatos(df)
    assert ref["potencia_max"] == 150 and ref["precio_min"] == 18290
    assert ref["km_min"] == 11200 and ref["anio_max"] == 2025
    assert _referencia_de_candidatos(pd.DataFrame()) is None


# ─── "N plazas" / biplaza → plazas_max (filtro duro, avisa si no hay) ─────────────

def test_captura_2_plazas_como_plazas_max():
    from agents.perfilado import aplicar_cambio_plazas
    f = Filtros()
    aplicar_cambio_plazas("quiero un coche deportivo de 2 plazas", f)
    assert f.plazas_max == 2


def test_7_plazas_no_es_plazas_max():
    # "7 plazas" debe seguir yendo a familia_numerosa (plazas_min), no a plazas_max
    d, _ = traducir_necesidades("necesito 7 plazas")
    assert d.get("plazas_max") is None and d.get("plazas_min") == 7


def test_buscador_plazas_max_bloquea_si_no_hay():
    r = Buscador(catalogo=_catalogo()).buscar(Filtros(plazas_max=2))
    assert r.vacio() and ("num_asientos", 2) in r.bloqueados


def test_slot_ocupantes_cubierto_por_plazas_max():
    s = siguiente_slot(Filtros(plazas_max=2, precio_max=40000, combustible="Gasolina"), set())
    assert s is None or s["nombre"] != "ocupantes"


# ─── Gestión de estado: CAMBIO / NEGACIÓN de combustible (bug 14/06) ─────────────

def test_combustible_negacion_quita_el_pegado():
    # "que no sea eléctrico" debe desatascar el combustible previo (era el bug:
    # el chatbot seguía mostrando eléctricos). Queda sin restricción de combustible.
    f = Filtros(combustible="Eléctrico")
    _, ch = aplicar_cambio_combustible("más barato pero que no sea eléctrico", f)
    assert ch is True and f.combustible is None and f.combustible_in is None


def test_combustible_switch_a_familia_gasolina_diesel():
    f = Filtros(combustible="Eléctrico")
    _, ch = aplicar_cambio_combustible("de gasolina/diésel no hay más baratos?", f)
    assert ch is True and f.combustible is None
    assert set(f.combustible_in) == {"Gasolina", "Diésel"}


def test_combustible_switch_unico_hace_override():
    f = Filtros(combustible="Eléctrico", combustible_in=None)
    _, ch = aplicar_cambio_combustible("mejor gasolina", f)
    assert ch is True and f.combustible == "Gasolina" and f.combustible_in is None


def test_combustible_negacion_de_otro_no_toca_el_actual():
    # "sin diésel" con un eléctrico fijado no debe cambiar nada (no tiene diésel que quitar).
    f = Filtros(combustible="Eléctrico")
    _, ch = aplicar_cambio_combustible("sin diésel", f)
    assert ch is False and f.combustible == "Eléctrico"


def test_combustible_no_hay_es_disponibilidad_no_negacion():
    # "no hay eléctrico" niega DISPONIBILIDAD, no el combustible (la negación va detrás).
    f = Filtros()
    aplicar_cambio_combustible("no hay eléctrico por menos de 30k?", f)
    assert f.combustible == "Eléctrico"


# ─── Gestión de estado: ventana de precio degenerada (bug 14/06) ─────────────────

def test_precio_ventana_degenerada_descarta_suelo():
    # [30000, 30000] no casa con nadie → manda el techo reciente, se quita el suelo.
    f = Filtros(precio_min=30000, precio_max=30000)
    sanear_filtros(f)
    assert f.precio_min is None and f.precio_max == 30000


def test_precio_ventana_invertida_descarta_suelo():
    f = Filtros(precio_min=40000, precio_max=30000)
    sanear_filtros(f)
    assert f.precio_min is None and f.precio_max == 30000


def test_precio_ventana_valida_se_respeta():
    f = Filtros(precio_min=30000, precio_max=45000)
    sanear_filtros(f)
    assert f.precio_min == 30000 and f.precio_max == 45000


# ─── SUV ≡ Todo Terreno (bug 14/06: un Todo Terreno de 300 CV quedaba oculto) ─────

def test_sanear_unifica_suv_singular_a_ambos():
    f = Filtros(tipo_carroceria="SUV")
    sanear_filtros(f)
    assert f.tipo_carroceria is None
    assert set(f.tipo_carroceria_in) == {"SUV", "Todo Terreno"}


def test_sanear_unifica_todo_terreno_singular_a_ambos():
    f = Filtros(tipo_carroceria="Todo Terreno")
    sanear_filtros(f)
    assert set(f.tipo_carroceria_in) == {"SUV", "Todo Terreno"}


def test_sanear_completa_el_conjunto_si_falta_uno():
    f = Filtros(tipo_carroceria_in=["SUV"])
    sanear_filtros(f)
    assert set(f.tipo_carroceria_in) == {"SUV", "Todo Terreno"}


def test_sanear_no_toca_otras_carrocerias():
    f = Filtros(tipo_carroceria="Berlina")
    sanear_filtros(f)
    assert f.tipo_carroceria == "Berlina" and f.tipo_carroceria_in is None


# ─── Gestión de estado: CAMBIOS de plazas (reset, no acumulación) ────────────────

def test_estado_cambio_de_2_a_5_plazas():
    from agents.perfilado import aplicar_cambio_plazas
    f = Filtros(plazas_max=2, fabricante="CUPRA", potencia_min=180)
    aplicar_cambio_plazas("y de 5 plazas?", f)
    assert f.plazas_max is None and f.plazas_min is None   # 5 → sin restricción
    assert f.fabricante == "CUPRA" and f.potencia_min == 180  # el resto se mantiene


def test_estado_cambio_a_7_plazas():
    from agents.perfilado import aplicar_cambio_plazas
    f = Filtros(plazas_max=2)
    aplicar_cambio_plazas("mejor que sea de 7 plazas", f)
    assert f.plazas_min == 7 and f.plazas_max is None


def test_estado_plazas_en_palabras():
    from agents.perfilado import aplicar_cambio_plazas
    f = Filtros()
    aplicar_cambio_plazas("quiero un coche de dos plazas", f)
    assert f.plazas_max == 2


# ─── Gestión de estado: ELIMINACIONES ("olvida / quita / da igual") ──────────────

def test_estado_eliminar_plazas():
    from agents.perfilado import aplicar_eliminaciones
    f = Filtros(plazas_max=2)
    _, elim = aplicar_eliminaciones("vale, entonces olvida lo de 2 plazas", f)
    assert "plazas" in elim and f.plazas_max is None


def test_estado_eliminar_cambio():
    from agents.perfilado import aplicar_eliminaciones
    f = Filtros(transmision_tipo="automatico")
    aplicar_eliminaciones("olvida lo del cambio automático", f)
    assert f.transmision_tipo is None


def test_estado_eliminar_km():
    from agents.perfilado import aplicar_eliminaciones
    f = Filtros(km_max=80000)
    aplicar_eliminaciones("quita el filtro de kilometraje", f)
    assert f.km_max is None


def test_estado_eliminar_combustible():
    from agents.perfilado import aplicar_eliminaciones
    f = Filtros(combustible="Diésel")
    aplicar_eliminaciones("me da igual gasolina o diésel", f)
    assert f.combustible is None


def test_estado_eliminar_presupuesto():
    from agents.perfilado import aplicar_eliminaciones
    f = Filtros(precio_min=45000)
    aplicar_eliminaciones("me da igual el presupuesto", f)
    assert f.precio_min is None


def test_estado_eliminar_potencia():
    from agents.perfilado import aplicar_eliminaciones
    f = Filtros(potencia_min=200)
    aplicar_eliminaciones("no me importa la potencia", f)
    assert f.potencia_min is None


def test_estado_no_deportivo_quita_potencia():
    from agents.perfilado import aplicar_eliminaciones
    f = Filtros(potencia_min=180)
    aplicar_eliminaciones("no hace falta que sea deportivo", f)
    assert f.potencia_min is None


# ─── Reinicio total y relajaciones "también me vale" ─────────────────────────────

def test_es_reinicio_detecta():
    from agents.perfilado import es_reinicio
    assert es_reinicio("olvida todo, ahora quiero un SUV familiar")
    assert es_reinicio("volvamos a empezar")
    assert es_reinicio("empieza de nuevo")
    assert not es_reinicio("vale, olvida lo de 2 plazas")   # eliminación puntual, no reinicio
    assert not es_reinicio("quiero un coche deportivo")


def test_relajacion_transmision_tambien():
    from agents.perfilado import aplicar_eliminaciones
    f = Filtros(transmision_tipo="automatico")
    aplicar_eliminaciones("manual también me vale", f)
    assert f.transmision_tipo is None


def test_relajacion_combustible_tambien():
    from agents.perfilado import aplicar_eliminaciones
    f = Filtros(combustible="Diésel")
    aplicar_eliminaciones("pues busca gasolina también", f)
    assert f.combustible is None


# ─── Cambio de arquetipo, saneo y mantén-solo ────────────────────────────────────

def test_exclusion_caracter_familiar_quita_potencia():
    from agents.perfilado import aplicar_exclusion_caracter
    f = Filtros(potencia_min=180, fabricante="CUPRA")
    _, cambio = aplicar_exclusion_caracter("entonces mejor algo familiar", f)
    assert cambio and f.potencia_min is None


def test_exclusion_caracter_no_actua_si_tambien_deportivo():
    from agents.perfilado import aplicar_exclusion_caracter
    f = Filtros(potencia_min=180)
    _, cambio = aplicar_exclusion_caracter("quiero algo deportivo y familiar", f)
    assert not cambio and f.potencia_min == 180


def test_sanear_combustible_explicito_limpia_in():
    from agents.perfilado import sanear_filtros
    f = Filtros(combustible="Gasolina", combustible_in=["Eléctrico", "Híbrido"])
    sanear_filtros(f)
    assert f.combustible_in is None


def test_manten_solo_es_reinicio():
    from agents.perfilado import es_reinicio
    assert es_reinicio("mantén solo que sea automatico y menos de 25000")
    assert es_reinicio("deja solo el presupuesto")


# ─── Reglas: premium / marcas alemanas / esquiar ─────────────────────────────────

def test_regla_premium_da_cupra():
    d, reglas = traducir_necesidades("quiero un coche premium de segunda mano")
    assert "premium" in reglas and d.get("fabricante") == "CUPRA"


def test_regla_marcas_alemanas_da_cupra():
    d, _ = traducir_necesidades("quiero un coche tipo BMW, Audi o Mercedes")
    assert d.get("fabricante") == "CUPRA"


def test_regla_esquiar_es_montana():
    d, reglas = traducir_necesidades("busco un coche para ir a esquiar")
    assert "montana" in reglas and "SUV" in d.get("tipo_carroceria_in", [])


# ─── Plazas como filtro DURO (decisión 07/06: bloqueo duro de plazas) ────────────
# plazas_min NO se relaja: si no hay stock con esas plazas, el resultado es vacío y
# se registra en .bloqueados; los demás filtros (blandos) se relajan en torno a ella.

def test_buscador_plazas_bloqueo_duro_sin_stock():
    cat = _catalogo()[_catalogo()["num_asientos"] < 7]   # quita el único de 7 plazas
    r = Buscador(catalogo=cat).buscar(Filtros(plazas_min=7))
    assert r.vacio()                              # NO se relaja → resultado vacío
    assert ("num_asientos", 7) in r.bloqueados
    assert r.relajados == []                      # no es un filtro relajado, es bloqueo


def test_buscador_plazas_dura_relaja_soft_alrededor():
    # 7 plazas (duro) + Eléctrico (blando): el único de 7 plazas (B) es gasolina →
    # el combustible se relaja en torno a las plazas, no al revés.
    r = Buscador(catalogo=_catalogo()).buscar(Filtros(plazas_min=7, combustible="Eléctrico"))
    assert list(r.vehiculos["matricula"]) == ["B"]        # las 7 plazas se respetan
    assert ("combustible", "Eléctrico") in r.relajados    # el combustible se relajó
    assert r.bloqueados == []                             # las plazas SÍ tenían stock


# ─── Merge multi-turno: conservar el perfil entre turnos (regresión) ─────────────
# Bug detectado en validación E2E (07/06): al responder una pregunta de perfilado con
# texto que no extrae filtro duro (p.ej. "para 1 o 2 personas"), el turno no fusionaba
# con el perfil previo y se perdía → caía a responder_general (respuesta genérica
# alucinada). El merge debe conservar el perfil siempre que exista perfil previo.

def test_merge_conserva_perfil_cuando_turno_no_extrae_filtros():
    from agents.grafo import _merge_filtros
    previos = Filtros(precio_max=30000, combustible_in=["Eléctrico", "Híbrido"])
    nuevo   = Filtros()   # turno sin filtros (respuesta tipo "para 1 o 2 personas")
    merged  = _merge_filtros(previos, nuevo)
    assert merged.precio_max == 30000
    assert set(merged.combustible_in) == {"Eléctrico", "Híbrido"}
    assert merged.tiene_filtros()        # el perfil sobrevive → NO cae a responder_general


def test_merge_turno_nuevo_sobreescribe_y_conserva_el_resto():
    from agents.grafo import _merge_filtros
    previos = Filtros(precio_max=30000, combustible_in=["Eléctrico", "Híbrido"])
    nuevo   = Filtros(transmision_tipo="automatico")   # turno que sí aporta algo
    merged  = _merge_filtros(previos, nuevo)
    assert merged.transmision_tipo == "automatico"     # lo nuevo entra
    assert merged.precio_max == 30000                  # lo previo se conserva
    assert set(merged.combustible_in) == {"Eléctrico", "Híbrido"}
