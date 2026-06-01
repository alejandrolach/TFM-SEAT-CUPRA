"""Tests del Validador (fact-check estructural de candidatos contra el catálogo).
Usa un catálogo sintético inyectado — sin parquet ni red."""
import pandas as pd

from agents.validador import Validador


def _catalogo():
    return pd.DataFrame([
        {"matricula": "AAA", "precio_eur": 34000, "km": 10000, "anio_modelo": 2022},
        {"matricula": "BBB", "precio_eur": 18000, "km": 60000, "anio_modelo": 2019},
    ])


def test_candidatos_correctos_no_generan_avisos():
    v = Validador(catalogo=_catalogo())
    assert v.validar(_catalogo()) == []


def test_precio_manipulado_genera_aviso():
    v = Validador(catalogo=_catalogo())
    cands = _catalogo().copy()
    cands.loc[0, "precio_eur"] = 99999      # alucinación de precio
    avisos = v.validar(cands)
    assert len(avisos) == 1
    assert "AAA" in avisos[0]


def test_matricula_inexistente_genera_aviso():
    v = Validador(catalogo=_catalogo())
    cands = pd.DataFrame([{"matricula": "ZZZ", "precio_eur": 1, "km": 1, "anio_modelo": 2020}])
    avisos = v.validar(cands)
    assert any("ZZZ" in a for a in avisos)


def test_tolerancia_1pct_no_genera_aviso():
    v = Validador(catalogo=_catalogo())
    cands = _catalogo().copy()
    cands.loc[0, "precio_eur"] = 34000 * 1.005   # +0,5%, dentro de ±1% (roundtrip parquet)
    assert v.validar(cands) == []


def test_candidatos_vacios_no_revientan():
    v = Validador(catalogo=_catalogo())
    assert v.validar(pd.DataFrame()) == []
    assert v.validar(None) == []
