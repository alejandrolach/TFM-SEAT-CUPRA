"""Tests del Buscador (filtros pandas sobre el catálogo gold). Usa un catálogo
sintético inyectado — sin parquet ni red."""
from types import SimpleNamespace

import pandas as pd

from agents.buscador import Buscador

_CAMPOS = [
    "fabricante", "carline", "combustible", "transmision_tipo", "tipo_carroceria",
    "color", "ciudad", "linea_equipamiento", "eficiencia",
    "precio_min", "precio_max", "km_max", "anio_min", "anio_max",
    "potencia_min", "cuota_max",
]


def F(**kw):
    """Construye un objeto de filtros (el Buscador accede por getattr)."""
    base = {c: None for c in _CAMPOS}
    base.update(kw)
    return SimpleNamespace(**base)


def _catalogo():
    return pd.DataFrame([
        {"matricula": "AAA", "fabricante": "CUPRA", "carline": "Formentor",
         "combustible": "Gasolina", "transmision_tipo": "automatico",
         "tipo_carroceria": "SUV", "color": "Negro", "ciudad": "Barcelona",
         "linea_equipamiento": "VZ", "eficiencia": "C", "precio_eur": 34000,
         "km": 10000, "anio_modelo": 2022, "potencia_cv": 150, "cuota_mensual_eur": 300},
        {"matricula": "BBB", "fabricante": "SEAT", "carline": "Leon",
         "combustible": "Diesel", "transmision_tipo": "manual",
         "tipo_carroceria": "Compacto", "color": "Blanco", "ciudad": "Madrid",
         "linea_equipamiento": "Style", "eficiencia": "B", "precio_eur": 18000,
         "km": 60000, "anio_modelo": 2019, "potencia_cv": 110, "cuota_mensual_eur": 150},
        {"matricula": "CCC", "fabricante": "CUPRA", "carline": "Born",
         "combustible": "Electrico", "transmision_tipo": "automatico",
         "tipo_carroceria": "Compacto", "color": "Gris", "ciudad": "Barcelona",
         "linea_equipamiento": "Advanced", "eficiencia": "A", "precio_eur": 29000,
         "km": 5000, "anio_modelo": 2023, "potencia_cv": 204, "cuota_mensual_eur": 260},
    ])


def test_filtro_categorico_case_insensitive():
    b = Buscador(catalogo=_catalogo())
    r = b.buscar(F(fabricante="cupra"))   # en minúsculas a propósito
    assert set(r.vehiculos["matricula"]) == {"AAA", "CCC"}


def test_filtro_precio_max():
    b = Buscador(catalogo=_catalogo())
    r = b.buscar(F(precio_max=20000))
    assert list(r.vehiculos["matricula"]) == ["BBB"]


def test_orden_anio_desc_luego_precio_asc():
    b = Buscador(catalogo=_catalogo())
    r = b.buscar(F())   # sin filtros → todos, ordenados
    assert list(r.vehiculos["matricula"]) == ["CCC", "AAA", "BBB"]  # 2023, 2022, 2019


def test_filtro_que_vaciaria_se_relaja_y_se_reporta():
    b = Buscador(catalogo=_catalogo())
    # fabricante CUPRA → {AAA,CCC}; precio<=1000 vaciaría → se relaja (no se aplica)
    r = b.buscar(F(fabricante="CUPRA", precio_max=1000))
    assert not r.vacio()
    assert set(r.vehiculos["matricula"]) == {"AAA", "CCC"}
    assert any("precio" in s for s in r.filtros_sin_match)


def test_total_matches_y_tope():
    b = Buscador(catalogo=_catalogo())
    r = b.buscar(F(), max_resultados=2)
    assert r.total_matches == 3          # cuenta antes de recortar
    assert len(r.vehiculos) == 2         # recortado al tope
