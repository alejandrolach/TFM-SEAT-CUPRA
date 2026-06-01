"""Tests del guardrail anti-scrape-parcial (incidente 01/06/2026).

Verifican la lógica de umbral que decide si una promoción bronze→silver debe
rechazarse por traer un lote anómalamente pequeño.
"""
from processing.bronze_to_silver_v2 import umbral_promocion, lote_es_anomalo


def test_umbral_usa_suelo_absoluto_cuando_el_ratio_es_menor():
    # 0,5 × 3835 = 1917 < 2000 → gana el suelo absoluto
    assert umbral_promocion(3835, 2000, 0.5) == 2000


def test_umbral_usa_el_ratio_cuando_supera_el_suelo():
    # 0,5 × 8000 = 4000 > 2000 → gana el ratio
    assert umbral_promocion(8000, 2000, 0.5) == 4000


def test_scrape_parcial_del_incidente_es_anomalo():
    # 723 coches con 3835 activos previos (caso real del 01/06) → rechazar
    assert lote_es_anomalo(723, 3835) is True


def test_scrape_completo_no_es_anomalo():
    # 3705 coches (el re-scrape que curó la cadena) → aceptar
    assert lote_es_anomalo(3705, 3835) is False


def test_bootstrap_sin_lifecycle_previo_nunca_es_anomalo():
    # primera carga histórica (0 activos previos) → guardrail desactivado
    assert lote_es_anomalo(50, 0) is False


def test_limite_exacto_es_estricto():
    # n_clean == umbral → NO anómalo; justo por debajo → anómalo
    assert lote_es_anomalo(2000, 3835) is False
    assert lote_es_anomalo(1999, 3835) is True
