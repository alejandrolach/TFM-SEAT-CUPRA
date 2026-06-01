"""Tests de la fusión de rankings (Reciprocal Rank Fusion) usada en los modos
D y E del evaluador."""
from scripts.evaluar_recomendador import rrf_fusion


def test_rrf_premia_aparecer_en_ambas_listas():
    a = ["x", "y", "z"]
    b = ["y", "w"]
    out = rrf_fusion(a, b)
    # 'y' aparece en ambas (rank 1 en a, rank 0 en b) → debe quedar primero
    assert out[0] == "y"
    assert set(out) == {"x", "y", "z", "w"}


def test_rrf_ponderado_favorece_la_lista_con_mas_peso():
    a = ["A1"]   # top del Buscador
    b = ["B1"]   # top de FAISS
    assert rrf_fusion(a, b, w_a=0.7, w_b=0.3)[0] == "A1"
    assert rrf_fusion(a, b, w_a=0.3, w_b=0.7)[0] == "B1"


def test_rrf_listas_vacias_o_parciales():
    assert rrf_fusion([], []) == []
    assert rrf_fusion(["a"], []) == ["a"]
    assert rrf_fusion([], ["b"]) == ["b"]


def test_rrf_ignora_matriculas_vacias():
    # None/"" no deben colarse en el ranking
    assert rrf_fusion(["a", None, ""], []) == ["a"]
