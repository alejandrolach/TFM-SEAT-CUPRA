"""
validador.py — Agente Validador.

Verifica que los candidatos seleccionados por el Recomendador existen realmente
en el catálogo y que sus datos no han sido alterados.

Estrategia (estructural, sin regex ni LLM):
  1. Comprueba que cada matrícula de los candidatos existe en el catálogo gold.
  2. Comprueba que precio, km y año de cada candidato coinciden con los del catálogo.
  3. Devuelve una lista de advertencias (vacía si todo es correcto).

Sin LLM — validación puramente estructural contra el catálogo.

Uso:
    from agents.validador import Validador

    val = Validador()                          # carga su propio catálogo
    val = Validador(catalogo=buscador.catalogo) # reutiliza el del Buscador (recomendado)

    avisos = val.validar(candidatos_df)
    if avisos:
        for a in avisos: print(f"Advertencia: {a}")

Uso directo (test):
    python -m agents.validador
"""

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L44   def   _cerca()
#   L48   def   _incumplimientos()  — Lista de criterios PEDIDOS que un candidato NO cumple (coheren
#   L111  class Validador()  — Valida los candidatos del Recomendador contra el catálogo gold
#     L114  def   __init__()  — Args:
#     L139  def   validar()  — Comprueba que los candidatos existen en el catálogo y sus dato
#   L201  def   main()
# ╚═══ fin del índice ═══

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import pandas as pd

_HERE = Path(__file__).resolve().parent
ROOT  = _HERE.parent

DEFAULT_GOLD_DIR = str(ROOT / "data" / "gold")

TOL_PRECIO = 0.01   # ±1% (cubre posibles redondeos por roundtrip parquet)
TOL_KM     = 0.01   # ±1%


def _cerca(val: float, ref: float, tol: float) -> bool:
    return abs(val - ref) / (abs(ref) + 1) <= tol


def _incumplimientos(row: pd.Series, filtros) -> list[str]:
    """Lista de criterios PEDIDOS que un candidato NO cumple (coherencia).

    Margen del 0.1% en numéricos para no marcar incumplimientos por redondeo del
    roundtrip parquet. Devuelve descripciones legibles (sin la matrícula, que añade
    el llamador)."""
    out: list[str] = []

    def g(col):
        v = row.get(col)
        return float(v) if pd.notna(v) else None

    def gs(col):
        v = row.get(col)
        return str(v).lower() if pd.notna(v) else None

    f = filtros
    precio, km, pot = g("precio_eur"), g("km"), g("potencia_cv")
    anio, cuota, entrada = g("anio_modelo"), g("cuota_mensual_eur"), g("entrada_inicial_eur")
    plazas = g("num_asientos")

    if getattr(f, "precio_max", None) is not None and precio is not None and precio > f.precio_max * 1.001:
        out.append(f"precio {int(precio)}€ supera el máximo pedido {int(f.precio_max)}€")
    if getattr(f, "precio_min", None) is not None and precio is not None and precio < f.precio_min * 0.999:
        out.append(f"precio {int(precio)}€ por debajo del mínimo pedido {int(f.precio_min)}€")
    if getattr(f, "km_max", None) is not None and km is not None and km > f.km_max * 1.001:
        out.append(f"km {int(km)} supera el máximo pedido {int(f.km_max)}")
    if getattr(f, "potencia_min", None) is not None and pot is not None and pot < f.potencia_min * 0.999:
        out.append(f"potencia {int(pot)} CV por debajo de la pedida {int(f.potencia_min)} CV")
    if getattr(f, "potencia_max", None) is not None and pot is not None and pot > f.potencia_max * 1.001:
        out.append(f"potencia {int(pot)} CV supera la pedida (máx {int(f.potencia_max)} CV)")
    if getattr(f, "anio_min", None) is not None and anio is not None and anio < f.anio_min:
        out.append(f"año {int(anio)} anterior al pedido {int(f.anio_min)}")
    if getattr(f, "cuota_max", None) is not None and cuota is not None and cuota > f.cuota_max * 1.001:
        out.append(f"cuota {int(cuota)}€/mes supera la pedida {int(f.cuota_max)}€")
    if getattr(f, "plazas_min", None) is not None and plazas is not None and plazas < f.plazas_min:
        out.append(f"{int(plazas)} plazas, menos de las pedidas {int(f.plazas_min)}")
    if getattr(f, "plazas_max", None) is not None and plazas is not None and plazas > f.plazas_max:
        out.append(f"{int(plazas)} plazas, más de las pedidas (máx {int(f.plazas_max)})")
    if getattr(f, "sin_entrada", None) is True and entrada is not None and entrada > 0:
        out.append(f"requiere entrada de {int(entrada)}€ (se pidió sin entrada)")

    comb = gs("combustible")
    if getattr(f, "combustible", None) and comb and comb != str(f.combustible).lower():
        out.append(f"combustible {row.get('combustible')} ≠ pedido {f.combustible}")
    elif getattr(f, "combustible_in", None) and comb and comb not in [str(x).lower() for x in f.combustible_in]:
        out.append(f"combustible {row.get('combustible')} fuera de {f.combustible_in}")

    carro = gs("tipo_carroceria")
    if getattr(f, "tipo_carroceria", None) and carro and carro != str(f.tipo_carroceria).lower():
        out.append(f"carrocería {row.get('tipo_carroceria')} ≠ pedida {f.tipo_carroceria}")
    elif getattr(f, "tipo_carroceria_in", None) and carro and carro not in [str(x).lower() for x in f.tipo_carroceria_in]:
        out.append(f"carrocería {row.get('tipo_carroceria')} fuera de {f.tipo_carroceria_in}")

    trans = gs("transmision_tipo")
    if getattr(f, "transmision_tipo", None) and trans and trans != str(f.transmision_tipo).lower():
        out.append(f"cambio {row.get('transmision_tipo')} ≠ pedido {f.transmision_tipo}")

    return out


# ─── Agente ───────────────────────────────────────────────────────────────────

class Validador:
    """Valida los candidatos del Recomendador contra el catálogo gold."""

    def __init__(
        self,
        gold_dir: str = DEFAULT_GOLD_DIR,
        catalogo: Optional[pd.DataFrame] = None,
    ):
        """
        Args:
            gold_dir:  ruta a la carpeta gold (ignorada si se pasa `catalogo`).
            catalogo:  DataFrame ya cargado (evita duplicar el catálogo en RAM).
                       Debe contener la columna `matricula`.
        """
        if catalogo is not None:
            df = catalogo
        else:
            path = Path(gold_dir) / "gold_catalogo_estructurado.parquet"
            df = pd.read_parquet(path)

        # Indexamos por matrícula para look-up O(1)
        if "matricula" not in df.columns:
            self._catalogo = df  # estará vacío de matrículas, validar devolverá []
        elif df.index.name == "matricula":
            self._catalogo = df
        else:
            self._catalogo = df.set_index("matricula")

    def validar(self, candidatos: pd.DataFrame, filtros=None) -> list[str]:
        """
        Comprueba que los candidatos existen en el catálogo y sus datos son correctos.
        Si se pasan `filtros`, además valida la COHERENCIA: que cada candidato cumpla
        los criterios que pidió el usuario (avisa de los que no, p. ej. un coche por
        encima del presupuesto o por debajo de la potencia pedida).

        Args:
            candidatos: DataFrame con los vehículos que el Recomendador pasó al LLM.
            filtros:    objeto Filtros del usuario (opcional). Si se da, se valida coherencia.

        Returns:
            Lista de advertencias (vacía si todo es correcto).
        """
        if candidatos is None or candidatos.empty:
            return []

        avisos: list[str] = []

        for _, row in candidatos.iterrows():
            mat = row.get("matricula")
            if not mat:
                continue

            if mat not in self._catalogo.index:
                avisos.append(f"Matrícula {mat} no encontrada en el catálogo")
                continue

            ref = self._catalogo.loc[mat]

            # Precio
            if pd.notna(row.get("precio_eur")) and pd.notna(ref.get("precio_eur")):
                if not _cerca(float(row["precio_eur"]), float(ref["precio_eur"]), TOL_PRECIO):
                    avisos.append(
                        f"{mat}: precio {row['precio_eur']} € "
                        f"≠ catálogo {ref['precio_eur']} €"
                    )

            # Kilómetros
            if pd.notna(row.get("km")) and pd.notna(ref.get("km")):
                if not _cerca(float(row["km"]), float(ref["km"]), TOL_KM):
                    avisos.append(
                        f"{mat}: km {row['km']} ≠ catálogo {ref['km']}"
                    )

            # Año
            if pd.notna(row.get("anio_modelo")) and pd.notna(ref.get("anio_modelo")):
                if int(row["anio_modelo"]) != int(ref["anio_modelo"]):
                    avisos.append(
                        f"{mat}: año {int(row['anio_modelo'])} "
                        f"≠ catálogo {int(ref['anio_modelo'])}"
                    )

            # Coherencia con lo pedido (solo si se pasan filtros)
            if filtros is not None:
                avisos.extend(f"{mat}: {inc}" for inc in _incumplimientos(row, filtros))

        return avisos


# ─── Main (test) ──────────────────────────────────────────────────────────────

def main() -> int:
    val = Validador()

    catalogo = val._catalogo.reset_index()
    muestra  = catalogo[["matricula", "precio_eur", "km", "anio_modelo"]].head(3).copy()

    # Caso OK
    avisos_ok = val.validar(muestra)
    print(f"Candidatos correctos → avisos: {avisos_ok or ['ninguno']}")

    # Caso con error: precio manipulado
    muestra_mal = muestra.copy()
    muestra_mal.loc[muestra_mal.index[0], "precio_eur"] = 99999
    avisos_mal = val.validar(muestra_mal)
    print(f"Candidato con precio incorrecto → avisos: {avisos_mal}")

    # Caso con matrícula inexistente
    muestra_fake = muestra.copy()
    muestra_fake.loc[muestra_fake.index[0], "matricula"] = "0000XXX"
    avisos_fake = val.validar(muestra_fake)
    print(f"Matrícula inventada → avisos: {avisos_fake}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
