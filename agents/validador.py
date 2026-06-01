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

    def validar(self, candidatos: pd.DataFrame) -> list[str]:
        """
        Comprueba que los candidatos existen en el catálogo y sus datos son correctos.

        Args:
            candidatos: DataFrame con los vehículos que el Recomendador pasó al LLM.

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
