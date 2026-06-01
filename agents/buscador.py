"""
buscador.py — Agente Buscador.

Aplica los filtros estructurados del Interpretador sobre gold_catalogo_estructurado
y devuelve los vehículos que cumplen los criterios.

Fuente de datos: gold_catalogo_estructurado.parquet
Sin LLM — lógica puramente pandas.

Uso como módulo:
    from agents.interpretador import Interpretador, Filtros
    from agents.buscador import Buscador

    agente = Buscador()
    filtros = Filtros(tipo_carroceria="SUV", precio_max=28000)
    resultados = agente.buscar(filtros)
    print(resultados)

Uso directo (test):
    python -m agents.buscador
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
ROOT  = _HERE.parent

DEFAULT_GOLD_DIR = str(ROOT / "data" / "gold")
MAX_RESULTADOS   = 50   # techo de filas que devuelve el Buscador al Recomendador


# ─── Resultado ────────────────────────────────────────────────────────────────

@dataclass
class ResultadoBusqueda:
    vehiculos:        pd.DataFrame   # filas del catálogo que cumplen los filtros
    total_matches:    int            # nº de coches antes de recortar a MAX_RESULTADOS
    filtros_usados:   list[str]      # descripción legible de los filtros aplicados
    filtros_sin_match: list[str]     # filtros que no encontraron ningún resultado

    def vacio(self) -> bool:
        return len(self.vehiculos) == 0

    def __str__(self) -> str:
        lineas = [
            f"Resultados: {len(self.vehiculos)} vehículos"
            + (
                f" (de {self.total_matches} totales)"
                if self.total_matches > len(self.vehiculos) else ""
            ),
        ]
        if self.filtros_usados:
            lineas.append("Filtros aplicados: " + " | ".join(self.filtros_usados))
        if self.filtros_sin_match:
            lineas.append("Sin resultados para: " + ", ".join(self.filtros_sin_match))
        return "\n".join(lineas)


# ─── Agente ───────────────────────────────────────────────────────────────────

class Buscador:
    """Filtra el catálogo gold con los filtros del Interpretador."""

    def __init__(
        self,
        gold_dir: str = DEFAULT_GOLD_DIR,
        catalogo: Optional[pd.DataFrame] = None,
    ):
        """
        Args:
            gold_dir: ruta a la carpeta gold (ignorada si se pasa `catalogo`).
            catalogo: DataFrame ya cargado (evita relectura del parquet en pipelines compuestos).
        """
        if catalogo is not None:
            self._catalogo = catalogo
        else:
            path = Path(gold_dir) / "gold_catalogo_estructurado.parquet"
            self._catalogo = pd.read_parquet(path)
        logger.info("Catálogo cargado: %d vehículos activos", len(self._catalogo))

    @property
    def catalogo(self) -> pd.DataFrame:
        """Acceso de solo lectura al catálogo (para reutilizar por otros agentes)."""
        return self._catalogo

    # ── Búsqueda principal ────────────────────────────────────────────────

    def buscar(
        self,
        filtros: Any,
        max_resultados: int = MAX_RESULTADOS,
    ) -> ResultadoBusqueda:
        """
        Aplica los filtros del Interpretador sobre el catálogo.
        `filtros` es un objeto Filtros o cualquier objeto con los mismos atributos.
        """
        df = self._catalogo.copy()
        usados:    list[str] = []
        sin_match: list[str] = []

        def aplicar(columna: str, valor: Any, op: str = "cat") -> None:
            nonlocal df
            if valor is None:
                return
            antes = len(df)
            if op == "cat":
                mask = df[columna].str.lower() == str(valor).lower()
                df_nuevo = df[mask]
                desc     = f"{columna}={valor}"
            elif op == "<=":
                df_nuevo = df[df[columna].notna() & (df[columna] <= valor)]
                desc     = f"{columna}<={valor}"
            elif op == ">=":
                df_nuevo = df[df[columna].notna() & (df[columna] >= valor)]
                desc     = f"{columna}>={valor}"
            else:
                return

            if len(df_nuevo) == 0:
                sin_match.append(f"{columna}={valor} (había {antes})")
            else:
                df = df_nuevo
                usados.append(desc)

        # Categóricos
        aplicar("fabricante",          getattr(filtros, "fabricante",          None))
        aplicar("carline",             getattr(filtros, "carline",             None))
        aplicar("combustible",         getattr(filtros, "combustible",         None))
        aplicar("transmision_tipo",    getattr(filtros, "transmision_tipo",    None))
        aplicar("tipo_carroceria",     getattr(filtros, "tipo_carroceria",     None))
        aplicar("color",               getattr(filtros, "color",               None))
        aplicar("ciudad",              getattr(filtros, "ciudad",              None))
        aplicar("linea_equipamiento",  getattr(filtros, "linea_equipamiento",  None))
        aplicar("eficiencia",          getattr(filtros, "eficiencia",          None))

        # Numéricos
        aplicar("precio_eur",          getattr(filtros, "precio_min",   None), ">=")
        aplicar("precio_eur",          getattr(filtros, "precio_max",   None), "<=")
        aplicar("km",                  getattr(filtros, "km_max",       None), "<=")
        aplicar("anio_modelo",         getattr(filtros, "anio_min",     None), ">=")
        aplicar("anio_modelo",         getattr(filtros, "anio_max",     None), "<=")
        aplicar("potencia_cv",         getattr(filtros, "potencia_min", None), ">=")
        aplicar("cuota_mensual_eur",   getattr(filtros, "cuota_max",    None), "<=")

        total = len(df)

        # Ordenar: primero más recientes, luego más baratos
        df = df.sort_values(
            ["anio_modelo", "precio_eur"],
            ascending=[False, True],
        ).head(max_resultados)

        return ResultadoBusqueda(
            vehiculos=df.reset_index(drop=True),
            total_matches=total,
            filtros_usados=usados,
            filtros_sin_match=sin_match,
        )


# ─── Main (test) ──────────────────────────────────────────────────────────────

def main() -> int:
    from agents.interpretador import Filtros

    casos = [
        Filtros(tipo_carroceria="SUV", combustible="Híbrido",
                transmision_tipo="automatico", precio_max=28000),
        Filtros(carline="León", combustible="Diésel", km_max=50000),
        Filtros(fabricante="CUPRA", precio_max=35000),
    ]

    agente = Buscador()

    for filtros in casos:
        print(f"\n{'─' * 60}")
        print(f"Filtros: {filtros.como_dict()}")
        resultado = agente.buscar(filtros)
        print(resultado)
        if not resultado.vacio():
            cols = ["matricula", "modelo", "combustible", "transmision_tipo",
                    "tipo_carroceria", "precio_eur", "km", "anio_modelo", "ciudad"]
            cols_presentes = [c for c in cols if c in resultado.vehiculos.columns]
            print(resultado.vehiculos[cols_presentes].head(5).to_string(index=False))

    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main())
