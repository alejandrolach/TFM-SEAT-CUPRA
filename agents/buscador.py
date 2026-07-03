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

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L44   class ResultadoBusqueda()
#     L52   def   vacio()
#     L55   def   __str__()
#   L72   class Buscador()  — Filtra el catálogo gold con los filtros del Interpretador.
#     L75   def   __init__()  — Args:
#     L93   def   catalogo()  — Acceso de solo lectura al catálogo (para reutilizar por otros
#     L99   def   buscar()  — Aplica los filtros del Interpretador sobre el catálogo.
#   L229  def   main()
# ╚═══ fin del índice ═══

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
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
    relajados:        list = field(default_factory=list)  # [(columna, valor)] de filtros relajados (blandos)
    bloqueados:       list = field(default_factory=list)  # [(columna, valor)] de requisitos DUROS sin stock (p.ej. plazas)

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
        relajados: list      = []   # (columna, valor) de los filtros blandos que se relajaron
        bloqueados: list     = []   # (columna, valor) de requisitos DUROS sin stock (no se relajan)

        def aplicar(columna: str, valor: Any, op: str = "cat", duro: bool = False) -> None:
            """Aplica un filtro sobre el df acumulado.

            Por defecto los filtros son BLANDOS: si dejan 0 resultados no se aplican
            (se relajan) y se registran en `relajados`. Con `duro=True` el filtro es
            INNEGOCIABLE (p.ej. plazas): se aplica aunque vacíe el resultado y se
            registra en `bloqueados`; así los filtros blandos posteriores se relajan
            en torno a la restricción dura en vez de ignorarla.
            """
            nonlocal df
            if valor is None or valor == []:
                return
            if len(df) == 0:        # un filtro duro anterior ya vació el resultado
                return
            antes = len(df)
            if op == "cat":
                mask = df[columna].str.lower() == str(valor).lower()
                df_nuevo = df[mask]
                desc     = f"{columna}={valor}"
            elif op == "isin":
                opciones = [str(v).lower() for v in valor]
                df_nuevo = df[df[columna].str.lower().isin(opciones)]
                desc     = f"{columna} in {list(valor)}"
            elif op == "==":
                df_nuevo = df[df[columna].notna() & (df[columna] == valor)]
                desc     = f"{columna}=={valor}"
            elif op == "<=":
                df_nuevo = df[df[columna].notna() & (df[columna] <= valor)]
                desc     = f"{columna}<={valor}"
            elif op == ">=":
                df_nuevo = df[df[columna].notna() & (df[columna] >= valor)]
                desc     = f"{columna}>={valor}"
            else:
                return

            if len(df_nuevo) == 0:
                if duro:
                    # Requisito innegociable (p.ej. plazas): NO se relaja → resultado vacío.
                    df = df_nuevo
                    bloqueados.append((columna, valor))
                else:
                    sin_match.append(f"{columna}={valor} (había {antes})")
                    relajados.append((columna, valor))
            else:
                df = df_nuevo
                usados.append(desc)

        # Restricción DURA primero: las plazas son un requisito físico innegociable.
        # Al aplicarla la primera, los filtros blandos siguientes se relajan en torno
        # a ella (preferimos relajar combustible/precio antes que ignorar las plazas).
        aplicar("num_asientos",        getattr(filtros, "plazas_min",   None), ">=", duro=True)
        aplicar("num_asientos",        getattr(filtros, "plazas_max",   None), "<=", duro=True)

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

        # Conjuntos (OR) derivados de reglas blandas — solo si no hay valor único explícito
        if getattr(filtros, "tipo_carroceria", None) is None:
            aplicar("tipo_carroceria", getattr(filtros, "tipo_carroceria_in", None), "isin")
        if getattr(filtros, "combustible", None) is None:
            aplicar("combustible",     getattr(filtros, "combustible_in",     None), "isin")

        # Numéricos
        aplicar("precio_eur",          getattr(filtros, "precio_min",   None), ">=")
        aplicar("precio_eur",          getattr(filtros, "precio_max",   None), "<=")
        aplicar("km",                  getattr(filtros, "km_max",       None), "<=")
        aplicar("anio_modelo",         getattr(filtros, "anio_min",     None), ">=")
        aplicar("anio_modelo",         getattr(filtros, "anio_max",     None), "<=")
        aplicar("potencia_cv",         getattr(filtros, "potencia_min", None), ">=")
        aplicar("potencia_cv",         getattr(filtros, "potencia_max", None), "<=")
        aplicar("cuota_mensual_eur",   getattr(filtros, "cuota_max",    None), "<=")
        # plazas_min se aplica arriba como filtro DURO (no se relaja).

        # Sin entrada inicial (entrada_inicial_eur == 0)
        if getattr(filtros, "sin_entrada", None) is True:
            aplicar("entrada_inicial_eur", 0, "==")

        total = len(df)

        # Ordenar por INTENCIÓN: si el usuario pidió potencia (p.ej. "deportivo" →
        # potencia_min), priorizar los más potentes para que el primer candidato sea
        # el más afín a lo pedido (no el más nuevo/barato). Por defecto: más recientes
        # y, a igualdad, más baratos.
        orden_cols = []
        orden_asc  = []
        pide_potencia = (getattr(filtros, "potencia_min", None) is not None
                         or getattr(filtros, "potencia_max", None) is not None)
        if pide_potencia and "potencia_cv" in df.columns:
            # Con techo ("menos potencia") seguimos mostrando el más potente DENTRO del
            # límite (p.ej. 333 antes que 265): es el más afín a lo pedido sin pasarse.
            orden_cols.append("potencia_cv"); orden_asc.append(False)
        orden_cols += ["anio_modelo", "precio_eur"]
        orden_asc  += [False, True]
        df = df.sort_values(orden_cols, ascending=orden_asc).head(max_resultados)

        return ResultadoBusqueda(
            vehiculos=df.reset_index(drop=True),
            total_matches=total,
            filtros_usados=usados,
            filtros_sin_match=sin_match,
            relajados=relajados,
            bloqueados=bloqueados,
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
