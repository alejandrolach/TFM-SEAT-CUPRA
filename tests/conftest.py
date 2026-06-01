"""Configuración de pytest: añade la raíz del proyecto al path para poder
importar agents/, processing/ y scripts/ desde los tests."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
