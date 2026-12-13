"""
rutas.py — rutas comunes de los notebooks del pipeline.

Cada notebook hace `import rutas` al principio. Este módulo:

  * añade la raíz del repositorio a sys.path, para importar el cliente de CIMA
    como `from cima import cima_api` sin depender del nombre de la carpeta;
  * lee el fichero .env de la raíz del repositorio (si existe), sin pisar las
    variables que ya estén definidas en el entorno;
  * define dónde se escriben y leen los ficheros intermedios.

Por defecto todo va a `salidas_pipeline/` en la raíz del repositorio (no se
versiona). Para usar otra carpeta, añade al .env:

    FARMATOX_OUTPUTS=/ruta/a/tu/carpeta

Los scripts de la ablación (ablacion_B1_B4/config.py) leen la misma variable,
así que notebooks y ablación comparten la carpeta de datos.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ENV_FILE = Path(os.getenv("FARMATOX_ENV", REPO / ".env"))

try:
    from dotenv import load_dotenv
    if ENV_FILE.exists():
        load_dotenv(ENV_FILE, override=False)
except ImportError:
    pass

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

OUTPUT_DIR = Path(os.getenv("FARMATOX_OUTPUTS", REPO / "salidas_pipeline")).expanduser()
LOG_DIR = Path(os.getenv("FARMATOX_LOGS", OUTPUT_DIR / "logs")).expanduser()
GROUND_TRUTH_XLSX = Path(
    os.getenv("GROUND_TRUTH_XLSX", REPO / "ground_truth_meddra_limpio.xlsx")
).expanduser()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
