# ============================================================
# ENTRY POINT
# ============================================================

#if __name__ == "__main__":

# ============================================================
# ENTRY POINT
# ============================================================


"""import argparse

parser = argparse.ArgumentParser(
    description="Extractor de reacciones adversas para Neo4j (farmatox)"
)
parser.add_argument("entrada",  help="JSON de entrada con fichas técnicas")
parser.add_argument("salida",   help="JSON de salida con reacciones extraídas")
parser.add_argument(
    "--proveedor",
    default=PROVEEDOR_ACTIVO,
    choices=["anthropic", "openai", "gemini", "llama_local"],
    help="Proveedor LLM a usar",
)
parser.add_argument(
    "--exportar-neo4j",
    metavar="DIRECTORIO",
    help="Si se especifica, exporta CSVs para neo4j-admin import en este directorio",
)
args = parser.parse_args(args=[])

procesar_fichas_tecnicas(args.entrada, args.salida, args.proveedor)

if args.exportar_neo4j:
    exportar_csvs_neo4j(args.salida, args.exportar_neo4j)


"""

import argparse
import os
from pathlib import Path

# Rutas por defecto relativas a la raíz del repositorio
# (vendor/ → ablacion_B1_B4/ → raíz). La carpeta de salidas del pipeline
# se cambia con la variable de entorno FARMATOX_OUTPUTS.
_RAIZ_REPO = Path(__file__).resolve().parents[2]
_SALIDAS = Path(os.getenv("FARMATOX_OUTPUTS", _RAIZ_REPO / "salidas_pipeline")).expanduser()

parser = argparse.ArgumentParser(
    description="FarmaTox — Extracción de reacciones adversas para Neo4j"
)
parser.add_argument(
    "--entrada",
    default=str(_SALIDAS / "secciones_con_consenso_OK.json"),
    help="Ruta al JSON de entrada (secciones_con_consenso_OK.json)",
)
parser.add_argument(
    "--salida",
    default=str(_SALIDAS / "reacciones_extraidas_EVALUACION.json"),
    help="Ruta al JSON de salida",
)
parser.add_argument(
    "--proveedor",
    choices=["openai", "gemini", "llama_local"],
    default=PROVEEDOR_ACTIVO,
    help="Proveedor LLM a usar",
)
parser.add_argument(
    "--exportar-neo4j",
    metavar="DIRECTORIO",
    default=None,
    help=(
        "Si se indica, lee el JSON de salida ya generado y exporta "
        "los CSVs para Neo4j en el directorio indicado"
    ),
)
parser.add_argument(
    "--eval-excel", default=str(_RAIZ_REPO / "ground_truth_meddra_limpio.xlsx"),
    help="Excel de evaluación: si se indica, solo se procesan esos medicamentos."
)

args = parser.parse_args(args=[])
#args = parser.parse_args()

if args.exportar_neo4j:
    exportar_csvs_neo4j(args.salida, args.exportar_neo4j)
else:
    procesar_fichas_tecnicas(args.entrada, args.salida, args.proveedor, args.eval_excel)