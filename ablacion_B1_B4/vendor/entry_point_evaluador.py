# ============================================================
# ENTRY POINT
# ============================================================

#if __name__ == "__main__":
import argparse

parser = argparse.ArgumentParser(
    description="Evaluador de rendimiento del extractor farmatox",
    formatter_class=argparse.RawTextHelpFormatter,
)
parser.add_argument("excel",  default="/Users/salvador/GitHub/farmatox/ground_truth_meddra_limpio.xlsx", help="Excel con ground truth")
parser.add_argument("json_pred", default="/Users/salvador/farmatox_outputs/datos correctos/reacciones_extraidas_EVALUACION.json" ,help="JSON de predicciones (farmatox_extractor)")
parser.add_argument("--json-out", default="farmatox_evaluacion.json",
                    help="Ruta JSON de salida  (default: farmatox_metrica_evaluacion.json)")
parser.add_argument("--xlsx-out", default="farmatox_metrica_evaluacion.xlsx",
                    help="Ruta Excel de salida (default: farmatox_metrica_evaluacion.xlsx)")
parser.add_argument("--umbral", type=float, default=SIM_THRESHOLD,
                    help=f"Umbral similitud coseno (default: {SIM_THRESHOLD})")
parser.add_argument(
    "--backend", default=EMBEDDING_BACKEND,
    choices=["openai", "local"],
    help=(
        "Backend de embeddings:\n"
        "  openai → API OpenAI, requiere OPENAI_API_KEY\n"
        "  local  → sentence-transformers en GPU local (gratis)\n"
        f"(default: {EMBEDDING_BACKEND})"
    ),
)
parser.add_argument(
    "--local-model", default=LOCAL_EMBEDDING_MODEL,
    help=(
        "Modelo sentence-transformers a usar con --backend local.\n"
        "Ver lista completa en el docstring del módulo.\n"
        f"(default: {LOCAL_EMBEDDING_MODEL})"
    ),
)


"""
SIM_THRESHOLD = args.umbral 
args = parser.parse_args(args=[])
evaluar(
    args.excel, args.json_pred,
    args.json_out, args.xlsx_out,
    backend="local",
    local_model=args.local_model,
)
"""

# 1. Defines tus rutas
#ruta_excel = "/home/sros/farmatox/ground_truth_1.xlsx"
#ruta_json = "/home/sros/farmatox/reacciones_extraidas_EVALUACION.json"
ruta_excel = "/workspace/ground_truth_meddra_limpio.xlsx"
ruta_json = "/workspace/reacciones_extraidas_EVALUACION.json"
# 2. Llamas a la función directamente (¡mucho más limpio!)
evaluar(
    ruta_excel, 
    ruta_json,
    "farmatox_metrica_evaluacion.json", 
    "farmatox_metrica_evaluacion.xlsx",
    backend="local",
    local_model=LOCAL_EMBEDDING_MODEL
)