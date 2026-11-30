#!/usr/bin/env bash
# Corrida completa de un extractor abierto sobre las cuatro condiciones.
#
#   bash emet/ejecutar_todo.sh llama-3.1-8b
#
# Cada condición deja su celda en predicciones/ y su registro en logs/. Es
# reanudable: si se corta, se vuelve a lanzar lo mismo y sigue donde iba.
set -euo pipefail
EXTRACTOR="${1:-llama-3.1-8b}"
cd "$(dirname "$0")/.."
mkdir -p logs

for COND in C Cp B A; do
  LOG="logs/${EXTRACTOR}__${COND}.log"
  echo "=== $EXTRACTOR / $COND -> $LOG ==="
  python ejecutar_celda.py --extractor "$EXTRACTOR" --condicion "$COND" \
         --reanudar 2>&1 | tee -a "$LOG"
done

echo
echo "Listo. Empaqueta los resultados para traerlos al portátil:"
echo "  tar czf ~/resultados_${EXTRACTOR}.tar.gz predicciones/${EXTRACTOR}__*.json logs/"
