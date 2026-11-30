#!/usr/bin/env bash
# Cata de vocabulario: ¿basta con dar la lista de clases, sin dar el árbol?
#
#   bash emet/cata_vocabulario.sh
#
# NO necesita servidor vLLM. Y no es una elección de comodidad: el 8B de la
# matriz corrió en proceso con transformers, secuencialmente (su telemetría no
# tiene campo `paralelo`, la del 70B sí). Si la cata se ejecutara servida,
# estaría cambiando dos cosas a la vez —el prompt y la ruta de inferencia— y
# dejaría de ser comparable con la celda base. Por eso aquí no se toca nada más
# que la variable VOCABULARIO_SOC.
#
# Qué mide
# --------
# El análisis de errores dice que, leyendo HTML crudo, el 89,9 % de los fallos
# de atribución del 8B no son clases de MedDRA sino una taxonomía inventada.
# Si eso es un problema de vocabulario y no de estructura, enumerar las 27
# clases en el prompt debería recuperar buena parte de esos fallos, y entonces
# el árbol no sería necesario para la atribución. Es la objeción obvia a
# nuestro resultado y conviene responderla nosotros.
#
# Se ejecutan DOS celdas, no una:
#   A con vocabulario  → ¿sustituye la lista al árbol?
#   C con vocabulario  → ¿añade algo la lista cuando ya hay árbol?
# Sin la segunda no se puede distinguir «la lista arregla A» de «la lista
# mejora todo», que son conclusiones distintas.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

export VOCABULARIO_SOC=1
EXTRACTOR="${EXTRACTOR:-llama-3.1-8b}"

echo "Cata de vocabulario | extractor: $EXTRACTOR"
echo "Las celdas salen con sufijo __voc, así que NO pisan las base."
echo

for COND in A C; do
  LOG="logs/${EXTRACTOR}__${COND}__voc.log"
  echo "=== $EXTRACTOR / $COND / vocabulario -> $LOG ==="
  python ejecutar_celda.py --extractor "$EXTRACTOR" --condicion "$COND" \
         --reanudar 2>&1 | tee -a "$LOG"
done

echo
echo "Listo. Para traerlo al portátil:"
echo "  tar czf ~/cata_voc.tar.gz predicciones/${EXTRACTOR}__*voc*.json logs/*voc*.log"
