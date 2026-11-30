#!/usr/bin/env bash
# Levanta el servidor vLLM para Mistral Nemo 12B.
#
#   bash emet/servir_nemo.sh
#
# Déjalo corriendo en su propio panel de tmux. Para liberar la GPU, Ctrl-C.
#
# ── Por qué es más simple que el del 70B
#
# Nemo son 12.000 millones de parámetros en bf16: unos 24 GiB de pesos frente a
# los 67,7 del 70B en FP8. Con 96 GiB de tarjeta sobra memoria, así que NO hace
# falta ni cuantizar la caché de atención ni, por tanto, FlashInfer. Eso elimina
# de un golpe el lío de versiones que dio el 70B.
#
# El contexto se fija en 65.536 y no en los 128.000 nominales por la misma razón
# que allí: el documento mayor de la ablación es la ficha más grande en HTML
# crudo, unos 43.000 tokens de entrada más 16.000 de salida. 65.536 lo cubre con
# holgura y deja la memoria para atender varias peticiones a la vez, que es de
# donde sale el rendimiento.
set -euo pipefail

MODELO="${MODELO:-mistralai/Mistral-Nemo-Instruct-2407}"
ENTORNO="${ENTORNO:-$HOME/vllm-env}"
MAX_LEN="${MAX_LEN:-65536}"
UTIL="${UTIL:-0.90}"

source "$ENTORNO/bin/activate"

echo "Modelo:   $MODELO"
echo "Contexto: $MAX_LEN tokens | utilización $UTIL | caché en 16 bits"
echo "Cuando diga 'Uvicorn running', compruébalo desde el otro panel con:"
echo "    curl -s http://localhost:8000/v1/models"
echo

exec vllm serve "$MODELO" \
     --max-model-len "$MAX_LEN" \
     --gpu-memory-utilization "$UTIL" \
     --attention-backend FLASH_ATTN
