#!/usr/bin/env bash
# Levanta el servidor vLLM para la celda del modelo abierto grande.
#
#   bash emet/servir_vllm.sh                 # con FlashInfer (recomendado)
#   SIN_FLASHINFER=1 bash emet/servir_vllm.sh
#
# Déjalo corriendo en su propia terminal (o dentro de tmux) y lanza la
# extracción desde otra. Para liberar la GPU al acabar, Ctrl-C aquí.
set -euo pipefail

MODELO="${MODELO:-RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic}"
ENTORNO="${ENTORNO:-$HOME/vllm-env}"
UTIL="${UTIL:-0.93}"

# ── Por qué el contexto no es el nominal del modelo
#
# Llama 3.3 declara 131.072 tokens, pero pedirlos exige 40 GiB de caché de
# atención y, tras los pesos (67,72 GiB en FP8), solo quedan ~15,8 libres: el
# motor se niega a arrancar. Y no hacen falta. El documento mayor de la
# ablación es la ficha más grande en HTML crudo (condición A): ~43.000 tokens
# de entrada más 16.000 de salida, unos 59.000. Con árbol, menos de 28.000.
#
# ── Por qué la caché en FP8 y qué pasa si no se puede
#
# En FP8 cada token de caché ocupa 0,156 MiB en lugar de 0,3125, así que
# 81.920 tokens caben en 12,5 GiB. PERO --kv-cache-dtype fp8 exige el motor de
# atención de FlashInfer: con el de reserva (FLASH_ATTN) la combinación casca.
# Por eso las dos opciones van juntas y no se pueden mezclar a mano.
if [[ "${SIN_FLASHINFER:-0}" == "1" ]]; then
  # Caché en 16 bits: el doble de memoria por token, así que cabe menos
  # contexto. 65.536 cubre el peor caso (59.000) y exige subir la utilización.
  MAX_LEN="${MAX_LEN:-65536}"
  UTIL="${UTIL_SIN_FI:-0.96}"
  EXTRA=(--attention-backend FLASH_ATTN)
  echo "Modo sin FlashInfer: caché KV en 16 bits, contexto $MAX_LEN."
  echo "Si se queja de memoria, sube UTIL_SIN_FI a 0.97 o baja MAX_LEN a 57344."
else
  MAX_LEN="${MAX_LEN:-81920}"
  EXTRA=(--kv-cache-dtype fp8)
fi

source "$ENTORNO/bin/activate"

echo "Modelo:   $MODELO"
echo "Contexto: $MAX_LEN tokens | utilización $UTIL | ${EXTRA[*]}"
echo "Cuando diga 'Uvicorn running', compruébalo en otra terminal con:"
echo "    curl -s http://localhost:8000/v1/models"
echo

exec vllm serve "$MODELO" \
     --max-model-len "$MAX_LEN" \
     --gpu-memory-utilization "$UTIL" \
     "${EXTRA[@]}"
