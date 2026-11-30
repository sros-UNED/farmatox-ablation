#!/usr/bin/env bash
# Crea el entorno de la ablación sin tocar el entorno 'farmatox'.
#
#   bash crear_entorno.sh                # local, SIN torch  (recomendado)
#   bash crear_entorno.sh local-torch    # local + matcher SapBERT (pins rígidos)
#   bash crear_entorno.sh gpu            # servidor con GPU
#
# Si el entorno ya existe el script se detiene: bórralo tú con
#   conda env remove -n <nombre>
# y vuelve a lanzarlo. No se borra nada automáticamente.
set -euo pipefail

MODO="${1:-local}"
case "$MODO" in
  local|local-torch) NOMBRE="farmatox-abl" ;;
  gpu)               NOMBRE="farmatox-abl-gpu" ;;
  *) echo "Modo desconocido: $MODO (usa local | local-torch | gpu)"; exit 1 ;;
esac

# shellcheck disable=SC1091
eval "$(conda shell.bash hook)"

if conda env list | awk '{print $1}' | grep -qx "$NOMBRE"; then
    echo "El entorno '$NOMBRE' ya existe."
    echo "Si viene de un intento fallido, bórralo y repite:"
    echo "    conda env remove -n $NOMBRE"
    echo "    bash crear_entorno.sh $MODO"
    exit 1
fi

echo "Creando el entorno conda '$NOMBRE' con Python 3.11 ..."
conda create -y -n "$NOMBRE" python=3.11
conda activate "$NOMBRE"

case "$MODO" in
  gpu)
    echo "AVISO: si la rueda genérica de torch no sirve para la CUDA del"
    echo "       servidor, instálala antes a mano (ver pytorch.org)."
    pip install -r requirements-gpu.txt
    ;;
  local)
    pip install -r requirements-local.txt
    echo
    echo "Entorno local SIN torch. El matcher SapBERT no corre aquí:"
    echo "  · evalúa en emet y trae los JSON de métricas, o"
    echo "  · añade el stack fijado con 'bash crear_entorno.sh local-torch'."
    ;;
  local-torch)
    pip install -r requirements-local.txt
    ARCH="$(uname -m)"
    echo "Arquitectura detectada: $ARCH"
    if [ "$ARCH" = "arm64" ]; then
        echo "Apple Silicon: no hacen falta los pines de x86_64."
        pip install "torch" "transformers>=4.46" "sentence-transformers>=3.0"
    else
        echo "x86_64: se instalan las versiones fijadas de requirements-local-torch.txt."
        pip install -r requirements-local-torch.txt
    fi
    ;;
esac

echo
echo "Comprobación:"
python - <<'PY'
import importlib
for m in ("numpy","pandas","openpyxl","matplotlib","openai",
          "torch","transformers","sentence_transformers"):
    try:
        mod = importlib.import_module(m)
        print(f"  {m:24s} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"  {m:24s} no disponible ({type(e).__name__})")
PY
echo
echo "Uso:  conda activate $NOMBRE  &&  cd $(pwd)  &&  python config.py"
