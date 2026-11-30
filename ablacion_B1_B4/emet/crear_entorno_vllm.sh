#!/usr/bin/env bash
# Crea desde cero el entorno de vLLM en emet, aislado del conda de la máquina.
#
#   bash emet/crear_entorno_vllm.sh
#
# Usa Python 3.12 a propósito, no el 3.13 de la máquina: es la versión con la
# que vLLM documenta la instalación y para la que todas las dependencias de
# FlashInfer tienen rueda precompilada. El torch del entorno lo trae vLLM y no
# tiene nada que ver con el de la máquina, que no se toca.
set -euo pipefail
ENTORNO="${ENTORNO:-$HOME/vllm-env}"
CUDA="${CUDA:-cu130}"          # la de tu torch: 2.13.0+cu130

# `pip install --user` deja el ejecutable en ~/.local/bin, que no suele estar
# en el PATH, así que lo añadimos antes de buscarlo y después de instalarlo.
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || pip install --user --upgrade uv
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  echo "uv sigue sin encontrarse. Prueba con el módulo de Python:"
  echo "    python -m uv venv $ENTORNO --python 3.12 --seed"
  echo "o localízalo con:  find \$HOME -name uv -type f 2>/dev/null | head"
  exit 1
fi
echo "uv: $(command -v uv) ($(uv --version))"

echo "== Entorno nuevo en $ENTORNO con Python 3.12 =="
uv venv "$ENTORNO" --python 3.12 --seed
source "$ENTORNO/bin/activate"

echo "== vLLM, con el torch que le corresponda =="
uv pip install vllm --torch-backend=auto

echo "== FlashInfer con núcleos ya compilados (nada que construir aquí) =="
# Las TRES piezas tienen que ser de la misma versión o el motor aborta con
#   RuntimeError: flashinfer-cubin version (X) does not match flashinfer
#   version (Y). Please install the same version of both packages.
# Así que manda el índice de los núcleos y las otras dos se pegan a su versión.
uv pip install flashinfer-cubin --index-url https://flashinfer.ai/whl
FI_VER="$(python -c 'import importlib.metadata as m; print(m.version("flashinfer-cubin"))')"
echo "   versión de FlashInfer: $FI_VER"
uv pip install "flashinfer-python==$FI_VER"
uv pip install "flashinfer-jit-cache==$FI_VER" --index-url "https://flashinfer.ai/whl/$CUDA"

echo
echo "== Comprobación =="
python - <<'PY'
import torch, vllm
print("vllm           ", vllm.__version__)
print("torch          ", torch.__version__, "| cuda", torch.version.cuda)
print("arquitecturas  ", torch.cuda.get_arch_list())
try:
    import importlib.metadata as md
    import flashinfer
    vers = {n: md.version(n) for n in
            ("flashinfer-python", "flashinfer-cubin", "flashinfer-jit-cache")}
    print("flashinfer     ", flashinfer.__version__, "|", vers)
    if len(set(vers.values())) > 1:
        print("  !! las versiones NO coinciden; el motor abortará.")
        print("  -> uv pip install 'flashinfer-python==%s'" % vers["flashinfer-cubin"])
except Exception as e:
    print("flashinfer      NO disponible:", type(e).__name__, e)
    print("  -> usa:  SIN_FLASHINFER=1 bash emet/servir_vllm.sh")
PY
echo
echo "Si sm_120 aparece en la lista de arquitecturas, ya puedes servir:"
echo "    bash emet/servir_vllm.sh"
