#!/usr/bin/env bash
# Download the pi0.5 checkpoint straight from openpi and convert it to PyTorch -> weights/model.safetensors.
# No account or token: openpi's checkpoints are in a public Google Cloud bucket.
#
#   WEIGHTS_SOURCE=openpi ./setup.sh   (setup.sh downloads an already converted public copy by default)
#
#   1. openpi @ pinned commit -> .cache/openpi-src (full checkout: the converter needs openpi's JAX code)
#   2. openpi's own environment from its uv.lock -> .cache/openpi-src/.venv (JAX, flax, orbax, torch)
#   3. the JAX checkpoint gs://openpi-assets/checkpoints/pi05_libero -> .cache/openpi/  (~12 GB, anonymous)
#      ("pi05_libero" is only the checkpoint's name in openpi's bucket: pi0.5 fine-tuned by Physical Intelligence)
#   4. openpi's examples/convert_jax_model_to_pytorch.py --precision float32 -> weights/model.safetensors (~13 GB)
#
# Needs about 35 GB of free RAM for step 4 (the stock converter holds the JAX tree and the torch model at once)
# and about 40 GB of free disk. Runs on CPU.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OPENPI_REPO=https://github.com/Physical-Intelligence/openpi.git
OPENPI_COMMIT=215abfb217dbac7d5f1273282331b9b1866c0479
CHECKPOINT=gs://openpi-assets/checkpoints/pi05_libero
CONFIG_NAME=pi05_libero
SRC="$ROOT/.cache/openpi-src"
export PATH="$ROOT/.tools/uv:$PATH"
export OPENPI_DATA_HOME="$ROOT/.cache/openpi"
export UV_PROJECT_ENVIRONMENT="$SRC/.venv"
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
say() { printf '\n==== %s\n' "$*"; }

say "openpi @ ${OPENPI_COMMIT:0:7} -> .cache/openpi-src"
if [ ! -d "$SRC/.git" ]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone -q "$OPENPI_REPO" "$SRC"
fi
git -C "$SRC" checkout -q "$OPENPI_COMMIT"

say "openpi's environment (its own uv.lock)"
( cd "$SRC" && GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen )
cp -r "$SRC"/src/openpi/models_pytorch/transformers_replace/* "$SRC"/.venv/lib/python3.11/site-packages/transformers/
PY="$SRC/.venv/bin/python"

say "downloading $CHECKPOINT (public bucket, anonymous)"
CKPT_DIR="$("$PY" -c "from openpi.shared import download; print(download.maybe_download('$CHECKPOINT'))" | tail -1)"
echo "$CKPT_DIR"

say "converting to PyTorch (openpi examples/convert_jax_model_to_pytorch.py, float32)"
OUT="$ROOT/.cache/pi05_pytorch"
"$PY" "$SRC/examples/convert_jax_model_to_pytorch.py" \
    --checkpoint_dir "$CKPT_DIR" --config_name "$CONFIG_NAME" --output_path "$OUT" --precision float32
# The action expert's lm_head is not in the JAX checkpoint, so the converter leaves it randomly initialised.
# pi0.5 never calls it (and the ONNX build drops it), but its random values would make the file's hash differ
# on every run. Zero it so the file is deterministic and can be sha256-checked.
"$PY" - "$OUT/model.safetensors" weights/model.safetensors <<'PYEOF'
import sys, torch
from safetensors.torch import load_file, save_file
sd = load_file(sys.argv[1])
sd["paligemma_with_expert.gemma_expert.lm_head.weight"].zero_()
save_file(sd, sys.argv[2])
PYEOF
rm -rf "$OUT"
say "weights/model.safetensors written"
