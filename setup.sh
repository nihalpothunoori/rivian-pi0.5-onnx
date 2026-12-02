#!/usr/bin/env bash
# Everything the build needs, on a fresh Linux x86_64 machine. Safe to re-run; finished steps are skipped.
#
#   ./setup.sh
#
#   1. uv (pinned)             -> .tools/uv            (skipped if `uv` is already on PATH)
#   2. CPython 3.11.16 + .venv  with the exact packages in requirements.txt
#   3. openpi model code        -> src/openpi/          (git, pinned commit; not stored in this repo)
#   4. pi0.5 checkpoint         -> weights/model.safetensors (scripts/get_checkpoint.sh: openpi's public
#                                  checkpoint, converted to PyTorch with openpi's own script; sha256-checked)
#
# Already have the converted file?  WEIGHTS_FILE=/path/to/model.safetensors ./setup.sh   (copied, then checked)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
UV_VERSION=0.12.18
OPENPI_REPO=https://github.com/Physical-Intelligence/openpi.git
OPENPI_COMMIT=215abfb217dbac7d5f1273282331b9b1866c0479
say() { printf '\n==== %s\n' "$*"; }

# ------------------------------------------------------------------ 1. uv
if ! command -v uv >/dev/null; then
    if [ ! -x .tools/uv/uv ]; then
        say "installing uv $UV_VERSION into .tools/uv"
        mkdir -p .tools/uv
        curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$ROOT/.tools/uv" UV_NO_MODIFY_PATH=1 sh
    fi
    export PATH="$ROOT/.tools/uv:$PATH"
fi
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$ROOT/.tools/python}"

# ------------------------------------------------------------------ 2. python env
say "python 3.11.16 venv + pinned packages (requirements.txt)"
uv venv --python 3.11.16 --python-preference only-managed --allow-existing .venv
VIRTUAL_ENV="$ROOT/.venv" uv pip install -r requirements.txt

# ------------------------------------------------------------------ 3. openpi model code
if [ ! -f src/openpi/models_pytorch/pi0_pytorch.py ]; then
    say "openpi model code @ ${OPENPI_COMMIT:0:7} -> src/openpi/"
    tmp="$(mktemp -d)"
    git -C "$tmp" init -q
    git -C "$tmp" remote add origin "$OPENPI_REPO"
    git -C "$tmp" fetch -q --depth 1 --filter=blob:none origin "$OPENPI_COMMIT"
    git -C "$tmp" sparse-checkout set --no-cone /src/openpi/models_pytorch/
    git -C "$tmp" checkout -q FETCH_HEAD
    mkdir -p src/openpi/models src/openpi/shared
    cp -r "$tmp/src/openpi/models_pytorch" src/openpi/
    # Two jax-free excerpts (see openpi_excerpts/README.md): the PyTorch model imports only these pieces of
    # openpi's JAX-side modules, and the full files would pull in jax/flax.
    cp openpi_excerpts/gemma.py src/openpi/models/gemma.py
    cp openpi_excerpts/image_tools.py src/openpi/shared/image_tools.py
    touch src/openpi/__init__.py src/openpi/models/__init__.py src/openpi/shared/__init__.py
    rm -rf "$tmp"
fi
say "openpi's patched Gemma / SigLIP / PaliGemma modules -> transformers"
cp -r src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
.venv/bin/python -c "from transformers.models.siglip import check; assert check.check_whether_transformers_replace_is_installed_correctly(); print('transformers patch OK')"

# ------------------------------------------------------------------ 4. weights
if ! ( cd weights && sha256sum --quiet -c SHA256SUMS >/dev/null 2>&1 ); then
    if [ -n "${WEIGHTS_FILE:-}" ]; then
        say "copying $WEIGHTS_FILE -> weights/model.safetensors"
        cp "$WEIGHTS_FILE" weights/model.safetensors
    else
        scripts/get_checkpoint.sh      # download from openpi's public bucket + convert to PyTorch
    fi
fi
say "checking weights"
( cd weights && sha256sum -c SHA256SUMS )
say "setup done. Next: ./reproduce.sh"
