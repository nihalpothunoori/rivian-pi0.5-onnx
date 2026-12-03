#!/usr/bin/env bash
# Everything the build needs, on a Linux x86_64 machine that has only bash, curl and tar.
# reproduce.sh runs this for you. Safe to re-run: finished steps are skipped. Nothing is written outside this folder.
#
#   1. micromamba (sha256-checked)  -> .tools/micromamba       from github.com
#   2. Python 3.11 + the packages    -> .venv                   from conda-forge (exact builds: conda-linux-64.txt)
#   3. openpi model code             -> src/openpi/             from github.com (pinned commit)
#   4. pi0.5 checkpoint              -> weights/model.safetensors   14.5 GB from huggingface.co (public, sha256-checked)
#
# Options (environment variables):
#   PACKAGES=pypi                              build .venv from pypi.org with uv and requirements.txt instead
#   UV_DEFAULT_INDEX=https://<mirror>/simple   with PACKAGES=pypi: the package index to use
#   WEIGHTS_FILE=/path/to/model.safetensors    use a checkpoint you already have (copied, then checked)
#   WEIGHTS_SOURCE=openpi                      convert openpi's JAX checkpoint yourself (scripts/get_checkpoint.sh)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PACKAGES="${PACKAGES:-conda}"
MAMBA_VERSION=2.10.0-0
MAMBA_SHA256=701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd
UV_VERSION=0.12.18
UV_SHA256=89eadd7c76fc063887959510d5ba0ab1264dfd5f1143b925ddb73021a40acf16
PYTHON_VERSION="$(cat .python-version)"
OPENPI_COMMIT=215abfb217dbac7d5f1273282331b9b1866c0479
WEIGHTS_URL=https://huggingface.co/lerobot/pi05_libero_base/resolve/5fcf06fc42b6717e22ab885fd381a096574b12c7/model.safetensors
WEIGHTS_BYTES=14467165872

say() { printf '\n==== %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }
retry() {
    local n
    for n in 1 2 3; do
        "$@" && return 0
        [ "$n" = 3 ] || { echo "  failed; trying again in $((n * 10))s" >&2; sleep $((n * 10)); }
    done
    return 1
}
free_gb() { df -Pk "$1" | awk 'NR==2 {print int($4 / 1048576)}'; }

[ "$(uname -s) $(uname -m)" = "Linux x86_64" ] || die "this build needs Linux x86_64 (this machine is $(uname -s) $(uname -m))"
need_tools() {
    local tool missing=""
    for tool in "$@"; do command -v "$tool" >/dev/null || missing="$missing $tool"; done
    [ -z "$missing" ] || die "missing tools:$missing
  Ubuntu / Debian:  sudo apt-get update && sudo apt-get install -y ca-certificates$missing
  Fedora / RHEL:    sudo dnf install -y$missing"
}
need_tools curl tar gzip awk sha256sum

unset PYTHONPATH PYTHONHOME VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
case "$PACKAGES" in conda | pypi) ;; *) die "PACKAGES must be conda or pypi (got '$PACKAGES')" ;; esac

# 1-2. python + packages
install_uv() {
    export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.cache/uv}"
    export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$ROOT/.tools/python}"
    export UV_PYTHON_PREFERENCE=only-managed
    export PATH="$ROOT/.tools/uv:$PATH"
    case "$(.tools/uv/uv --version 2>/dev/null || true)" in "uv $UV_VERSION"*) return 0 ;; esac
    say "uv $UV_VERSION -> .tools/uv"
    mkdir -p .tools/uv
    retry curl -fsSL -o .tools/uv/uv.tar.gz \
        "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz" \
        || die "could not download uv from github.com (curl's error is above)"
    echo "$UV_SHA256  .tools/uv/uv.tar.gz" | sha256sum -c --quiet - || die "the uv download does not match its checksum"
    tar -xzf .tools/uv/uv.tar.gz -C .tools/uv --strip-components 1
    rm -f .tools/uv/uv.tar.gz
}
install_conda_env() {
    rm -rf .venv
    HOME="$MAMBA_ROOT_PREFIX/home" "$MAMBA" create -y -p "$ROOT/.venv" --file conda-linux-64.txt > .cache/conda-install.log 2>&1
}
if [ "$PACKAGES" = conda ]; then
    glibc="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')"
    [ -n "$glibc" ] && [ "$(printf '%s\n' 2.28 "$glibc" | sort -V | head -1)" = 2.28 ] \
        || die "the conda-forge packages need glibc 2.28 or newer (Ubuntu 20.04+, Debian 10+, RHEL 8+); this system has ${glibc:-none}"
    export MAMBA_ROOT_PREFIX="$ROOT/.tools/mamba"
    MAMBA="$ROOT/.tools/micromamba"
    mkdir -p "$MAMBA_ROOT_PREFIX/home" .cache
    if [ "$(sha256sum "$MAMBA" 2>/dev/null | cut -d' ' -f1)" != "$MAMBA_SHA256" ]; then
        say "micromamba $MAMBA_VERSION -> .tools/micromamba"
        retry curl -fsSL -o "$MAMBA" \
            "https://github.com/mamba-org/micromamba-releases/releases/download/$MAMBA_VERSION/micromamba-linux-64" \
            || die "could not download micromamba from github.com (curl's error is above)"
        echo "$MAMBA_SHA256  $MAMBA" | sha256sum -c --quiet - || die "the micromamba download does not match its checksum"
        chmod +x "$MAMBA"
    fi
    say "Python + $(grep -c '^https://' conda-linux-64.txt) conda-forge packages -> .venv (conda-linux-64.txt)"
    lock="$(sha256sum conda-linux-64.txt | cut -d' ' -f1)"
    if [ "$(cat .venv/.conda-lock 2>/dev/null)" = "$lock" ]; then
        echo "already installed"
    else
        retry install_conda_env || {
            tail -n 15 .cache/conda-install.log >&2
            die "could not install the packages from conda-forge (conda.anaconda.org); the end of the log is above.
  Full log: .cache/conda-install.log.  The PyPI route is the alternative:  PACKAGES=pypi ./reproduce.sh"
        }
        echo "$lock" > .venv/.conda-lock
        echo "installed"
    fi
else
    [ ! -d .venv/conda-meta ] || rm -rf .venv
    install_uv

    package_index() {
        local url="${UV_DEFAULT_INDEX:-${UV_INDEX_URL:-${PIP_INDEX_URL:-}}}" conf
        for conf in "${PIP_CONFIG_FILE:-}" "$HOME/.config/pip/pip.conf" "$HOME/.pip/pip.conf" /etc/pip.conf; do
            [ -z "$url" ] && [ -f "$conf" ] || continue
            url="$(sed -n 's/^[[:space:]]*index-url[[:space:]]*=[[:space:]]*//p' "$conf" | head -1)"
        done
        echo "${url:-https://pypi.org/simple}"
    }
    install_packages() { uv pip install --python .venv/bin/python -r requirements.txt "$@"; }
    explain_package_failure() {
        local host="${INDEX#*://}"
        host="${host%%/*}"
        printf '\nERROR: could not install the Python packages from %s\n' "$INDEX" >&2
        if curl -fsS -m 20 -o /dev/null "${INDEX%/}/safetensors/" 2>/dev/null; then
            echo "  The index answers from this machine, so the cause is in uv's message above." >&2
        else
            echo "  This machine cannot reach that index (host: $host)." >&2
            echo "  Some company networks block pypi.org and provide their own package mirror instead." >&2
            echo "  If that is the case here, pass the mirror and run again:" >&2
            echo "      PACKAGES=pypi UV_DEFAULT_INDEX=https://<your-mirror>/simple ./reproduce.sh" >&2
            echo "  (where pip works, 'pip config get global.index-url' prints the mirror)" >&2
        fi
        exit 1
    }

    say "CPython $PYTHON_VERSION + .venv"
    retry uv python install --no-bin "$PYTHON_VERSION" || die "could not download CPython $PYTHON_VERSION from github.com (uv's error is above)"
    uv venv --quiet --python "$PYTHON_VERSION" --allow-existing .venv

    say "$(grep -c '==' requirements.txt) pinned packages (requirements.txt)"
    INDEX="$(package_index)"
    [ "$INDEX" = "https://pypi.org/simple" ] || { export UV_DEFAULT_INDEX="$INDEX"; echo "package index: $INDEX"; }
    if install_packages --offline >/dev/null 2>&1; then
        echo "already installed"
    else
        retry install_packages || explain_package_failure
    fi
fi

# 3. openpi model code
if [ ! -f src/openpi/models_pytorch/pi0_pytorch.py ]; then
    say "openpi model code @ ${OPENPI_COMMIT:0:7} -> src/openpi/"
    tmp="$ROOT/.cache/openpi-code"
    fetch_openpi() {
        rm -rf "$tmp" && mkdir -p "$tmp"
        curl -fsSL -o "$tmp/openpi.tar.gz" "https://github.com/Physical-Intelligence/openpi/archive/$OPENPI_COMMIT.tar.gz" \
            && tar -xzf "$tmp/openpi.tar.gz" -C "$tmp" --strip-components=1 --wildcards '*/src/openpi/models_pytorch/*'
    }
    retry fetch_openpi || die "could not fetch openpi's code from github.com (the error is above)"
    mkdir -p src/openpi/models src/openpi/shared
    cp -r "$tmp/src/openpi/models_pytorch" src/openpi/
    cp openpi_excerpts/gemma.py src/openpi/models/gemma.py
    cp openpi_excerpts/image_tools.py src/openpi/shared/image_tools.py
    touch src/openpi/__init__.py src/openpi/models/__init__.py src/openpi/shared/__init__.py
    rm -rf "$tmp"
fi
say "openpi's patched Gemma / SigLIP / PaliGemma modules -> transformers"
SITE="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
cp -r src/openpi/models_pytorch/transformers_replace/* "$SITE/transformers/"
.venv/bin/python -c "from transformers.models.siglip import check; assert check.check_whether_transformers_replace_is_installed_correctly(); print('transformers patch OK')"

# 4. weights
weights_ok() {
    [ -f weights/model.safetensors ] || return 1
    grep -q "^$(sha256sum weights/model.safetensors | cut -d' ' -f1)  model.safetensors" weights/SHA256SUMS
}
download_weights() {
    local part=weights/model.safetensors.part bar=-sS n
    [ -t 2 ] && bar=--progress-bar
    for n in 1 2 3 4 5; do
        [ "$(stat -c %s "$part" 2>/dev/null || echo 0)" = "$WEIGHTS_BYTES" ] && break
        curl -fL "$bar" -C - -o "$part" "$WEIGHTS_URL" || { echo "  download interrupted; resuming in 10s" >&2; sleep 10; }
    done
    [ "$(stat -c %s "$part" 2>/dev/null || echo 0)" = "$WEIGHTS_BYTES" ] || return 1
    mv "$part" weights/model.safetensors
}

say "pi0.5 checkpoint (weights/model.safetensors)"
if weights_ok; then
    echo "already there, checksum OK"
else
    if [ -n "${WEIGHTS_FILE:-}" ]; then
        echo "copying $WEIGHTS_FILE"
        cp "$WEIGHTS_FILE" weights/model.safetensors
    elif [ "${WEIGHTS_SOURCE:-}" = "openpi" ]; then
        need_tools git
        install_uv
        scripts/get_checkpoint.sh
    else
        [ "$(free_gb weights)" -ge 15 ] || die "the checkpoint needs 15 GB of free disk; $(free_gb weights) GB available here"
        echo "downloading 14.5 GB from huggingface.co/lerobot/pi05_libero_base (public, no account)"
        download_weights || die "could not download the checkpoint from huggingface.co (curl's error is above).
  Run again to resume. If you already have the file:  WEIGHTS_FILE=/path/to/model.safetensors ./reproduce.sh"
    fi
    echo "checking sha256"
    weights_ok || die "weights/model.safetensors does not match weights/SHA256SUMS"
    echo "checksum OK"
fi
say "setup done"
