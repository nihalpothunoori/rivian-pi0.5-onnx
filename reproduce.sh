#!/usr/bin/env bash
# From a fresh clone to checked graphs, in one command:
#
#   ./reproduce.sh
#
# It sets up everything it needs inside this folder (setup.sh), rebuilds the ONNX graphs of the float pi0.5 model
# from the PyTorch weights, checks that they give the same output twice and match the PyTorch model, and compares
# every file with the reference checksums. Exit code 0 means every step passed. Safe to re-run.
#
# Options (environment variables):
#   THREADS=16     torch / onnxruntime CPU threads (default: the core count, at most 16)
#   plus the setup.sh options: PACKAGES, WEIGHTS_FILE, WEIGHTS_SOURCE
#
# Needs: Linux x86_64 (glibc 2.28+) with bash, curl and tar; network on the first run (github.com, conda-forge,
# huggingface.co); 26 GB of free disk; 24 GB of free RAM. No GPU, account or token.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
unset PYTHONPATH PYTHONHOME
CORES="$(nproc)"
THREADS="${THREADS:-$(( CORES < 16 ? CORES : 16 ))}"
export CUDA_VISIBLE_DEVICES=""
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export ATEN_CPU_CAPABILITY=avx2
export XDG_CACHE_HOME="$ROOT/.cache"
PY="$ROOT/.venv/bin/python"
OUT=outputs/onnx_float
STEP="starting"

say() { STEP="$*"; printf '\n==== %s  (%s)\n' "$*" "$(date +%H:%M:%S)"; }
trap 'code=$?; [ "$code" = 0 ] || printf "\nFAILED during: %s  (exit code %s)\n" "$STEP" "$code" >&2' EXIT

need=8
[ -d .venv ] || need=$((need + 3))
[ -f weights/model.safetensors ] || need=$((need + 15))
free="$(df -Pk . | awk 'NR==2 {print int($4 / 1048576)}')"
if [ "$free" -lt "$need" ]; then
    echo "ERROR: this run needs about $need GB of free disk in $ROOT; $free GB is available" >&2
    exit 1
fi
ram="$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)"
[ "$ram" -ge 24 ] || echo "WARNING: $ram GB of RAM is free; the build peaks at about 22 GB and may be killed"
grep -qw avx2 /proc/cpuinfo || echo "NOTE: this CPU has no AVX2; the numeric checks still apply, but the checksum compare may differ"

say "setup"
bash "$ROOT/setup.sh"
"$PY" - <<'PYEOF'
import importlib.metadata as md
print({d: md.version(d) for d in ("torch", "transformers", "onnx", "onnxruntime", "protobuf", "numpy", "safetensors")})
PYEOF

rm -rf "$OUT"
mkdir -p "$OUT/collapsed" "$OUT/logs"
say "1/3 trace the PyTorch model (torch.onnx.export) and check the trace against PyTorch"
"$PY" scripts/export_float_onnx.py --threads "$THREADS" 2>&1 | tee "$OUT/logs/1_export.log" | grep -E "INFO|ERROR|Traceback|Error"
say "2/3 collapse the trace into module boxes and check it against the trace"
for g in siglip gemma_expert; do
    "$PY" scripts/collapse_traced_onnx.py "$OUT/traced/pi05_float_${g}_2layer.onnx" "$OUT/collapsed/pi05_float_${g}_2layer.onnx" \
        --strip-weights --verify 2>&1 | tee -a "$OUT/logs/2_collapse.log" | grep -E "INFO|ERROR|Traceback|Error"
done
say "3/3 one random input: ONNX twice, then the 2-layer PyTorch model"
"$PY" scripts/check_onnx.py --threads "$THREADS" 2>&1 | tee "$OUT/logs/3_check_onnx.log" | grep -v WARNING

say "checksums"
( cd "$OUT" && LC_ALL=C sha256sum ./collapsed/*.onnx ./collapsed/*.onnx.data ./traced/*.onnx ./traced/*.onnx.data | LC_ALL=C sort -k2 ) > "$OUT/SHA256SUMS"
if ( cd "$OUT" && sha256sum --quiet -c "$ROOT/expected/SHA256SUMS" ); then
    echo "all $(wc -l < expected/SHA256SUMS) files byte-identical to the reference"
else
    echo "MISMATCH against expected/SHA256SUMS in the files listed above (the numeric checks passed; see 'Known traps' in README.md)"
    exit 1
fi
printf '\nPASS: graphs are in %s/collapsed, logs in %s/logs\n' "$OUT" "$OUT"
