#!/usr/bin/env bash
# Rebuild the ONNX graphs of the vanilla float pi0.5 model from the PyTorch weights, check that they give
# the same output twice and match the PyTorch model, and compare every file with the reference checksums.
#
#   ./reproduce.sh
#
# Knobs (environment variables):
#   THREADS=16     torch / onnxruntime CPU threads
#   SKIP_SETUP=1   do not run ./setup.sh first (environment, openpi code and weights already in place)
#
# Needs: Linux x86_64, network for the first run (about 4 GB of wheels + the 7.5 GB checkpoint),
# 20 GB of free RAM and 7 GB of free disk for the outputs. No GPU is used.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
THREADS="${THREADS:-16}"
export CUDA_VISIBLE_DEVICES=""          # everything runs on CPU in fp32
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
PY="$ROOT/.venv/bin/python"
OUT=outputs/onnx_float

say() { printf '\n==== %s  (%s)\n' "$*" "$(date +%H:%M:%S)"; }

# ---------------------------------------------------------------- 1-2. environment, openpi code, weights
if [ "${SKIP_SETUP:-0}" != "1" ]; then
    ./setup.sh
fi
"$PY" - <<'PYEOF'
import importlib.metadata as md
from transformers.models.siglip import check
assert check.check_whether_transformers_replace_is_installed_correctly(), "patched transformers modules not installed"
print({d: md.version(d) for d in ("torch", "transformers", "onnx", "onnxruntime", "protobuf", "numpy", "safetensors")})
PYEOF

say "checking weights"
( cd weights && sha256sum -c SHA256SUMS )

# ---------------------------------------------------------------- 3. build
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

# ---------------------------------------------------------------- 4. checksums
say "checksums"
( cd "$OUT" && find . -type f \( -name '*.onnx' -o -name '*.onnx.data' \) -print0 | sort -z | xargs -0 sha256sum ) > "$OUT/SHA256SUMS"
if [ ! -f expected/SHA256SUMS ]; then
    echo "no expected/SHA256SUMS to compare against; wrote $OUT/SHA256SUMS"
elif diff expected/SHA256SUMS "$OUT/SHA256SUMS" >/dev/null; then
    echo "all $(wc -l < expected/SHA256SUMS) files byte-identical to the reference"
else
    echo "MISMATCH against expected/SHA256SUMS:"
    diff expected/SHA256SUMS "$OUT/SHA256SUMS" || true
    exit 1
fi
