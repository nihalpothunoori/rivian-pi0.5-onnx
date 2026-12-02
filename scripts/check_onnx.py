"""Run one random input through the ONNX graph twice, then through the 2-layer PyTorch model, and compare.

For each of the two graphs (SigLIP, Gemma + action expert):

  ONNX round 1     a randomly generated input goes through the graph in onnxruntime; input and output are printed
  ONNX round 2     the same input goes through the same graph again            -> SAME / DIFFERENT vs round 1
  PyTorch          the same input goes through the 2-layer PyTorch model once  -> SAME / DIFFERENT vs ONNX

    .venv/bin/python scripts/check_onnx.py
    .venv/bin/python scripts/check_onnx.py --seed 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_float_onnx as flt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ROUNDING = 1e-4   # ONNX and PyTorch add floats in a different order; outputs agree to about 6 digits


def random_input(model: onnx.ModelProto, seed: int, num_steps: int) -> dict:
    """Random values for every graph input: normal floats, random tokens and step, a prompt padded after a random length."""
    rng = np.random.default_rng(seed)
    weights = {t.name for t in model.graph.initializer}
    feeds = {}
    for i in model.graph.input:
        if i.name in weights:
            continue
        shape = [d.dim_value for d in i.type.tensor_type.shape.dim]
        kind = i.type.tensor_type.elem_type
        if kind == onnx.TensorProto.FLOAT:
            feeds[i.name] = rng.standard_normal(shape).astype(np.float32)
        elif i.name == "step_index":
            feeds[i.name] = rng.integers(0, num_steps, size=shape, dtype=np.int64)
        elif kind == onnx.TensorProto.INT64:
            feeds[i.name] = rng.integers(0, 1000, size=shape, dtype=np.int64)
        elif i.name == "lang_mask":
            feeds[i.name] = np.arange(shape[1])[None, :] < rng.integers(1, shape[1] + 1)
        else:
            feeds[i.name] = np.ones(shape, dtype=bool)
    return feeds


def show(tensors: dict) -> None:
    for name, x in tensors.items():
        head = np.array2string(x.reshape(-1)[:4], precision=4, separator=", ")
        print(f"    {name:34s} {x.dtype!s:8s} {str(list(x.shape)):18s} first values {head}")


def compare(a: dict, b: dict, exact: bool) -> bool:
    ok = True
    for name in a:
        x, y = a[name], b[name]
        diff = float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max())
        scale = float(np.abs(x).max()) or 1.0
        if x.tobytes() == y.tobytes():
            verdict = "SAME (bit-identical)"
        elif not exact and diff <= ROUNDING * scale:
            verdict = f"SAME to float rounding (largest difference {diff:.1e} on values up to {scale:.3g})"
        else:
            verdict, ok = f"DIFFERENT (largest difference {diff:.1e} on values up to {scale:.3g})", False
        print(f"    {name:34s} {verdict}")
    return ok


def check(path: Path, pytorch_model, seed: int, num_steps: int, threads: int) -> bool:
    graph = onnx.load(str(path), load_external_data=False)
    names = [o.name for o in graph.graph.output]
    feeds = random_input(graph, seed, num_steps)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    print(f"\n================ {path.name}")
    print(f"\n  Randomly generated input (seed {seed}):")
    show(feeds)

    round1 = dict(zip(names, session.run(None, feeds), strict=True))
    print("\n  ONNX round 1 output:")
    show(round1)

    round2 = dict(zip(names, session.run(None, feeds), strict=True))
    print("\n  ONNX round 2 output (same input again):")
    show(round2)
    print("\n  ONNX round 1 vs ONNX round 2:")
    ok = compare(round1, round2, exact=True)

    with torch.no_grad():
        out = pytorch_model(*[torch.from_numpy(x) for x in feeds.values()])
    out = out if isinstance(out, tuple) else (out,)
    reference = {name: t.numpy() for name, t in zip(names, out, strict=True)}
    print("\n  PyTorch 2-layer model output (same input):")
    show(reference)
    print("\n  ONNX vs PyTorch:")
    return compare(round1, reference, exact=False) and ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=REPO / "outputs/onnx_float", help="folder holding traced/ and collapsed/")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random input")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    num_steps = json.loads((a.dir / "traced/export_summary.json").read_text())["num_steps"]
    model = flt.build_float_model("float32")
    siglip = flt.SiglipFloatTwoLayer(model.paligemma_with_expert)
    gemma = flt.Pi05FloatTwoLayerStep(model, num_steps, len(flt.IMAGE_KEYS))

    ok = check(a.dir / "collapsed/pi05_float_siglip_2layer.onnx", siglip, a.seed, num_steps, a.threads)
    ok = check(a.dir / "collapsed/pi05_float_gemma_expert_2layer.onnx", gemma, a.seed, num_steps, a.threads) and ok
    print(f"\n{'PASS' if ok else 'FAIL'}: ONNX twice gives the same output, and it "
          f"{'matches' if ok else 'does not match'} the 2-layer PyTorch model")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
