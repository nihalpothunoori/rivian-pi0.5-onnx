# pi0.5 float ONNX graphs

Builds ONNX graphs of the unmodified PyTorch pi0.5 LIBERO model (SigLIP vision tower, Gemma VLM, action
expert; the first two layers of each stack). It then checks the graphs against PyTorch, and checks that the same
input gives the same output twice. Everything runs on CPU in fp32.

```bash
git clone git@github.com:nihalpothunoori/rivian-pi0.5-onnx.git
cd rivian-pi0.5-onnx
export HF_TOKEN=hf_...        # read access to the weights repo (see "Weights"); or `huggingface-cli login`
./reproduce.sh                # setup + build + checks + checksum compare; exit code 0 = everything passed
```

The first run takes about 15 minutes: 4 GB of wheels, the 7.5 GB checkpoint, then about 3 minutes of build on a
48-core machine. Re-runs skip the finished setup steps. `SKIP_SETUP=1 ./reproduce.sh` skips setup entirely.

## What you need

| | |
|---|---|
| OS | Linux x86_64. No GPU is used. |
| RAM / disk | 20 GB free RAM, about 25 GB free disk (checkpoint 7.5 GB, venv 5.3 GB, outputs 6.3 GB, caches) |
| network | github.com (uv, openpi code), pypi.org (wheels), huggingface.co (weights) |
| tools | `git`, `curl`, `sha256sum`. `uv` is installed into `.tools/` if it is not on PATH. |

## Weights

The pi0.5 LIBERO checkpoint in PyTorch format, **`weights/model.safetensors`** (7.5 GB, not in git).

* **Where it comes from:** `setup.sh` downloads `teacher_pytorch/model.safetensors` from the private Hugging Face
  model repo **[nihalpothunoori/rivian-pi05-quant](https://huggingface.co/nihalpothunoori/rivian-pi05-quant)**. That needs an
  `HF_TOKEN` with read access, or a saved `huggingface-cli login`.
* **Already have it?** Run `WEIGHTS_FILE=/path/to/model.safetensors ./setup.sh`. The file is copied in.
* **Original source:** Physical Intelligence's `pi05_libero` checkpoint, `gs://openpi-assets/checkpoints/pi05_libero`
  (JAX, public). It was converted to PyTorch with openpi's
  [`examples/convert_jax_model_to_pytorch.py`](https://github.com/Physical-Intelligence/openpi/blob/main/examples/convert_jax_model_to_pytorch.py).
  See the openpi README, "PyTorch support".
* Either way, the file is checked against `weights/SHA256SUMS`
  (`c1efa01d…44a`). A different file fails setup.

## The openpi model code

The code that gets traced is openpi's PyTorch pi0.5 (`PI0Pytorch`). It is **not stored in this repo**. `setup.sh`
fetches `src/openpi/models_pytorch/` from [openpi](https://github.com/Physical-Intelligence/openpi) at the pinned
commit `215abfb` into `src/openpi/` (gitignored). It adds two small jax-free excerpts from `openpi_excerpts/` (see
that folder's README). It then copies openpi's patched Gemma / SigLIP / PaliGemma modules into the venv's
`transformers`, as openpi's own install instructions require.

## Scripts: what each one does

| file | what it does | output |
|---|---|---|
| `setup.sh` | uv → Python 3.11.16 venv with `requirements.txt` → openpi code → transformers patch → weights + sha256 check | `.venv/`, `src/openpi/`, `weights/model.safetensors` |
| `reproduce.sh` | runs `setup.sh`, then the 3 stages below, then compares every graph file with `expected/SHA256SUMS` | `outputs/onnx_float/` |
| `scripts/float_common.py` | shared helper: loads the checkpoint into `PI0Pytorch` in fp32, cuts each stack to layers 0–1, makes the seeded example inputs | – |
| `scripts/export_float_onnx.py` | stage 1. Runs the model and records every op with `torch.onnx.export`. Checks the trace in onnxruntime against PyTorch. | `traced/*.onnx`, `traced/export_summary.json`, `logs/1_export.log` |
| `scripts/collapse_traced_onnx.py` | stage 2. Regroups the flat trace into one box per module (ONNX local functions). Writes the runnable file and the Netron file. Checks runnable == trace. | `collapsed/*.onnx`, `collapsed/*_noweights.onnx`, `collapsed/*_collapse_report.json`, `logs/2_collapse.log` |
| `scripts/check_onnx.py` | stage 3, the **parity check**. One random input goes through the ONNX graph twice and through the 2-layer PyTorch model once. Prints inputs, outputs, and SAME / DIFFERENT. | `logs/3_check_onnx.log` |

Each stage can run alone after setup:

```bash
.venv/bin/python scripts/export_float_onnx.py --threads 16
.venv/bin/python scripts/collapse_traced_onnx.py outputs/onnx_float/traced/pi05_float_gemma_expert_2layer.onnx \
    outputs/onnx_float/collapsed/pi05_float_gemma_expert_2layer.onnx --strip-weights --verify
.venv/bin/python scripts/check_onnx.py --seed 3        # parity on a different random input
```

## Output files (`outputs/onnx_float/`)

| file | use it for |
|---|---|
| `collapsed/pi05_float_gemma_expert_2layer_noweights.onnx` | **the main graph to look at**: VLM prefill, action expert, Euler step |
| `collapsed/pi05_float_siglip_2layer_noweights.onnx` | the vision tower graph to look at |
| `collapsed/pi05_float_gemma_expert_2layer.onnx` + `.onnx.data` | the runnable collapsed graph (weights in `.onnx.data`, keep the two files together) |
| `collapsed/pi05_float_siglip_2layer.onnx` | the runnable collapsed vision graph |
| `traced/*.onnx` (+ `.onnx.data`) | the raw flat trace straight out of PyTorch, also runnable |
| `logs/3_check_onnx.log` | the full printout of the parity check, inputs included |
| `SHA256SUMS` | checksums of this run's 8 graph files (compared with `expected/SHA256SUMS`) |

`GRAPHS.md` explains what is inside the graphs: inputs, outputs, every box type, and how the viewer file was tidied.

## Looking at the graphs

Open a `*_noweights.onnx` file in [netron.app](https://netron.app): drag the file onto the page. The page runs in
the browser and does not upload the file. Double-click a box (`VLM_Layer`, `Expert_Layer`, `RMSNorm`…) to open it
into its ops. To run Netron locally instead: `uvx netron outputs/onnx_float/collapsed/pi05_float_gemma_expert_2layer_noweights.onnx`.

Open the runnable `.onnx` files only to inspect the real weights. The gemma one is large and slow in a browser.

## What is checked, and the numbers to expect

| check | where | expected |
|---|---|---|
| exported step looped 8× == the model's own `sample_actions` (PyTorch vs PyTorch) | `logs/1_export.log` | max difference 0 |
| traced graph (onnxruntime) vs PyTorch, every output | `traced/export_summary.json` | ≤ ~1e-5 (fp32 rounding) |
| collapsed graph vs traced graph (onnxruntime), every output | `collapsed/*_collapse_report.json` | exact (0) |
| same random input through the collapsed graph twice | `logs/3_check_onnx.log` | bit-identical, `SAME` |
| same input through the 2-layer PyTorch model | `logs/3_check_onnx.log` | `SAME` to float rounding (relative ~1e-5) |
| every graph file vs `expected/SHA256SUMS` | end of `reproduce.sh` | `all 8 files byte-identical to the reference` |

The graphs have no random op. The flow-matching `noise` is a graph input, so the caller chooses it. In PyTorch,
`sample_actions` draws its own noise when none is passed. That is the only reason two PyTorch calls can differ.

## Layout

```
setup.sh, reproduce.sh   the two entry points
requirements.txt         44 packages pinned to exact versions (torch 2.7.1, transformers 4.53.2, onnx 1.17.0, onnxruntime 1.31.1)
.python-version          3.11.16
scripts/                 the three stages + float_common.py
openpi_excerpts/         two jax-free excerpts of openpi modules (copied into src/openpi/ by setup.sh)
weights/                 config.json, SHA256SUMS; model.safetensors is downloaded here
expected/SHA256SUMS      reference checksums of the 8 graph files
GRAPHS.md                what the graphs contain
src/openpi/              (created by setup.sh, gitignored) openpi's PyTorch model code
outputs/onnx_float/      (created by reproduce.sh, gitignored) graphs and logs
```

## Known traps

* **The weights repo is private.** Without `HF_TOKEN` or a saved login, the download fails with 401/404. Use
  `WEIGHTS_FILE=` if you have the file.
* **The transformers patch is required.** openpi replaces Gemma / SigLIP / PaliGemma modules inside the installed
  `transformers`. `setup.sh` does this and asserts it. If you rebuild `.venv` by hand, re-run `./setup.sh`, or the
  export fails or traces a different model.
* **Exact versions matter for the checksum compare.** A different torch, onnx or transformers changes the graph
  bytes even when all numeric checks pass. Use the pinned `requirements.txt` only.
* **Checksums can differ on another CPU family.** A different CPU or math library could flip the last bit of a
  constant that PyTorch computes during export. The checksum compare would then fail while every numeric check
  still passes. Trust the numeric checks first. `export_summary.json` and `*_collapse_report.json` are never
  compared by checksum.
* **Memory.** Stage 1 holds the full checkpoint in fp32 before slicing it, which needs about 20 GB of RAM. Lower
  `THREADS` if the machine is small. Thread count does not change the output files.
* **Two layers, not the full model.** The outputs are not the full model's actions. The structure and the weights
  of layers 0–1 are the real ones (see `GRAPHS.md`, Caveats).
* **Networks that block PyPI.** If `uv pip install` cannot reach pypi.org (some corporate DNS setups), point uv at
  your mirror with `UV_INDEX_URL=...` or `UV_DEFAULT_INDEX=...`.

## License

Apache-2.0 (`LICENSE`, from openpi). The Gemma weights are under the Gemma terms (`LICENSE_GEMMA.txt`).
