# pi0.5 float ONNX graphs

Builds ONNX graphs of the unmodified PyTorch pi0.5 model (SigLIP vision tower, Gemma VLM, action
expert; the first two layers of each stack). It then checks the graphs against PyTorch, and checks that the same
input gives the same output twice. Everything runs on CPU in fp32.

**Just want to look at the graphs?** They are committed in **[`graphs/`](graphs/)**. Open
`graphs/pi05_float_gemma_expert_2layer_noweights.onnx` in [netron.app](https://netron.app). No setup is needed (see
[Looking at the graphs](#looking-at-the-graphs)).

**To rebuild them and check parity yourself:**

```bash
git clone git@github.com:nihalpothunoori/rivian-pi0.5-onnx.git
cd rivian-pi0.5-onnx
./reproduce.sh        # setup + build + parity checks + checksum compare; exit code 0 = everything passed
```

That one command is the whole procedure. It needs a Linux x86_64 machine (glibc 2.28 or newer: Ubuntu 20.04+,
Debian 10+, RHEL 8+) with `bash`, `curl` and `tar`, 26 GB of free disk and 24 GB of free RAM. No Python, GPU,
account or token is needed, and nothing is written outside this folder.

The first run downloads:

| what | from | size |
|---|---|---|
| `micromamba` | github.com | 19 MB |
| Python 3.11 and the packages | conda-forge (conda.anaconda.org) | about 2.5 GB |
| openpi's PyTorch model code | github.com | under 1 MB |
| the pi0.5 checkpoint | huggingface.co | 14.5 GB |

It then builds and checks the graphs (about 3 minutes on 48 cores) and ends with `PASS`. Re-running skips every
finished setup step, and an interrupted checkpoint download resumes where it stopped.

## Python environment

`setup.sh` builds `.venv` from **conda-forge**: the exact package builds listed in `conda-linux-64.txt`, installed
with `micromamba`. No solver runs, so every machine gets the same files. pypi.org is not contacted, which matters
on networks that block it.

The reference graphs were first built with PyPI wheels (`requirements.txt`). The conda-forge environment rebuilds
all 8 files byte-identically:

| | conda-forge (default) | PyPI (`PACKAGES=pypi`) |
|---|---|---|
| torch | 2.7.1, CPU build | 2.7.1, CUDA build |
| transformers, onnx, numpy, safetensors | 4.53.2, 1.17.0, 1.26.4, 0.5.3 | same |
| onnxruntime | 1.31.0 | 1.31.1 |
| protobuf | 5.29.3 | 4.25.8 |
| Python | 3.11.18 | 3.11.16 |
| download | about 2.5 GB | about 4 GB |

To use the PyPI route instead (uv + `requirements.txt`), run `PACKAGES=pypi ./reproduce.sh`. It needs pypi.org, or
a mirror passed as `UV_DEFAULT_INDEX=https://<your-mirror>/simple`. A mirror already configured for pip
(`pip.conf` or `PIP_INDEX_URL`) is picked up without that.

## Weights

The pi0.5 checkpoint in PyTorch format, **`weights/model.safetensors`** (14.5 GB fp32, not in git).
`setup.sh` downloads it from the public Hugging Face repo
[`lerobot/pi05_libero_base`](https://huggingface.co/lerobot/pi05_libero_base) at a pinned revision, and checks its
sha256 against `weights/SHA256SUMS` (`21b87117…`). That file is openpi's `pi05_libero` checkpoint (pi0.5
fine-tuned by Physical Intelligence) converted to PyTorch in fp32. Compared tensor by tensor with our own
conversion, all 812 tensors are byte-identical except `gemma_expert.lm_head.weight`. That tensor is not in
openpi's checkpoint, so the converter fills it with random values, and the model never uses it. Both files build
byte-identical graphs.

To convert the checkpoint yourself instead, run `WEIGHTS_SOURCE=openpi ./reproduce.sh`. That runs
**`scripts/get_checkpoint.sh`**, which:

1. clones [openpi](https://github.com/Physical-Intelligence/openpi) at the pinned commit into `.cache/openpi-src/`
   and builds openpi's own environment from its `uv.lock` (JAX, flax, orbax);
2. downloads the public JAX checkpoint `gs://openpi-assets/checkpoints/pi05_libero` anonymously into
   `.cache/openpi/`. That is the checkpoint's name in openpi's bucket: pi0.5 fine-tuned by Physical Intelligence.
3. converts it with openpi's
   [`examples/convert_jax_model_to_pytorch.py`](https://github.com/Physical-Intelligence/openpi/blob/main/examples/convert_jax_model_to_pytorch.py)
   (`--precision float32`);
4. zeroes `gemma_expert.lm_head.weight`. That tensor is not in the JAX checkpoint, so the converter fills it with
   random values. The model never uses it, and zeroing it makes the file identical on every run.

The result is checked against `weights/SHA256SUMS` (`bce67ad3…`). The conversion needs about 35 GB of RAM,
40 GB of disk, and a few hundred more packages from pypi.org.

If you already have either file, `WEIGHTS_FILE=/path/to/model.safetensors ./reproduce.sh` copies it in instead.

## The openpi model code

The code that gets traced is openpi's PyTorch pi0.5 (`PI0Pytorch`). It is **not stored in this repo**. `setup.sh`
fetches `src/openpi/models_pytorch/` from [openpi](https://github.com/Physical-Intelligence/openpi) at the pinned
commit `215abfb` into `src/openpi/` (gitignored). It adds two small jax-free excerpts from `openpi_excerpts/` (see
that folder's README). It then copies openpi's patched Gemma / SigLIP / PaliGemma modules into the venv's
`transformers`, as openpi's own install instructions require.

## Scripts: what each one does

| file | what it does | output |
|---|---|---|
| `reproduce.sh` | the one entry point: runs `setup.sh`, then the 3 stages below, then compares every graph file with `expected/SHA256SUMS` | `outputs/onnx_float/` |
| `setup.sh` | run by `reproduce.sh`: micromamba → `.venv` from `conda-linux-64.txt` → openpi code → transformers patch → checkpoint download + sha256 check | `.tools/`, `.venv/`, `src/openpi/`, `weights/model.safetensors` |
| `scripts/get_checkpoint.sh` | only with `WEIGHTS_SOURCE=openpi`: downloads openpi's public JAX checkpoint and converts it to PyTorch with openpi's own script (see [Weights](#weights)) | `weights/model.safetensors` |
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

## Where the ONNX files are

### In the repo: `graphs/` (committed, no setup needed)

| file | what it is |
|---|---|
| `graphs/pi05_float_gemma_expert_2layer_noweights.onnx` | **the main graph to look at**: VLM prefill, action expert, Euler step |
| `graphs/pi05_float_siglip_2layer_noweights.onnx` | the vision tower graph to look at |
| `graphs/pi05_float_gemma_expert_2layer.onnx` | the runnable gemma graph's structure. Its weights live in `.onnx.data` (3.2 GB), which is built by `reproduce.sh` and is not in git. |
| `graphs/logs/3_check_onnx.log` | the full printout of the last parity check, inputs included |
| `graphs/logs/1_export.log`, `2_collapse.log` | the stage 1 and stage 2 logs of that run |
| `graphs/export_summary.json`, `graphs/*_collapse_report.json` | per-output differences: trace vs PyTorch, and collapsed vs trace |

These are the files from the fresh-clone test run. Their checksums match `expected/SHA256SUMS`.

### Built by `./reproduce.sh`: `outputs/onnx_float/` (gitignored)

The files with weights are too big for GitHub (over 100 MB), so `reproduce.sh` builds them here.

| file | what it is |
|---|---|
| `collapsed/pi05_float_gemma_expert_2layer.onnx` + `.onnx.data` | runnable collapsed gemma graph (keep the two files together) |
| `collapsed/pi05_float_siglip_2layer.onnx` | runnable collapsed vision graph (126 MB, weights inline) |
| `collapsed/*_noweights.onnx` | the viewer files, identical to the ones in `graphs/` |
| `traced/*.onnx` (+ `.onnx.data`) | the raw flat trace straight out of PyTorch, also runnable |
| `logs/` | this run's stage logs |
| `SHA256SUMS` | checksums of this run's 8 graph files, compared with `expected/SHA256SUMS` |

`GRAPHS.md` explains what is inside the graphs: inputs, outputs, every box type, and how the viewer file was tidied.

## Looking at the graphs

Open `graphs/pi05_float_gemma_expert_2layer_noweights.onnx` in [netron.app](https://netron.app): drag the file onto
the page. The page runs in the browser and does not upload the file. Double-click a box (`VLM_Layer`,
`Expert_Layer`, `RMSNorm`…) to open it into its ops. To run Netron locally instead:
`uvx netron graphs/pi05_float_gemma_expert_2layer_noweights.onnx`.

Open the runnable files under `outputs/` only to inspect the real weights. The gemma one is large and slow in a browser.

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
reproduce.sh             the entry point; it runs setup.sh first
setup.sh                 tools, Python environment, openpi code, checkpoint (everything stays in this folder)
conda-linux-64.txt       the default environment: exact conda-forge builds (torch 2.7.1, transformers 4.53.2, onnx 1.17.0)
requirements.txt         the PACKAGES=pypi environment: 44 PyPI packages pinned to exact versions
.python-version          3.11.16, the Python of the PACKAGES=pypi environment
scripts/                 the three stages, float_common.py, get_checkpoint.sh
openpi_excerpts/         two jax-free excerpts of openpi modules (copied into src/openpi/ by setup.sh)
graphs/                  the committed ONNX graphs (viewer files, gemma graph structure) + logs of the last run
weights/                 config.json, SHA256SUMS; setup.sh downloads model.safetensors here
expected/SHA256SUMS      reference checksums of the 8 graph files
GRAPHS.md                what the graphs contain
.tools/, .venv/, .cache/ (created by setup.sh, gitignored) micromamba, Python, the packages
src/openpi/              (created by setup.sh, gitignored) openpi's PyTorch model code
outputs/onnx_float/      (created by reproduce.sh, gitignored) graphs and logs
```

## Known traps

* **Converting the checkpoint yourself needs about 35 GB of RAM.** This applies only to `WEIGHTS_SOURCE=openpi`.
  openpi's stock converter holds the JAX parameters and the PyTorch model in memory at the same time.
* **The transformers patch is required.** openpi replaces Gemma / SigLIP / PaliGemma modules inside the installed
  `transformers`. `setup.sh` does this and asserts it. If you rebuild `.venv` by hand, re-run `./setup.sh`, or the
  export fails or traces a different model.
* **Exact versions matter for the checksum compare.** A different torch, onnx or transformers changes the graph
  bytes even when all numeric checks pass. Use `conda-linux-64.txt` or the pinned `requirements.txt` only.
* **One constant depends on the CPU kernel.** The time-embedding frequencies (a 512-value float64 constant in
  the gemma graph) are computed by `torch.pow` during export, and their last bit depends on which SIMD kernel
  PyTorch picks. `reproduce.sh` and `export_float_onnx.py` pin the kernel to AVX2 (`ATEN_CPU_CAPABILITY=avx2`) so
  that machines with AVX-512 use the same kernel as the reference run. On a CPU without AVX2, 6 of the 512 values
  differ in the last bit. The three gemma files that hold the constant then fail the checksum compare while every
  numeric check still passes. `export_summary.json` and `*_collapse_report.json` are never compared by checksum.
* **Memory.** Stage 1 holds the full checkpoint in fp32 before slicing it, and the run peaks at about 22 GB of RAM. Lower
  `THREADS` if the machine is small. Thread count does not change the output files.
* **Two layers, not the full model.** The outputs are not the full model's actions. The structure and the weights
  of layers 0–1 are the real ones (see `GRAPHS.md`, Caveats).
* **Networks that block PyPI.** The default route does not use pypi.org. Only `PACKAGES=pypi` and
  `WEIGHTS_SOURCE=openpi` do; where pypi.org is blocked they stop with a message saying so.

## License

Apache-2.0 (`LICENSE`, from openpi). The Gemma weights are under the Gemma terms (`LICENSE_GEMMA.txt`).
