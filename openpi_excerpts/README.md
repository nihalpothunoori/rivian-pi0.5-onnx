# openpi excerpts

`setup.sh` fetches openpi's PyTorch model code (`src/openpi/models_pytorch/`) from
https://github.com/Physical-Intelligence/openpi at a pinned commit. That code imports two openpi modules that
otherwise belong to the JAX side and would pull in jax/flax:

| file here | copied to | what it keeps from upstream |
|---|---|---|
| `gemma.py` | `src/openpi/models/gemma.py` | only `Config` and `get_config` (the Gemma 2B / 300M size table) from `openpi/models/gemma.py` |
| `image_tools.py` | `src/openpi/shared/image_tools.py` | only the PyTorch resize-with-pad path from `openpi/shared/image_tools.py` |

Both are Apache-2.0, from openpi (see `LICENSE`).
