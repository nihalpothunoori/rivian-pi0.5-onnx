"""Model building and ONNX helpers shared by the float export scripts.

Builds the vanilla PyTorch pi0.5 (openpi's PI0Pytorch, unmodified) from weights/model.safetensors, keeps layers 0-1
of the VLM, the action expert and SigLIP, and makes the seeded example inputs the exporter traces with.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
import sys
import types

import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
WEIGHTS = REPO / "weights/model.safetensors"
LOGGER = logging.getLogger("float_common")
IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


@dataclasses.dataclass(frozen=True)
class Pi05Config:
    """The fields PI0Pytorch reads, with the values of the fine-tuned checkpoint's openpi config
    (``Pi0Config(pi05=True, action_horizon=10)``; everything else is the Pi0Config default)."""

    pi05: bool = True
    dtype: str = "bfloat16"
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    action_dim: int = 32
    action_horizon: int = 10
    max_token_len: int = 200
    pytorch_compile_mode: str | None = None


def _slice_to_two_layers(pi0) -> None:
    """Keep layers[0:2] of the VLM, the expert and SigLIP; drop the never-called lm_heads."""
    pgwe = pi0.paligemma_with_expert
    lm = pgwe.paligemma.language_model
    lm.layers = nn.ModuleList(list(lm.layers)[:2])
    lm.config.num_hidden_layers = 2
    ex = pgwe.gemma_expert.model
    ex.layers = nn.ModuleList(list(ex.layers)[:2])
    ex.config.num_hidden_layers = 2
    vm = pgwe.paligemma.vision_tower.vision_model
    vm.encoder.layers = nn.ModuleList(list(vm.encoder.layers)[:2])
    vm.config.num_hidden_layers = 2
    # the lm_heads are never called at inference; drop them (1.5 GB of dead weights)
    pgwe.paligemma.lm_head = nn.Identity()
    pgwe.gemma_expert.lm_head = nn.Identity()

def build_model():
    """The pi0.5 checkpoint in fp32, sliced to two layers per stack."""
    import safetensors.torch

    import openpi.models_pytorch.pi0_pytorch as pi0_mod

    model = pi0_mod.PI0Pytorch(Pi05Config())
    safetensors.torch.load_model(model, str(WEIGHTS))
    model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
    _slice_to_two_layers(model)
    model.eval().requires_grad_(False)
    return model


def make_observation(vocab: int, max_token_len: int):
    """One seeded random observation. It only supplies example inputs for tracing, edge shapes and the
    onnxruntime-vs-PyTorch check; no value of it ends up in the graphs."""
    g = torch.Generator().manual_seed(1234)
    return types.SimpleNamespace(
        images={k: (torch.rand(1, 3, 224, 224, generator=g) * 2 - 1) for k in IMAGE_KEYS},
        image_masks={k: torch.ones(1, dtype=torch.bool) for k in IMAGE_KEYS},
        state=torch.randn(1, 32, generator=g),
        tokenized_prompt=torch.randint(2, vocab, (1, max_token_len), generator=g),
        tokenized_prompt_mask=torch.ones(1, max_token_len, dtype=torch.bool),
        token_ar_mask=None, token_loss_mask=None,
    )



def att_2d_masks(pad_masks: torch.Tensor, att_masks: torch.Tensor) -> torch.Tensor:
    """``pi0_pytorch.make_att_2d_masks`` with ONNX-exportable dtypes: pad bool, att int64 (the
    original cumsums a bool tensor, which ONNX CumSum rejects). Checked equal at export time."""
    cumsum = torch.cumsum(att_masks.to(torch.int64), dim=1)
    att_2d = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d = pad_masks[:, None, :] & pad_masks[:, :, None]
    return att_2d & pad_2d


class _StackCall(nn.Module):
    """Names one use of the shared PaliGemmaWithExpertModel. The ONNX exporter builds node names
    from the modules entered through __call__, and openpi enters the HF stacks with direct
    .forward() calls, so without this both stacks would trace as ``/gemma/layers.N/...``. Calling
    the forward from inside this module's own __call__ gives
    ``/vlm_prefill/layers.N/...`` and ``/expert_denoise/layers.N/...`` instead."""

    def __init__(self, pgwe):
        super().__init__()
        object.__setattr__(self, "_pgwe", pgwe)  # not registered: the weights live under /gemma

    def forward(self, **kw):
        return self._pgwe.forward(**kw)


def compact_uniform_constants(proto, min_elems: int = 4096) -> int:
    """The TorchScript exporter bakes ``zeros_like`` / ``full_like`` of statically shaped tensors
    as dense Constant tensors (an [1, 8, S, S] int64 zero mask is 40 MB per attention layer).
    Replace every uniform-valued Constant with ConstantOfShape(shape) -- identical values, no
    payload. The model is untouched; this only changes how the fill is spelled."""
    import numpy as np
    import onnx

    n = 0
    for idx in range(len(proto.graph.node) - 1, -1, -1):
        node = proto.graph.node[idx]
        if node.op_type != "Constant" or not node.attribute or node.attribute[0].name != "value":
            continue
        t = node.attribute[0].t
        if int(np.prod(t.dims)) < min_elems if t.dims else True:
            continue
        arr = onnx.numpy_helper.to_array(t)
        flat = arr.reshape(-1)
        if not np.all(flat == flat[0]):
            continue
        shape_name = node.output[0] + "_shape"
        shape_node = onnx.helper.make_node("Constant", [], [shape_name], name=node.name + "/shape",
                                           value=onnx.helper.make_tensor("", onnx.TensorProto.INT64, [len(t.dims)], list(t.dims)))
        fill = onnx.helper.make_node("ConstantOfShape", [shape_name], [node.output[0]], name=node.name,
                                     value=onnx.helper.make_tensor("", t.data_type, [1], [flat[0].item()]),
                                     doc_string=node.doc_string + " | uniform fill (was a dense Constant)")
        del proto.graph.node[idx]
        proto.graph.node.insert(idx, fill)
        proto.graph.node.insert(idx, shape_node)
        n += 1
    return n


def validate_with_ort(path: Path, args, input_names, output_names, ref) -> dict:
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feeds = {n: a.detach().cpu().numpy() for n, a in zip(input_names, args, strict=True)}
    outs = sess.run(None, feeds)
    result = {}
    for name, got, want in zip(output_names, outs, ref, strict=True):
        want_np = want.detach().cpu().numpy()
        if want_np.dtype.kind in "iub":
            diff = np.abs(got.astype(np.int64) - want_np.astype(np.int64))
            result[name] = {"max_abs_diff_codes": int(diff.max()) if diff.size else 0, "n_mismatch": int((diff != 0).sum()), "exact": bool((diff == 0).all())}
        else:
            diff = np.abs(got.astype(np.float64) - want_np.astype(np.float64))
            scale = float(np.abs(want_np).max()) or 1.0
            result[name] = {"max_abs_diff": float(diff.max()) if diff.size else 0.0, "ref_absmax": scale, "exact": bool((diff == 0).all())}
    return result
