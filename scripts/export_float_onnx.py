"""Export the vanilla (float) pi0.5 graph, two transformer layers per stack, to ONNX.

The model is the unmodified PyTorch pi0.5 (openpi's PI0Pytorch + the stock transformers Gemma / SigLIP / PaliGemma
modules with openpi's patches), loaded from weights/model.safetensors, with layers[0:2] of each stack kept.
Two graphs, traced from that code with torch.onnx.export:

  pi05_float_gemma_expert_2layer.onnx
      multimodal prefix embedding (SigLIP features -> projector, language tokens -> embedding
      table x sqrt(width), concat, pad / block-attention masks) -> 2-layer PaliGemma VLM
      prefill (RMSNorm, QKV Linear, RoPE, eager attention, GeGLU MLP; K/V cache out) -> suffix
      (noise or x_t_in -> x_t, action_in_proj, sinusoid -> time MLP -> adaRMS conditioning)
      -> 2-layer action expert over [prefix cache ; suffix] (adaRMS, gated residuals)
      -> action_out_proj -> Euler step x_next = x_t + dt * v_t.
  pi05_float_siglip_2layer.onnx
      pixel_values -> patch conv + position table -> 2 encoder layers (LayerNorm, MHA, GELU
      MLP) -> post LayerNorm.

Precision: the graphs are exported and verified in float32. The deployed model is bf16 with
norms / patch embedding / adaRMS dense kept fp32; onnxruntime has no bf16 CPU kernels for most
of these ops and the TorchScript exporter does not trace bf16 reliably, so the runnable graphs
are fp32, about 3.3 GB (external data; the 257152 x 2048 fp32 token table is 2.1 GB).

    .venv/bin/python scripts/export_float_onnx.py
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time

# One traced constant (the time-embedding frequencies) comes from torch.pow, whose last bit depends on the SIMD
# kernel PyTorch picks. Pin the kernel so AVX-512 machines write the same bytes as AVX2 ones.
os.environ.setdefault("ATEN_CPU_CAPABILITY", "avx2")

import torch  # noqa: E402
from torch import nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_common as common  # noqa: E402  (model building, example inputs, onnx helpers)

LOGGER = logging.getLogger("export_float_onnx")
REPO = common.REPO
IMAGE_KEYS = common.IMAGE_KEYS
PRODUCER = "pi0.5 vanilla float (scripts/export_float_onnx.py)"


# ----------------------------------------------------------------------------- model building


def build_float_model(precision: str = "float32"):
    """The two-layer vanilla model.
    ``precision`` is 'float32' or 'bfloat16' (the deployed mixed precision, norms etc. fp32)."""
    model = common.build_model()
    model.paligemma_with_expert.to_bfloat16_for_selected_params(precision)
    # eager attention everywhere so the ONNX shows explicit Q.K^T / Softmax / P.V nodes
    pgwe = model.paligemma_with_expert
    pgwe.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
    pgwe.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001
    pgwe.paligemma.vision_tower.vision_model.config._attn_implementation = "eager"  # noqa: SLF001
    model.eval().requires_grad_(False)
    return model


def reference_observation(model):
    vocab = model.paligemma_with_expert.paligemma.language_model.embed_tokens.num_embeddings
    obs = [common.make_observation(vocab, model.config.max_token_len)]
    H, A = model.config.action_horizon, model.config.action_dim
    noises = [torch.randn(1, H, A, generator=torch.Generator().manual_seed(7 + i)) for i in range(len(obs))]
    return obs, noises


# ----------------------------------------------------------------------------- export wrappers


class FloatPrefixEmbed(nn.Module):
    """SigLIP features -> projector; language tokens -> embedding x sqrt(width); concat; pad mask;
    one bidirectional block (att_masks all 0); position ids = cumsum(pad) - 1. Mirrors
    ``PI0Pytorch.embed_prefix`` + ``make_att_2d_masks`` with the SigLIP tower factored out."""

    def __init__(self, pgwe):
        super().__init__()
        self.image_projector = pgwe.paligemma.multi_modal_projector
        self.language_embed = pgwe.paligemma.language_model.embed_tokens
        self.embed_scale = math.sqrt(self.language_embed.embedding_dim)

    def forward(self, image_features: list[torch.Tensor], image_masks, lang_tokens, lang_mask):
        embs, pads = [], []
        for i, feats in enumerate(image_features):
            emb = self.image_projector(feats)
            embs.append(emb)
            pads.append(image_masks[:, i : i + 1].expand(emb.shape[0], emb.shape[1]))
        embs.append(self.language_embed(lang_tokens) * self.embed_scale)
        pads.append(lang_mask)
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pads, dim=1)
        att_masks = torch.zeros_like(pad_masks, dtype=torch.int64)  # prefix: one bidirectional block
        att_2d = common.att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks.to(torch.int64), dim=1) - 1
        mask4d = torch.where(att_2d[:, None], 0.0, -2.3819763e38)
        return embs, pad_masks, mask4d, position_ids


class NoiseToState(nn.Module):
    """x_t = noise at step 0, the previous step's x_next otherwise (the float Euler state)."""

    def forward(self, noise, x_t_in, step_index):
        return torch.where((step_index == 0).reshape(-1, *([1] * (noise.ndim - 1))), noise, x_t_in)


class FloatSuffixEmbed(nn.Module):
    """x_t -> action_in_proj; step -> t = 1 - step/num_steps -> sinusoid -> time_mlp_in -> SiLU ->
    time_mlp_out -> SiLU = adaRMS conditioning. Mirrors ``PI0Pytorch.embed_suffix`` (pi05)."""

    def __init__(self, pi0, num_steps: int):
        super().__init__()
        self.action_in_proj = pi0.action_in_proj
        self.time_mlp_in, self.time_mlp_out = pi0.time_mlp_in, pi0.time_mlp_out
        self.dim = pi0.action_in_proj.out_features
        self.num_steps = num_steps

    def forward(self, x_t, step_index):
        from openpi.models_pytorch.pi0_pytorch import create_sinusoidal_pos_embedding

        t = (1.0 - step_index.reshape(-1).float() / self.num_steps).expand(x_t.shape[0])
        time_emb = create_sinusoidal_pos_embedding(t, self.dim, min_period=4e-3, max_period=4.0, device=x_t.device)
        time_emb = time_emb.to(torch.float32)
        x = nn.functional.silu(self.time_mlp_in(time_emb))
        adarms_cond = nn.functional.silu(self.time_mlp_out(x))
        return self.action_in_proj(x_t), adarms_cond


class FloatEulerStep(nn.Module):
    """x_next = x_t + dt * v_t with dt = -1/num_steps (``sample_actions`` loop body)."""

    def __init__(self, num_steps: int):
        super().__init__()
        self.register_buffer("dt", torch.tensor(-1.0 / num_steps, dtype=torch.float32))

    def forward(self, x_t, v_t):
        return x_t + self.dt * v_t


class Pi05FloatTwoLayerStep(nn.Module):
    """Prefill (VLM, 2 layers) + one denoise step (expert, 2 layers) + Euler update, vanilla float."""

    def __init__(self, pi0, num_steps: int, n_cam: int):
        super().__init__()
        self.n_cam = n_cam
        self.action_horizon = pi0.config.action_horizon
        self.prefix_embed = FloatPrefixEmbed(pi0.paligemma_with_expert)
        self.noise_to_state = NoiseToState()
        self.suffix_embed = FloatSuffixEmbed(pi0, num_steps)
        self.gemma = pi0.paligemma_with_expert  # holds the weights of both stacks
        self.vlm_prefill = common._StackCall(self.gemma)  # noqa: SLF001
        self.expert_denoise = common._StackCall(self.gemma)  # noqa: SLF001
        self.action_out_proj = pi0.action_out_proj
        self.euler = FloatEulerStep(num_steps)

    def forward(self, *args):
        from transformers.cache_utils import DynamicCache

        feats = list(args[: self.n_cam])
        image_masks, lang_tokens, lang_mask, noise, x_t_in, step_index = args[self.n_cam :]

        # ---- prefix: multimodal embedding + VLM prefill -> K/V cache
        prefix_embs, prefix_pad, prefix_mask4d, prefix_pos = self.prefix_embed(feats, image_masks, lang_tokens, lang_mask)
        (prefix_hidden, _), cache = self.vlm_prefill(attention_mask=prefix_mask4d, position_ids=prefix_pos,
                                                     past_key_values=None, inputs_embeds=[prefix_embs, None], use_cache=True)
        kv = [t for i in range(len(cache.key_cache)) for t in (cache.key_cache[i], cache.value_cache[i])]

        # ---- suffix: x_t, action tokens, adaRMS timestep conditioning
        x_t = self.noise_to_state(noise, x_t_in, step_index)
        suffix_embs, adarms_cond = self.suffix_embed(x_t, step_index)
        B, S = suffix_embs.shape[:2]
        suffix_pad = torch.ones(B, S, dtype=torch.bool)
        suffix_att = torch.cat([torch.ones(B, 1, dtype=torch.int64), torch.zeros(B, S - 1, dtype=torch.int64)], dim=1)
        prefix_pad_2d = prefix_pad[:, None, :].expand(B, S, prefix_pad.shape[1])
        suffix_att_2d = common.att_2d_masks(suffix_pad, suffix_att)
        full_mask4d = torch.where(torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)[:, None], 0.0, -2.3819763e38)
        position_ids = prefix_pad.to(torch.int64).sum(dim=-1, keepdim=True) + torch.cumsum(suffix_pad.to(torch.int64), dim=1) - 1

        # ---- action expert over [prefix K/V cache ; suffix]
        past = DynamicCache.from_legacy_cache(tuple((kv[2 * i], kv[2 * i + 1]) for i in range(len(kv) // 2)))
        (_, suffix_out), _ = self.expert_denoise(attention_mask=full_mask4d, position_ids=position_ids, past_key_values=past,
                                                 inputs_embeds=[None, suffix_embs], use_cache=False, adarms_cond=[None, adarms_cond])
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :].to(torch.float32))

        # ---- Euler update
        x_next = self.euler(x_t, v_t)
        # prefix_hidden (the VLM's final-norm output) is dead at inference -- sample_actions only
        # keeps the cache -- but exporting it keeps the whole last VLM layer in the graph.
        return (*kv, prefix_hidden, x_t, adarms_cond, v_t, x_next)


class SiglipFloatTwoLayer(nn.Module):
    def __init__(self, pgwe):
        super().__init__()
        self.vision_tower = pgwe.paligemma.vision_tower

    def forward(self, pixel_values):
        return self.vision_tower(pixel_values=pixel_values).last_hidden_state


# ----------------------------------------------------------------------------- labelling

# (scope regex, op type regex) -> doc string. First match wins.
_LABELS: list[tuple[str, str, str]] = [
    (r"prefix_embed/image_projector", r"MatMul|Gemm", "multimodal projector: Linear(SigLIP width -> Gemma width) on every camera's tokens"),
    (r"prefix_embed/image_projector", r"Add", "multimodal projector bias"),
    (r"prefix_embed/language_embed", r"Gather", "language token embedding: table gather (257152 x width)"),
    (r"prefix_embed", r"Mul", "Gemma embedding scale: x sqrt(width)"),
    (r"prefix_embed", r"CumSum", "position ids / block mask: cumulative sum of the pad / att masks"),
    (r"prefix_embed", r"LessOrEqual|And|Where", "attention mask build (big_vision make_att_2d_masks): 0 / -2.38e38 additive mask"),
    (r"noise_to_state", r".*", "x_t = noise at step 0, x_t_in otherwise"),
    (r"suffix_embed/action_in_proj", r"MatMul|Gemm", "action_in_proj: Linear(action_dim -> expert width) on the noisy action chunk"),
    (r"suffix_embed/time_mlp_in", r"MatMul|Gemm", "adaRMS time MLP: time_mlp_in Linear(width -> width)"),
    (r"suffix_embed/time_mlp_out", r"MatMul|Gemm", "adaRMS time MLP: time_mlp_out Linear(width -> width)"),
    (r"suffix_embed", r"Sin|Cos", "sinusoidal timestep embedding (min_period 4e-3, max_period 4.0; float64)"),
    (r"suffix_embed", r"Sigmoid", "SiLU: x * sigmoid(x)"),
    (r"suffix_embed", r".*", "timestep t = 1 - step/num_steps and sinusoid / MLP glue"),
    (r"euler", r".*", "Euler update: x_next = x_t + dt * v_t (dt = -1/num_steps)"),
    (r"action_out_proj", r"MatMul|Gemm", "action_out_proj: Linear(expert width -> action_dim) -> velocity v_t"),
    (r"input_layernorm|post_attention_layernorm|/norm/", r".*dense.*", "adaRMS modulation: Linear(cond -> 3 x hidden) -> scale, shift, gate"),
    (r"input_layernorm|post_attention_layernorm|/norm/", r"Pow|ReduceMean", "RMSNorm: mean(x^2) over the hidden dim (fp32)"),
    (r"input_layernorm|post_attention_layernorm|/norm/", r"Sqrt|Reciprocal|Div", "RMSNorm: rsqrt(var + eps)"),
    (r"input_layernorm|post_attention_layernorm|/norm/", r"Split", "adaRMS: chunk modulation into scale, shift, gate"),
    (r"input_layernorm|post_attention_layernorm|/norm/", r".*", "RMSNorm / adaRMS: x * rsqrt(var+eps) * (1 + weight)  or  * (1 + scale) + shift"),
    (r"layer_norm1|layer_norm2|post_layernorm", r".*", "LayerNorm (eps 1e-6): (x - mean) / sqrt(var + eps) * gamma + beta"),
    (r"self_attn/(q|k|v|o|out)_proj", r"MatMul|Gemm", "attention projection: Linear"),
    (r"self_attn/(q|k|v|o|out)_proj", r"Add", "attention projection bias"),
    (r"self_attn", r"Softmax", "softmax over the keys (fp32)"),
    (r"self_attn|rotary_emb", r"Sin|Cos", "RoPE: cos / sin of position x inv_freq (theta 10000)"),
    (r"self_attn", r"Neg", "RoPE rotate_half"),
    (r"self_attn", r"Concat", "RoPE rotate_half / K-V cache concat"),
    (r"self_attn", r"MatMul", "attention GEMM: Q.K^T scores or P.V"),
    (r"self_attn", r".*", "attention glue (head split / merge, scaling, additive mask, RoPE multiply-add)"),
    (r"mlp/(gate|up|down)_proj|mlp/fc[12]", r"MatMul|Gemm", "MLP projection: Linear"),
    (r"mlp/fc[12]", r"Add", "MLP bias"),
    (r"mlp", r"Tanh", "GELU, tanh approximation (gelu_pytorch_tanh)"),
    (r"mlp", r"Mul", "GELU polynomial / GeGLU product gelu(gate) * up"),
    (r"mlp", r".*", "GELU (tanh form) arithmetic"),
    (r"patch_embedding", r"Conv", "SigLIP patch embedding: Conv2d 3 -> width, 14x14 kernel, stride 14"),
    (r"position_embedding", r"Gather", "SigLIP position table gather (256 x width)"),
    (r"embeddings", r".*", "SigLIP embedding: patch + position add / flatten"),
    (r"vision_tower|encoder/layers", r"Add", "residual stream add"),
    (r"gemma|layers\.\d", r"Add", "residual stream add (gated: x + y * gate in the expert)"),
    (r"gemma|layers\.\d", r"Mul", "gated residual: y * gate"),
]
_ROLE_PREFIX = [
    (r"^/prefix_embed", "stage: multimodal prefix embedding"),
    (r"^/vlm_prefill/layers\.(\d+)", "stage: PaliGemma VLM prefill, layer {0}"),
    (r"^/vlm_prefill/norm", "stage: PaliGemma VLM prefill, final norm (output unused at inference)"),
    (r"^/vlm_prefill/rotary_emb", "stage: PaliGemma VLM prefill, RoPE cos/sin generation"),
    (r"^/vlm_prefill", "stage: PaliGemma VLM prefill"),
    (r"^/expert_denoise/layers\.(\d+)", "stage: action expert denoise, layer {0}"),
    (r"^/expert_denoise/norm", "stage: action expert denoise, final adaRMS norm"),
    (r"^/expert_denoise/rotary_emb", "stage: action expert denoise, RoPE cos/sin generation"),
    (r"^/expert_denoise", "stage: action expert denoise"),
    (r"^/noise_to_state", "stage: noise -> x_t"),
    (r"^/suffix_embed", "stage: suffix embedding (action tokens, sinusoid + time MLP -> adaRMS cond)"),
    (r"^/action_out_proj", "stage: action head"),
    (r"^/euler", "stage: Euler step"),
    (r"^/vision_tower/vision_model/embeddings", "stage: SigLIP patch + position embedding"),
    (r"^/vision_tower/vision_model/encoder/layers\.(\d+)", "stage: SigLIP encoder layer {0}"),
    (r"^/vision_tower/vision_model/post_layernorm", "stage: SigLIP post LayerNorm"),
]


def label_graph(model_proto, legend: str, root_stage: str = "stage: glue") -> dict:
    """Name every node by scope + op (unique) and attach a stage / primitive description."""
    import onnx

    counts: collections.Counter = collections.Counter()
    stage_counts: collections.Counter = collections.Counter()
    seen: collections.Counter = collections.Counter()
    for node in model_proto.graph.node:
        scope = node.name.rsplit("/", 1)[0] if "/" in node.name else ""
        base = node.name or f"{node.op_type}"
        seen[base] += 1
        if seen[base] > 1:
            node.name = f"{base}_{seen[base]}"
        stage = root_stage if node.name.count("/") <= 1 else "stage: glue"
        for pat, text in _ROLE_PREFIX:
            m = re.match(pat, node.name)
            if m:
                stage = text.format(*m.groups())
                break
        desc = ""
        for spat, opat, text in _LABELS:
            if re.search(spat, scope or node.name) and re.fullmatch(opat, node.op_type):
                desc = text
                break
        node.doc_string = f"{stage} | {desc}" if desc else stage
        counts[node.op_type] += 1
        stage_counts[stage] += 1
    model_proto.graph.doc_string = legend
    model_proto.producer_name = PRODUCER
    onnx.helper.set_model_props(model_proto, {"legend": legend})
    return {"ops": dict(counts.most_common()), "stages": dict(stage_counts.most_common()), "n_nodes": len(model_proto.graph.node)}


def payload_bytes(proto) -> int:
    """Initializer payload size. ``proto.ByteSize()`` raises above 2 GB (protobuf limit), which the fp32
    real gemma graph exceeds (2.1 GB token table), so the external-data decision is made from the tensors."""
    return sum(len(t.raw_data) if t.raw_data else sum(len(f) for f in (t.float_data, t.int32_data, t.int64_data, t.double_data)) * 8
               for t in proto.graph.initializer) + sum(len(a.t.raw_data) for n in proto.graph.node for a in n.attribute if a.name == "value" and a.t.raw_data)


def export_graph(module, args, path: Path, input_names, output_names, opset: int, legend: str,
                 root_stage: str = "stage: glue") -> dict:
    """Trace, compact uniform constants, label, save (external data above 1.8 GB), check, verify in ORT."""
    import onnx

    module.eval()
    with torch.no_grad():
        ref = module(*args)
    ref = list(ref) if isinstance(ref, (tuple, list)) else [ref]
    t0 = time.time()
    tmp = path.parent / f"_tmp_{path.stem}"
    tmp.mkdir(exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(module, tuple(args), str(tmp / "model.onnx"), input_names=input_names,
                          output_names=output_names, opset_version=opset, do_constant_folding=False, dynamo=False)
    LOGGER.info("exported %s in %.1fs", path.name, time.time() - t0)
    proto = onnx.load(str(tmp / "model.onnx"), load_external_data=True)
    n_fill = common.compact_uniform_constants(proto)
    census = label_graph(proto, legend, root_stage)
    census["uniform_constants_compacted"] = n_fill
    big = payload_bytes(proto) > 1_800_000_000
    for stale in path.parent.glob(path.name + "*"):
        stale.unlink()
    if big:
        onnx.save_model(proto, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                        location=path.name + ".data", size_threshold=0)
    else:
        onnx.save_model(proto, str(path))
    shutil.rmtree(tmp)
    onnx.checker.check_model(str(path))
    census["validation"] = common.validate_with_ort(path, args, input_names, output_names, ref)
    census["inputs"] = [{"name": n, "shape": list(a.shape), "dtype": str(a.dtype).replace("torch.", "")} for n, a in zip(input_names, args, strict=True)]
    census["outputs"] = [{"name": n, "shape": list(r.shape), "dtype": str(r.dtype).replace("torch.", "")} for n, r in zip(output_names, ref, strict=True)]
    census["file_mb"] = round(sum(p.stat().st_size for p in path.parent.glob(path.name + "*")) / 1e6, 1)
    return census


def check_step_module_against_sample_actions(model, step: nn.Module, feats, img_masks, lang_tokens, lang_masks, obs, noise, num_steps: int) -> dict:
    """Loop the exported step module num_steps times and compare with the model's own sample_actions:
    proves the wrapper is the vanilla inference, not a re-implementation of it."""
    B = lang_tokens.shape[0]
    x = torch.zeros_like(noise)
    with torch.no_grad():
        for i in range(num_steps):
            outs = step(*feats, torch.stack(img_masks, dim=1), lang_tokens, lang_masks, noise, x, torch.tensor([i], dtype=torch.int64))
            x = outs[-1]
        ref = model.sample_actions("cpu", obs, noise=noise, num_steps=num_steps)
    diff = (x - ref).abs()
    return {"max_abs_diff": float(diff.max()), "ref_absmax": float(ref.abs().max()), "batch": B}


# ----------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num-steps", type=int, default=8, help="denoise steps (dt = -1/num_steps)")
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--skip", nargs="*", default=(), choices=("gemma", "siglip"))
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = a.out or REPO / "outputs/onnx_float/traced"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)

    model = build_float_model("float32")
    obs_list, noises = reference_observation(model)
    obs, noise = obs_list[0], noises[0]
    pgwe = model.paligemma_with_expert
    summary = {"num_steps": a.num_steps, "precision": "float32 (deployed model: bf16 with norms / patch "
               "embedding / adaRMS dense fp32)", "graphs": {}}

    images, img_masks, lang_tokens, lang_masks, _state = model._preprocess_observation(obs, train=False)  # noqa: SLF001
    with torch.no_grad():
        feats = [pgwe.paligemma.vision_tower(pixel_values=im).last_hidden_state for im in images]
    B = lang_tokens.shape[0]

    if "siglip" not in a.skip:
        legend = ("SigLIP vision tower, 2 encoder layers, vanilla float: 14x14/14 patch Conv2d + learned position table, "
                  "[LayerNorm -> multi-head attention (Q.K^T * scale, softmax, P.V, out_proj) -> residual add -> LayerNorm -> "
                  "fc1 -> GELU(tanh) -> fc2 -> residual add] x2, post LayerNorm.")
        summary["graphs"]["siglip"] = export_graph(
            SiglipFloatTwoLayer(pgwe), [images[0]], out / "pi05_float_siglip_2layer.onnx",
            ["pixel_values"], ["image_features"], a.opset, legend, root_stage="stage: SigLIP vision-model glue")
        LOGGER.info("siglip: %s", json.dumps(summary["graphs"]["siglip"]["validation"]))

    if "gemma" not in a.skip:
        from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

        pad = torch.cat([*(m[:, None].expand(B, f.shape[1]) for m, f in zip(img_masks, feats, strict=True)), lang_masks], 1)
        att = torch.cat([torch.ones(B, 1, dtype=torch.int64), torch.zeros(B, pad.shape[1] - 1, dtype=torch.int64)], 1)
        assert torch.equal(common.att_2d_masks(pad, att), make_att_2d_masks(pad, att.bool()))
        assert torch.equal(common.att_2d_masks(pad, torch.zeros_like(att)), make_att_2d_masks(pad, torch.zeros_like(att).bool()))
        step = Pi05FloatTwoLayerStep(model, a.num_steps, len(images))
        summary["step_module_vs_sample_actions"] = check_step_module_against_sample_actions(
            model, step, feats, img_masks, lang_tokens, lang_masks, obs, noise, a.num_steps)
        LOGGER.info("step module looped %d x vs model.sample_actions: %s", a.num_steps, summary["step_module_vs_sample_actions"])
        x0 = torch.zeros(B, model.config.action_horizon, model.config.action_dim, dtype=torch.float32)
        args = [*feats, torch.stack(img_masks, dim=1), lang_tokens, lang_masks, noise, x0, torch.zeros(1, dtype=torch.int64)]
        in_names = [f"siglip_features_{k}" for k in IMAGE_KEYS[: len(images)]] + [
            "image_masks", "lang_tokens", "lang_mask", "noise", "x_t_in", "step_index"]
        n_layers = len(pgwe.paligemma.language_model.layers)
        out_names = [f"kv_cache_layer{i}_{kv}" for i in range(n_layers) for kv in ("key", "value")] + [
            "prefix_hidden_final_unused", "x_t", "adarms_cond", "v_t", "x_next"]
        legend = ("pi0.5 vanilla float, 2 layers of the PaliGemma VLM and 2 layers of the action expert, one denoise step. "
                  "/prefix_embed: SigLIP features -> projector, language tokens -> embedding x sqrt(width), pad / block masks, "
                  "position ids. /vlm_prefill: VLM prefill (RMSNorm, QKV Linear, RoPE, eager attention with additive mask, "
                  "GeGLU MLP with GELU(tanh), residual stream) -> K/V cache. /noise_to_state: x_t = noise at step 0 else x_t_in. "
                  "/suffix_embed: x_t -> action_in_proj; t = 1 - step/num_steps -> sinusoid -> time_mlp_in -> SiLU -> "
                  "time_mlp_out -> SiLU = adaRMS cond. /expert_denoise: action expert over [prefix cache ; suffix] with adaRMS "
                  "(normed * (1 + scale) + shift, gate on the residual). /action_out_proj -> v_t. /euler: x_next = x_t + dt * v_t. "
                  f"Loop the suffix half {a.num_steps} times with x_t_in <- x_next; x_next after the last step is the action chunk.")
        summary["graphs"]["gemma_expert"] = export_graph(
            step, args, out / "pi05_float_gemma_expert_2layer.onnx", in_names, out_names, a.opset, legend,
            root_stage="stage: step glue (expert masks, position ids, K/V cache packing)")
        LOGGER.info("gemma_expert: %s", json.dumps(summary["graphs"]["gemma_expert"]["validation"]))

    (out / "export_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    LOGGER.info("wrote %s", out / "export_summary.json")


if __name__ == "__main__":
    sys.exit(main())
