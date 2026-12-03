# ONNX graphs of the vanilla (float) pi0.5 model (two layers per stack)

Built from the **unmodified PyTorch pi0.5** (openpi's `PI0Pytorch`), with layers 0 and 1 of the VLM, the action
expert and SigLIP kept. Every node in every file is an op `torch.onnx.export` recorded while the model ran.

```
outputs/onnx_float/
  traced/     the raw trace: one flat node per op, named after the PyTorch module it ran in
              (/vlm_prefill/layers.0/self_attn/q_proj/MatMul). Runnable, checked against PyTorch.
  collapsed/  the same nodes regrouped by module into ONNX local functions. Runnable, bit-identical to traced/.
              *_noweights.onnx is the viewer file for netron.app.
```

Two graphs in each folder:

* `pi05_float_siglip_2layer`: `pixel_values float [1, 3, 224, 224] -> image_features float [1, 256, 1152]`.
* `pi05_float_gemma_expert_2layer`: Gemma VLM prefill (2 layers) plus one denoise step of the action expert
  (2 layers, adaRMS), `action_out_proj` and the Euler update.

## Gemma + expert graph: inputs and outputs

In deployment the prefix half runs once and the expert half loops `num_steps = 8` times with `x_t_in <- x_next`
(the vanilla `sample_actions` default is 10; pass `--num-steps` to `export_float_onnx.py`).

| input | shape | meaning |
|---|---|---|
| `siglip_features_{base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb}` | float [1, 256, 1152] | SigLIP graph outputs, one per camera |
| `image_masks`, `lang_tokens`, `lang_mask` | bool [1, 3], int64 [1, 200], bool [1, 200] | camera flags, prompt tokens, prompt pad mask |
| `noise` | float [1, 10, 32] | flow-matching noise sample (used at step 0) |
| `x_t_in` | float [1, 10, 32] | the previous step's `x_next` (ignored at step 0) |
| `step_index` | int64 [1] | 0..7, t = 1 - step/8 |

| output | meaning |
|---|---|
| `x_next` | `x_t + dt * v_t`; after the last step this is the action chunk |
| `v_t`, `x_t`, `adarms_cond` | velocity, the state the step started from, the timestep conditioning |
| `kv_cache_layer{0,1}_{key,value}` | the VLM prefix cache the expert attends to |
| `prefix_hidden_final_unused` | the VLM's final-norm output; inference only keeps the cache |

`noise` is an input, so the graph has no random op and equal inputs give equal outputs
(`scripts/check_onnx.py`).

## collapsed/ : the trace, grouped into module boxes

`scripts/collapse_traced_onnx.py` rewrites `traced/*.onnx`; it adds no op and removes none from the runnable file.

1. Each module scope becomes one box: `RMSNorm`, `AdaRMSNorm`, `LayerNorm`, `GELU`, `RoPETable`, `NoiseToState`,
   and one box per transformer layer (`VLM_Layer`, `Expert_Layer`, `SigLIP_Layer`).
2. Ops PyTorch ran outside any sub-module are split at the `MatMul` / `Softmax` anchors and grouped by what they
   do: `RoPE`, `Softmax` (logit scale, additive mask, softmax), `TimeMLP`, `BuildPrefixMask`, `BuildExpertMask`,
   `ScaleAndConcatTokens`. The `Concat` that joins the prefix K or V cache in the expert is its own box.
3. Scalar constants of a body (eps, the attention scaling, the Euler dt) become parameters of the box, so boxes
   that differ only in such a value share one type. Netron lists them under the node's attributes.
4. Boxes with identical bodies share one type, so `VLM_Layer`, `Expert_Layer` and `SigLIP_Layer` are each
   defined once and used twice. A body that differs gets a suffix (`AdaRMSNorm_nogate` is the expert's final
   norm, whose unused gate branch the exporter pruned).
5. Box inputs list activations first and weights last. Edges are named after the op that produces them
   (`vlm_prefill/layers.0`, `self_attn/q_proj`, `rotary_emb:0` for the first output of a box with several); the
   viewer file names the outputs of the multi-output boxes instead (`BuildPrefixMask:attn_mask`, `RoPE:q`).

**Two files per graph.** `pi05_float_*_2layer.onnx` is the executable one: onnxruntime inlines the functions and
the outputs are bit-identical to `traced/` (`*_collapse_report.json`). `pi05_float_*_2layer_noweights.onnx` is the
viewer file: tensor data dropped, and inside every box the shape plumbing and layout glue (Shape, Cast, Reshape,
Transpose, Unsqueeze, Expand) removed, so a box shows only arithmetic. A box whose body is then one or two plain
ops is drawn as those ops: a linear layer is `MatMul` with its weight attached, a residual is `Add`, the gated
residual `Mul` + `Add`, the Euler step `Mul` + `Add`. The viewer file is not executable.

The viewer file is also arranged for reading (`--no-arrange` keeps the trace order):

* A layer body is listed by depth from its inputs, q / k first: norm, projections, RoPE, K cache concat, Q.K^T,
  softmax, P.V, o_proj, residual, norm, MLP, residual. The V branch (the V projection and the V cache concat) is
  ready several levels before P.V needs it, so it is listed right before P.V. Netron then draws it as its own
  column instead of threading it through the q / k path.
* A box lists the tensor it transforms first, then its other activations and its weights in the order the body
  uses them. The names Netron draws are `hidden_in`, `position_ids`, `attn_mask`, `adarms_cond`,
  `kv_cache_layerN_key` / `_value` on the way in and `hidden_out`, `k_cache`, `v_cache` on the way out.
* A layout op that only turns a box input or output into another box output is dropped: the K^T transpose after
  RoPE, and the head split of V that is the value cache. The cache edges inside a `VLM_Layer` therefore show the
  shape before that layout op.
* The RoPE cos / sin table is drawn inside `RoPE`, so a layer takes `position_ids`. The trace computes the table
  once per stack and shares it between the two layers; `collapsed/pi05_float_*_2layer.onnx` keeps it that way.

The top level of the viewer file is tidied as well (`--no-tidy` keeps it as traced):

* A linear layer with a bias, traced as `MatMul` + `Add`, is drawn as one `Gemm` with weight and bias attached.
* A graph output that only exposes an internal edge is not drawn as an output: the K/V cache, `x_t`, `adarms_cond`
  and `v_t` stay as edges between the nodes that use them. `prefix_hidden_final_unused` and the VLM final norm that
  only feeds it are left out. The one output drawn is `x_next`. The runnable files keep all nine outputs.
* Each node is listed with the node that first reads it, so the graph reads stage by stage.

Top level of the gemma viewer graph (18 nodes):

```
BuildPrefixMask, Gemm (projector) x3 cameras, Gather (token table) -> ScaleAndConcatTokens -> VLM_Layer x2
BuildExpertMask, TimeMLP, NoiseToState -> Gemm (action_in_proj) -> Expert_Layer x2 -> AdaRMSNorm_nogate
-> Linear (action_out_proj) -> Mul, Add (Euler step) -> x_next
```

A `VLM_Layer(hidden_in, position_ids, attn_mask)` opens into 17 ops:

```
RMSNorm -> MatMul q_proj, k_proj -> RoPE -> MatMul (Q.K^T) -> Softmax -> MatMul v_proj -> MatMul (P.V)
-> MatMul o_proj -> Add -> RMSNorm -> MatMul gate_proj, up_proj -> GELU -> Mul -> MatMul down_proj -> Add
```

An `Expert_Layer(hidden_in, adarms_cond, position_ids, kv_cache_layerN_key, attn_mask, kv_cache_layerN_value)`
opens into 21 ops:

```
AdaRMSNorm -> MatMul q_proj, k_proj -> RoPE -> Concat (K cache) -> MatMul (Q.K^T) -> Softmax -> MatMul v_proj
-> Concat (V cache) -> MatMul (P.V) -> MatMul o_proj -> Mul (gate) -> Add -> AdaRMSNorm -> MatMul gate_proj, up_proj -> GELU -> Mul
-> MatMul down_proj -> Mul (gate) -> Add
```

Top level of the SigLIP viewer graph (6 nodes): `Conv -> Gather (position table) -> Add -> SigLIP_Layer x2 ->
LayerNorm`. A `SigLIP_Layer` opens into 14 ops:

```
LayerNorm -> Gemm q_proj, k_proj -> MatMul (Q.K^T) -> Softmax -> Gemm v_proj -> MatMul (P.V) -> Gemm out_proj -> Add
-> LayerNorm -> Gemm fc1 -> GELU -> Gemm fc2 -> Add
```

## traced/

The same models op by op (fp32, eager attention), including the exporter's Cast / Reshape / Unsqueeze scaffolding.
`traced/export_summary.json` records the onnxruntime-vs-PyTorch difference of every output, and
`step_module_vs_sample_actions`: the exported step looped `num_steps` times equals the model's own
`sample_actions`, so the wrapper is the vanilla inference and not a re-implementation.

## Caveats

* The model is sliced to layers 0 and 1 of each stack, so its outputs are not the full model's. The graph
  structure and the weights of those layers are the real ones.
* The graphs are fp32. The deployed model is bf16 with fp32 norms, patch embedding, adaRMS dense layers and heads;
  onnxruntime has no bf16 CPU kernels for most of these ops.
