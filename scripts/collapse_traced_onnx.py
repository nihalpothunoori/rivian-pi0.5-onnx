"""Collapse a traced ONNX graph into architecture-level boxes without re-drawing anything.

``torch.onnx.export`` names every node after the PyTorch module it ran in
(``/vlm_prefill/layers.0/self_attn/q_proj/MatMul``). This pass groups the traced nodes by that
scope and wraps every group in an ONNX *local function*, so Netron shows one box per module
(``Linear``, ``RMSNorm``, ``MatMul_QKt``, ``Softmax``, ``ResidualAdd`` ...) and opening a box
shows the real traced ops inside it, with their shapes. Every op in the output is an op the
trace recorded; onnxruntime inlines the functions, so the collapsed file computes exactly what
the flat one computes (``--verify`` runs both and compares).

Ops PyTorch ran outside any submodule (Q.K^T, softmax, RoPE application, residual adds, mask
building) are split with anchors: each MatMul / Softmax / Gemm / Conv becomes its own box, the
connected pieces of loose ops around them become boxes named by what they contain, pure layout
glue (Cast / Reshape / Transpose / Unsqueeze) is folded into the box it feeds or comes from, and
constant-only subgraphs (shape vectors, ``full_like`` masks) are copied into the box that uses
them. Boxes with identical bodies share one function type (all ``Linear`` boxes are the same
``Linear``), which is what makes the top level read like a block diagram.
Box inputs list activations first and weights last; edges are named after the op that produces them
(``vlm_prefill/layers.0``, ``self_attn/q_proj``, ``:i`` for a box with several outputs) and a box's activation
inputs after what feeds them when every call site agrees. In the ``_noweights`` viewer file a box whose pruned
body is one or two plain arithmetic ops (Linear, ResidualAdd, Q.K^T, the Euler step) is unwrapped into those ops,
and the layer boxes are put in reading order: norm, q / k / v, RoPE, cache concat, Q.K^T, softmax, P.V, o_proj,
residual, norm, MLP, residual, with inputs ``hidden_in``, ``position_ids``, ``attn_mask``
(``--no-arrange`` keeps trace order). At the top level of the viewer file a bias linear (MatMul + Add) is one
``Gemm``, graph outputs that only expose an internal edge are not drawn, and nodes are listed stage by stage
(``--no-tidy`` keeps all of that as traced).

    .venv/bin/python scripts/collapse_traced_onnx.py outputs/onnx_float/traced/pi05_float_siglip_2layer.onnx \
        outputs/onnx_float/collapsed/pi05_float_siglip_2layer.onnx --strip-weights --verify
"""

from __future__ import annotations

import argparse
import collections
from dataclasses import dataclass
from dataclasses import field
import json
import logging
from pathlib import Path
import re
import time

LOGGER = logging.getLogger("collapse_traced_onnx")
DOMAIN = "pi05_trace"

# scopes whose boxes are hoisted into the parent (so transformer layers sit at the top level and a
# layer body is flat: norm, q/k/v, rope, QK^T, softmax, PV, o_proj, residual, norm, mlp ..., residual)
DEFAULT_INLINE = ("vlm_prefill", "expert_denoise", "vision_tower", "vision_model", "encoder", "self_attn", "mlp",
                  "image_projector", "embeddings", "prefix_embed", "suffix_embed")
# scopes that have sub-modules but are still drawn as one box (adaRMS norm owns a `dense` Linear)
LEAF_WITH_CHILDREN = re.compile(r"(layernorm|norm|language_embed|position_embedding|noise_to_state|euler)$")
ANCHOR_OPS = {"MatMul", "Gemm", "Softmax", "Conv", "LayerNormalization"}
GLUE_OPS = {"Cast", "Reshape", "Transpose", "Unsqueeze", "Squeeze", "Flatten", "Identity", "Expand"}

_LEAF_ROLES = [
    (re.compile(r"^((q|k|v|o|out|gate|up|down)_proj|fc[12]|linear(_\d+)?|action_(in|out)_proj|time_mlp_(in|out)|dense)$"), "Linear"),
    (re.compile(r"^(input_layernorm|post_attention_layernorm|norm)$"), "RMSNorm"),
    (re.compile(r"^(layer_norm\d|post_layernorm)$"), "LayerNorm"),
    (re.compile(r"^(act_fn|activation_fn)$"), "GELU"),
    (re.compile(r"^patch_embedding$"), "Conv2d"),
    (re.compile(r"^position_embedding$"), "PositionTable"),
    (re.compile(r"^language_embed$"), "Embedding"),
    (re.compile(r"^rotary_emb$"), "RoPETable"),
    (re.compile(r"^noise_to_state$"), "NoiseToState"),
    (re.compile(r"^euler$"), "EulerStep"),
]
_ROLE_DOCS = {
    "Linear": "nn.Linear as traced: weight transpose + MatMul (+ bias Add / Gemm).",
    "RMSNorm": "GemmaRMSNorm as traced: x*x -> mean -> +eps -> sqrt -> divide -> * (1 + weight), fp32 casts included.",
    "AdaRMSNorm_nogate": "the expert's final adaRMS norm: same as AdaRMSNorm but the gate branch is unused and was pruned by the exporter.",
    "AdaRMSNorm": "adaRMS GemmaRMSNorm as traced: RMS normalisation, then dense(adarms_cond) split into scale / shift / gate; "
                  "out = normed * (1 + scale) + shift; the gate output feeds the gated residual.",
    "LayerNorm": "nn.LayerNorm as traced (LayerNormalization op).",
    "GELU": "GELU tanh approximation as traced: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))).",
    "Conv2d": "SigLIP patch embedding conv (+ the pixel cast and the flatten to patch tokens).",
    "PositionTable": "learned position embedding table gathered by position index.",
    "Embedding": "token embedding gather.",
    "RoPETable": "rotary embedding cos/sin table from position_ids (inv_freq, outer product, cos, sin).",
    "NoiseToState": "x_t = noise at step 0, else x_t_in (Where on step_index == 0).",
    "EulerStep": "x_next = x_t + dt * v_t.",
    "MatMul_QKt": "attention scores: q @ k^T per head, as traced.",
    "MatMul_PV": "attention output: probs @ v per head (+ the value head split / repeat_kv and the merge of heads that feed o_proj).",
    "Softmax": "softmax over keys (+ the fp32 casts around it).",
    "RoPE_q": "split q into heads and apply the rotary embedding: x*cos + rotate_half(x)*sin.",
    "RoPE_k": "split k into heads, apply the rotary embedding, repeat the single KV head over the query heads "
              "(in the expert: first concat the prefix K cache).",
    "RoPE_qk": "split q and k into heads and apply the rotary embedding.",
    "ConcatKVCache": "concat the prefix V cache with the suffix values (+ repeat_kv and head layout).",
    "SliceSuffixTokens": "take the action-token rows of the expert output before the velocity head.",
    "IntResidualAdd": "int16 residual add as traced: both terms requantised to the common grid, added, dyadic requant.",
    "IntGatedResidualAdd": "int16 gated residual add (adaRMS gate) as traced.",
    "IntGELU": "int16 GELU as traced (65k-entry LUT gather + requant).",
    "IntGeGLUProduct": "gelu(gate) * up on int16 codes with dyadic requant, as traced.",
    "Requant": "integer requantisation as traced: divide by the scale ratio, round, clip to the target width.",
    "IntSoftmax": "integer softmax as traced: logit scale + mask, row max, hardware exp to 2^-16 weights, row sum, integer divide per element.",
    "IntRoPE": "integer rotary embedding as traced: cos/sin codes, x*cos + rotate_half(x)*sin, per-head dyadic requant.",
    "IntRoPE_q": "integer rotary embedding of q as traced: x*cos + rotate_half(x)*sin on int16 codes, then a per-head dyadic requant (8 heads).",
    "IntRoPE_k": "integer rotary embedding of the single KV head as traced, then dyadic requant onto the cache grid.",
    "IntAddPositionEmbedding": "patch codes + position codes on a common int16 grid, as traced.",
    "AdaRMSTimeTable": "adaRMS timestep conditioning gathered from the offline int16 table by step_index.",
    "ConcatTokens": "prefix tokens = [projected image tokens ; language embeddings] (sqrt(dim) folded into the int16 table).",
    "IntConcatKVCache": "concat the prefix K/V cache with the suffix K/V and requantise onto the cache grid.",
    "ScaleAndMask": "scores * scaling + additive attention mask.",
    "Scale": "scores * scaling.",
    "ResidualAdd": "residual stream add.",
    "GatedResidualAdd": "adaRMS gated residual: h + gate * y.",
    "GeGLUProduct": "gelu(gate_proj) * up_proj.",
    "SiLU": "x * sigmoid(x).",
    "TimestepSinusoid": "t = 1 - step/num_steps -> sinusoidal embedding [sin, cos](t * freqs).",
    "TimeMLP": "adaRMS timestep conditioning: sinusoid(t) -> time_mlp_in -> SiLU -> time_mlp_out -> SiLU = adarms_cond. Open to see the ops.",
    "RoPE": "rotary embedding of q and k (split into heads; MQA repeat of the single KV head; in the expert, concat with the prefix K cache). Open to see the ops.",
    "BuildPrefixMask": "prefix pad mask (image masks expanded over patches ++ lang mask), bidirectional block attention mask (make_att_2d_masks) as additive mask, position ids = cumsum(pad) - 1.",
    "BuildExpertMask": "expert rows attend every valid prefix token and their own block causally; additive mask over [prefix ; suffix] keys; position ids continue after the prefix.",
    "NoiseToEulerState": "noise -> integer Euler accumulator at step 0, pass-through after; x_t is its float view.",
    "IntEulerStep": "integer Euler update: velocity -> int16 on the flow-time bucket grid -> Q16.16 via dyadic multiplier -> exact accumulator subtract.",
    "BuildMasks": "pad mask + block attention mask (make_att_2d_masks) -> additive mask, as traced.",
    "PositionIds": "position ids = cumsum(pad mask) - 1.",
    "ScaleAndConcatTokens": "language embeddings * sqrt(hidden) and concat with the projected image tokens.",
    "AddPositionEmbedding": "patch embeddings + position embeddings.",
    "VLM_Layer": "PaliGemma decoder layer (prefill). Open the node type to see its ops.",
    "Expert_Layer": "action-expert decoder layer (one denoise step, adaRMS). Open the node type to see its ops.",
    "SigLIP_Layer": "SigLIP encoder layer. Open the node type to see its ops.",
}


# ----------------------------------------------------------------------------- graph model


@dataclass(eq=False)
class Group:
    role: str
    path: str                       # node name in the parent body, e.g. /vlm_prefill/layers.0/self_attn/q_proj
    nodes: set = field(default_factory=set)      # loose node indices directly in this body
    children: list = field(default_factory=list)  # nested Groups (function-call nodes in this body)
    fn_name: str = ""
    doc: str = ""
    module: bool = False            # True = a PyTorch module scope; False = a component / anchor of loose ops

    def all_nodes(self) -> set:
        out = set(self.nodes)
        for c in self.children:
            out |= c.all_nodes()
        return out


class Collapser:
    def __init__(self, model, inline: tuple[str, ...], src_path: Path | None = None, params: bool = True):
        import onnx

        self.onnx = onnx
        self.params = params
        self.model = model
        self.inline = set(inline)
        g = model.graph
        self.init_names = {t.name for t in g.initializer}
        self.graph_inputs = [i.name for i in g.input if i.name not in self.init_names]
        self.graph_outputs = [o.name for o in g.output]
        self.nodes = list(g.node)
        self.int_graph = any(t.data_type in (onnx.TensorProto.INT16, onnx.TensorProto.INT8, onnx.TensorProto.UINT16) for t in g.initializer)
        self._fold_identities()
        self.vinfo = self._infer_value_info()
        if src_path is not None:
            self._shapes_from_run(src_path)
        self._index()
        self._fold_noop_casts()
        self._mark_const_like()

    # -- preparation ---------------------------------------------------------------------------

    def _fold_identities(self) -> None:
        """Identity(initializer) nodes the exporter adds for shared parameters: point consumers at the source."""
        rename, keep = {}, []
        for n in self.nodes:
            if n.op_type == "Identity" and n.output[0] not in self.graph_outputs:
                rename[n.output[0]] = n.input[0]
            else:
                keep.append(n)
        for n in keep:
            for k, name in enumerate(n.input):
                while name in rename:
                    name = rename[name]
                n.input[k] = name
        self.nodes = keep
        LOGGER.info("folded %d Identity nodes", len(rename))

    def _fold_noop_casts(self) -> None:
        """Cast(to=X) of a tensor already of dtype X (the fp32 trace is full of them: .float() on fp32 tensors) computes
        nothing; point consumers at the source so identical modules trace to identical boxes."""
        rename, keep, out_rename = {}, [], {}

        def resolve(t):
            while t in rename:
                t = rename[t]
            return t

        for n in self.nodes:
            if n.op_type == "Cast":
                src_name = resolve(n.input[0])
                src = self.vinfo.get(src_name)
                to = next(a.i for a in n.attribute if a.name == "to")
                if src is not None and src.type.tensor_type.elem_type == to:
                    if n.output[0] not in self.graph_outputs:
                        rename[n.output[0]] = src_name
                        continue
                    if (src_name in self.producer and src_name not in self.graph_outputs and src_name not in out_rename
                            and len(self.consumers[src_name]) == 1 and src_name == n.input[0]):
                        out_rename[src_name] = n.output[0]   # producer takes over the graph-output name
                        continue
            keep.append(n)
        for n in keep:
            for k, name in enumerate(n.input):
                while name in rename:
                    name = rename[name]
                n.input[k] = name
            for k, name in enumerate(n.output):
                if name in out_rename:
                    n.output[k] = out_rename[name]
                    self.vinfo_alias(name, out_rename[name])
        self.nodes = keep
        self._index()
        LOGGER.info("folded %d no-op Cast nodes", len(rename) + len(out_rename))

    def _shapes_from_run(self, src_path: Path) -> None:
        """Static shape inference leaves dims unknown behind Expand/Where/CumSum; run the flat model once in
        onnxruntime with every intermediate tensor as an output and take the concrete shapes and dtypes."""
        import numpy as np
        import onnxruntime as ort

        onnx = self.onnx
        m = onnx.ModelProto()
        m.CopyFrom(self.model)
        del m.graph.node[:]
        m.graph.node.extend(self.nodes)
        have = {o.name for o in m.graph.output}
        bad = {onnx.TensorProto.BFLOAT16, onnx.TensorProto.FLOAT16, onnx.TensorProto.UNDEFINED}
        for n in self.nodes:
            for o in n.output:
                v = self.vinfo.get(o)
                if o and o not in have and v is not None and v.type.tensor_type.elem_type not in bad:
                    m.graph.output.append(onnx.ValueInfoProto(name=o))
                    have.add(o)
        tmp = src_path.with_name("_tmp_shapes_" + src_path.name)   # same dir, so external data resolves
        onnx.save_model(m, str(tmp))
        try:
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            sess = ort.InferenceSession(str(tmp), so, providers=["CPUExecutionProvider"])
            outs = sess.run(None, make_feeds(self.model))
        finally:
            tmp.unlink(missing_ok=True)
        np2onnx = {np.dtype("float32"): 1, np.dtype("float64"): 11, np.dtype("int64"): 7, np.dtype("int32"): 6, np.dtype("bool"): 9,
                   np.dtype("int16"): 5, np.dtype("uint16"): 4, np.dtype("int8"): 3, np.dtype("uint8"): 2}
        n_set = 0
        for o, arr in zip(m.graph.output, outs, strict=True):
            et = np2onnx.get(arr.dtype)
            if et is None:
                continue
            self.vinfo[o.name] = onnx.helper.make_tensor_value_info(o.name, et, list(arr.shape))
            n_set += 1
        LOGGER.info("concrete shapes for %d tensors from an onnxruntime run of the flat model", n_set)

    def _infer_value_info(self) -> dict:
        onnx = self.onnx
        m = onnx.ModelProto()
        m.CopyFrom(self.model)
        del m.graph.node[:]
        m.graph.node.extend(self.nodes)
        try:
            inf = onnx.shape_inference.infer_shapes(m, strict_mode=False)
            vi = {v.name: v for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
        except Exception as e:
            LOGGER.warning("shape inference failed (%s); edges will carry no shapes", e)
            vi = {v.name: v for v in list(m.graph.input) + list(m.graph.output)}
        for t in self.model.graph.initializer:
            vi[t.name] = onnx.helper.make_tensor_value_info(t.name, t.data_type, list(t.dims))
        return vi

    def _index(self) -> None:
        self.producer = {}
        self.consumers = collections.defaultdict(list)
        for i, n in enumerate(self.nodes):
            for o in n.output:
                self.producer[o] = i
            for t in n.input:
                if t:
                    self.consumers[t].append(i)
        self.scope = []
        for n in self.nodes:
            parts = n.name.strip("/").split("/")[:-1]
            while parts and re.match(r"^[A-Z]\w*$", parts[-1]):   # op-named pseudo scope (Clip_3, ReduceMax): not a module
                parts.pop()
            self.scope.append(tuple(parts))

    def _mark_const_like(self) -> None:
        """kind[i]: 'const' = depends only on constants (shape vectors, full_like masks, Shape ops);
        'glue' = layout op (Cast/Reshape/Transpose/Unsqueeze/...); 'sem' = everything else (the real math)."""
        self.kind = ["sem"] * len(self.nodes)
        for i, n in enumerate(self.nodes):
            if n.op_type in ("Constant", "Shape") or (n.input and all(t in self.producer and self.kind[self.producer[t]] == "const" for t in n.input if t)):
                self.kind[i] = "const"
            elif n.op_type in GLUE_OPS:
                self.kind[i] = "glue"
        # a node whose every consumer is constant-only (x.shape read off a live tensor) only feeds shape math:
        # treat it as constant-only as well, so it travels with the shape vector instead of being a box
        changed = True
        while changed:
            changed = False
            for i in range(len(self.nodes) - 1, -1, -1):
                if self.kind[i] == "const":
                    continue
                cons = [c for o in self.nodes[i].output for c in self.consumers.get(o, [])]
                if cons and all(self.kind[c] == "const" for c in cons) and not any(o in self.graph_outputs for o in self.nodes[i].output):
                    self.kind[i] = "const"
                    changed = True
        self.const_like = [k == "const" for k in self.kind]
        c = collections.Counter(self.kind)
        LOGGER.info("%d nodes: %d semantic, %d layout glue, %d constant-only", len(self.nodes), c["sem"], c["glue"], c["const"])

    # -- grouping ------------------------------------------------------------------------------

    def build_tree(self) -> list[Group]:
        tree: dict[tuple, dict] = collections.defaultdict(lambda: {"loose": [], "children": set()})
        for i, s in enumerate(self.scope):
            if self.kind[i] != "sem":
                continue
            tree[s]["loose"].append(i)
            for d in range(len(s)):
                tree[s[:d]]["children"].add(s[: d + 1])
        self.tree = tree
        top = self._build(())
        self._attach(top)
        return self._topo(top, raw=True)

    def _build(self, s: tuple) -> list[Group]:
        info = self.tree[s]
        path = "/" + "/".join(s)
        leaf = not info["children"] or (bool(s) and LEAF_WITH_CHILDREN.search(s[-1]) is not None)
        if leaf:
            nodes = {i for i, sc in enumerate(self.scope) if sc[: len(s)] == s and self.kind[i] == "sem"}
            return [Group(self._leaf_role(s, nodes), path, nodes, module=True)]
        children: list[Group] = []
        for cs in sorted(info["children"], key=lambda c: min((i for i, sc in enumerate(self.scope) if sc[: len(c)] == c), default=0)):
            children.extend(self._build(cs))
        groups = self._group_loose(s, info["loose"], children)
        if not s or s[-1] in self.inline:
            return groups
        # a loose component that uses nothing computed in this module and is also consumed outside it (the cos/sin
        # requant the trace shares between layer 0 and layer 1) belongs to the parent, not to this box
        inside = set()
        for g in groups:
            inside |= g.all_nodes()
        hoisted, kept = [], []
        for g in groups:
            own = g.all_nodes()
            others = inside - own
            uses_inside = any(self.producer.get(t) in others for i in own for t in self._sem_inputs(i))
            used_outside = any(c not in inside for i in own for c in self._sem_consumers(i))
            if not g.module and not uses_inside and used_outside:
                hoisted.append(g)
            else:
                kept.append(g)
        if hoisted:
            LOGGER.info("hoisting %s out of %s", [h.path.split("/")[-1] for h in hoisted], path)
        return [*hoisted, Group(self._container_role(s), path, set(), kept, module=True)]

    def _group_loose(self, s: tuple, loose: list[int], children: list[Group]) -> list[Group]:
        """Anchors (MatMul/Softmax/Gemm/Conv) become their own box; the other semantic loose ops are grouped
        into weakly connected components, where two ops are connected if a tensor flows from one to the other
        directly or through same-scope glue, and every tensor on that path stays inside this loose set
        (a tensor that also feeds a sub-module box, like the residual stream, is a boundary)."""
        path = "/" + "/".join(s)
        anchors = [i for i in loose if self.nodes[i].op_type in ANCHOR_OPS or self._is_cache_concat(s, i)]
        rest = [i for i in loose if i not in anchors]
        rest_set = set(rest)
        parent = {i: i for i in rest}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def reach(a: int, t: str, seen: set) -> None:
            if t in self.graph_outputs:
                return
            cons = self.consumers.get(t, [])
            if not all(c in rest_set or (self.kind[c] == "glue" and self.scope[c] == s) for c in cons):
                return
            for c in cons:
                if c in rest_set:
                    parent[find(a)] = find(c)
                elif c not in seen:
                    seen.add(c)
                    for o in self.nodes[c].output:
                        reach(a, o, seen)

        for a in rest:
            for o in self.nodes[a].output:
                reach(a, o, set())
        comps = collections.defaultdict(list)
        for i in rest:
            comps[find(i)].append(i)

        groups: list[Group] = list(children)
        n_matmul = 0
        for i in anchors:
            op = self.nodes[i].op_type
            if op == "MatMul" and s and s[-1] == "self_attn":
                role = "MatMul_QKt" if n_matmul == 0 else "MatMul_PV"
                n_matmul += 1
            else:
                role = {"Gemm": "Linear", "Conv": "Conv2d", "LayerNormalization": "LayerNorm", "Concat": "ConcatKVCache"}.get(op, op)
            groups.append(Group(role, self._unique_path(path, role, groups), {i}))
        comp_groups = []
        for members in sorted(comps.values(), key=min):
            members = sorted(members)
            role = self._component_role(s, members)
            comp_groups.append(Group(role, self._unique_path(path, role, groups + comp_groups), set(members)))
        groups.extend(comp_groups)
        groups = self._vocabulary(s, path, groups)
        try:
            return self._topo(groups)
        except RuntimeError as e:
            LOGGER.warning("%s; splitting that scope's loose components into single ops", e)
            for g in comp_groups:
                if g in groups:
                    groups.remove(g)
                    for i in sorted(g.nodes):
                        groups.append(Group(self.nodes[i].op_type, f"{path}/{self.nodes[i].name.split('/')[-1]}", {i}))
            return self._topo(groups)

    def _is_cache_concat(self, s: tuple, i: int) -> bool:
        """A Concat in self_attn that joins a tensor from outside this layer (the prefix K / V cache)."""
        if self.int_graph or self.nodes[i].op_type != "Concat" or not s or s[-1] != "self_attn":
            return False
        layer = s[:-1]
        return any(self.producer.get(t) is not None and self.scope[self.producer[t]][: len(layer)] != layer for t in self._sem_inputs(i))

    # roles whose box is folded into a neighbour so the picture reads like the architecture diagram:
    # a requant belongs to the op that consumes (or produced) it, the post-softmax scale to P.V, the suffix slice
    # to the velocity head, the logit scale + mask to the softmax
    ABSORB = {"Requant", "Scale", "SliceSuffixTokens", "ScaleAndMask"}

    def _vocabulary(self, s: tuple, path: str, groups: list[Group]) -> list[Group]:
        """Reshape the boxes of one scope into the hand-drawn vocabulary: one RoPE box for q and k, one mask box
        (pad + attention masks + position ids), the time MLP as one box, requants folded into their consumers."""
        last = s[-1] if s else ""

        def merge(members: list[Group], role: str) -> Group:
            g = Group(role, self._unique_path(path, role, [x for x in groups if x not in members]), set())
            for m in members:
                g.nodes |= m.nodes
                g.children.extend(m.children)
                groups.remove(m)
            groups.append(g)
            return g

        rope = [g for g in groups if re.match(r"(Int)?RoPE_(q|k|qk)$", g.role)]
        if len(rope) > 1:
            merge(rope, "RoPE")
        masks = [g for g in groups if g.role in ("BuildMasks", "PositionIds")]
        if masks:
            merge(masks, "BuildPrefixMask" if last in ("prefix_embed",) else "BuildExpertMask" if not s else "BuildMasks")
        if last == "suffix_embed":
            tm = [g for g in groups if g.role in ("TimestepSinusoid", "SiLU") or "time_mlp" in g.path]
            if len(tm) > 1:
                box = Group("TimeMLP", f"{path}/TimeMLP", set(), tm, module=True)
                for g in tm:
                    groups.remove(g)
                groups.append(box)
        for g in groups:
            if g.role in ("AddPositionEmbedding", "IntAddPositionEmbedding"):
                g.role = "ResidualAdd"
        # fold absorbable boxes into a neighbour
        changed = True
        while changed:
            changed = False
            owner = {}
            for g in groups:
                for i in g.all_nodes():
                    owner[i] = g
            for g in list(groups):
                if g.role not in self.ABSORB or g.children:
                    continue
                ups, downs, outside = [], [], False
                for i in g.all_nodes():
                    for t in self._sem_inputs(i):
                        p = self.producer.get(t)
                        if p in owner and owner[p] is not g and owner[p] not in ups:
                            ups.append(owner[p])
                    for c in self._sem_consumers(i):
                        if c in owner:
                            if owner[c] is not g and owner[c] not in downs:
                                downs.append(owner[c])
                        else:
                            outside = True   # consumed by another layer / a graph output: keep it where it is
                if outside:
                    downs = []
                target = None
                for cands, want_module in ((downs, False), (ups, False), (downs, True), (ups, True)):
                    cs = [c for c in cands if c.module == want_module]
                    if len(cs) == 1:
                        target = cs[0]
                        break
                if target is None:
                    continue
                target.nodes |= g.nodes
                groups.remove(g)
                changed = True
                break
        return groups

    @staticmethod
    def _unique_path(path: str, role: str, taken: list[Group]) -> str:
        names = {g.path for g in taken}
        cand, k = f"{path.rstrip('/')}/{role}", 2
        while cand in names:
            cand = f"{path.rstrip('/')}/{role}_{k}"
            k += 1
        return cand

    def _topo(self, groups: list[Group], raw: bool = False) -> list[Group]:
        prod = {}
        for g in groups:
            for i in g.all_nodes():
                for o in self.nodes[i].output:
                    prod[o] = g
        deps = {id(g): set() for g in groups}
        for g in groups:
            for i in g.all_nodes():
                for t in (self.nodes[i].input if raw else self._sem_inputs(i)):
                    src = prod.get(t)
                    if src is not None and src is not g:
                        deps[id(g)].add(id(src))
        order, done = [], set()
        pending = sorted(groups, key=lambda g: min(g.all_nodes()))
        while pending:
            for g in pending:
                if deps[id(g)] <= done:
                    order.append(g)
                    done.add(id(g))
                    pending.remove(g)
                    break
            else:
                raise RuntimeError("cycle between groups: " + ", ".join(g.path for g in pending))
        return order

    def _sem_inputs(self, i: int) -> list[str]:
        """Input tensors of node i traced back through glue/const nodes to the semantic producers."""
        out, stack, seen = [], list(self.nodes[i].input), set()
        while stack:
            t = stack.pop()
            if not t or t in seen:
                continue
            seen.add(t)
            p = self.producer.get(t)
            if p is None or self.kind[p] == "sem":
                out.append(t)
            else:
                stack.extend(self.nodes[p].input)
        return out

    def _sem_consumers(self, i: int) -> list[int]:
        """Semantic consumers of node i's outputs, looking through glue/const nodes; -1 stands for a graph output."""
        out, stack, seen = [], list(self.nodes[i].output), set()
        while stack:
            t = stack.pop()
            if t in seen:
                continue
            seen.add(t)
            if t in self.graph_outputs:
                out.append(-1)
            for c in self.consumers.get(t, []):
                if self.kind[c] == "sem":
                    out.append(c)
                else:
                    stack.extend(self.nodes[c].output)
        return out

    def _attach(self, top: list[Group]) -> None:
        """Hand every glue op to the box it belongs with, then copy every constant-only op into the box(es) using it.

        Glue whose producer is in its own module scope stays with that producer's box (a norm's trailing Cast, the
        merge of heads after P.V); glue that re-lays-out another module's output (the head split of q_proj's output,
        the pixel Cast) goes to the box that consumes it. Constants are cloned so no shape vector crosses a box edge."""
        owner: dict[int, Group] = {}
        for g in top:
            self._collect_owner(g, owner)
        glue = [i for i in range(len(self.nodes)) if self.kind[i] == "glue"]
        # phase A, forward: same-scope producer already owned
        for i in glue:
            p = next((self.producer[t] for t in self.nodes[i].input if t in self.producer and self.kind[self.producer[t]] != "const"), None)
            if p is not None and self.scope[p] == self.scope[i] and p in owner:
                owner[i] = owner[p]
                owner[p].nodes.add(i)
        # phase B, backward: downstream consumer's box (same scope preferred), else upstream, else a box of its own
        for i in reversed(glue):
            if i in owner:
                continue
            cons = [c for o in self.nodes[i].output for c in self.consumers.get(o, []) if c in owner]
            cands = list(dict.fromkeys(owner[c] for c in cons))
            same = [owner[c] for c in cons if self.scope[c] == self.scope[i]]
            target = (same or cands or [None])[0]
            if target is not None and len(cands) > 1 and not any(o in self.graph_outputs for o in self.nodes[i].output):
                for k, g in enumerate([c for c in cands if c is not target], 1):
                    self._clone_into(i, g, k, owner)
            if target is None:
                p = next((self.producer[t] for t in self.nodes[i].input if t in self.producer and self.producer[t] in owner), None)
                target = owner[p] if p is not None else None
            if target is None:
                target = Group(self.nodes[i].op_type, self.nodes[i].name, set())
                top.append(target)
            owner[i] = target
            target.nodes.add(i)
        # constants, backward so a constant's consumers (possibly constants themselves) are already placed
        for i in sorted((j for j in range(len(self.nodes)) if self.kind[j] == "const"), reverse=True):
            n = self.nodes[i]
            targets = []
            for o in n.output:
                for c in self.consumers.get(o, []):
                    g = owner.get(c)
                    if g is not None and g not in targets:
                        targets.append(g)
            if not targets:
                continue
            owner[i] = targets[0]
            targets[0].nodes.add(i)
            for k, g in enumerate(targets[1:], 1):
                self._clone_into(i, g, k, owner)
        self._index()

    def _clone_into(self, i: int, g: Group, k: int, owner: dict) -> None:
        """Copy node i into box g (renamed outputs), rewiring g's consumers of i's outputs to the copy."""
        n = self.nodes[i]
        clone = self.onnx.NodeProto()
        clone.CopyFrom(n)
        clone.name = f"{n.name}__{k}"
        rename = {}
        for oi, o in enumerate(clone.output):
            rename[o] = f"{o}__{k}"
            clone.output[oi] = rename[o]
            self.vinfo_alias(o, rename[o])
        for c in g.all_nodes():
            cn = self.nodes[c]
            for ii, t in enumerate(cn.input):
                if t in rename:
                    cn.input[ii] = rename[t]
        idx = len(self.nodes)
        self.nodes.append(clone)
        self.kind.append(self.kind[i])
        self.const_like.append(self.const_like[i])
        self.scope.append(self.scope[i])
        for t in clone.input:
            if t:
                self.consumers[t].append(idx)
        g.nodes.add(idx)
        owner[idx] = g

    def vinfo_alias(self, src: str, dst: str) -> None:
        v = self.vinfo.get(src)
        if v is not None:
            nv = self.onnx.ValueInfoProto()
            nv.CopyFrom(v)
            nv.name = dst
            self.vinfo[dst] = nv

    def _collect_owner(self, g: Group, owner: dict) -> None:
        for i in g.nodes:
            owner[i] = g
        for c in g.children:
            self._collect_owner(c, owner)

    def _upstream_module(self, i: int) -> str:
        """Last scope token of the first semantic producer reached through glue (which projection feeds this op)."""
        stack, seen = list(self.nodes[i].input), set()
        while stack:
            t = stack.pop(0)
            p = self.producer.get(t)
            if p is None or p in seen or self.kind[p] == "const":
                continue
            seen.add(p)
            if self.kind[p] == "sem":
                return self.scope[p][-1] if self.scope[p] else ""
            stack.extend(self.nodes[p].input)
        return ""

    # -- roles -----------------------------------------------------------------------------------

    def _leaf_role(self, s: tuple, nodes: set) -> str:
        last = s[-1] if s else ""
        for rx, role in _LEAF_ROLES:
            if rx.match(last):
                if role == "RMSNorm" and any("dense" in self.scope[i] for i in nodes):
                    return "AdaRMSNorm"
                return role
        return self._camel(last) or "Glue"

    def _container_role(self, s: tuple) -> str:
        last = s[-1]
        if re.match(r"layers\.\d+$", last):
            stack = "/".join(s)
            if "vlm_prefill" in stack:
                return "VLM_Layer"
            if "expert_denoise" in stack:
                return "Expert_Layer"
            if "vision" in stack:
                return "SigLIP_Layer"
            return "Layer"
        return self._camel(last)

    def _component_role(self, s: tuple, members: list[int]) -> str:
        ops = [self.nodes[i].op_type for i in members]
        opset = set(ops)
        last = s[-1] if s else ""
        integer = {"Round", "ScatterND", "BitwiseAnd", "Mod", "Xor"} & opset or ("Div" in opset and "Clip" in opset)
        if re.match(r"layers\.\d+$", last) and opset <= {"Add", "Mul"}:
            return "GatedResidualAdd" if "Mul" in opset else "ResidualAdd"
        if re.match(r"layers\.\d+$", last) and integer and "Add" in opset:
            return "IntGatedResidualAdd" if "expert_denoise" in s else "IntResidualAdd"
        if last == "mlp" and opset == {"Mul"}:
            return "GeGLUProduct"
        if last == "mlp" and integer:
            return "IntGELU" if "Gather" in opset else "IntGeGLUProduct" if "Mul" in opset else "Requant"
        if last == "suffix_embed" and "Gather" in opset:
            return "AdaRMSTimeTable"
        if last == "prefix_embed" and opset == {"Concat"}:
            return "ConcatTokens"
        if last == "self_attn" and "Concat" in opset and integer and "Neg" not in opset:
            return "IntConcatKVCache"
        if "Exp" in opset:
            return "IntSoftmax"
        if last == "embeddings" and integer and "Add" in opset:
            return "IntAddPositionEmbedding"
        if last == "self_attn":
            if "Neg" in opset and integer:
                src = {self._upstream_module(i) for i in members}
                return "IntRoPE_k" if "k_proj" in src and "q_proj" not in src else "IntRoPE_q" if "q_proj" in src and "k_proj" not in src else "IntRoPE"
            if integer and opset <= {"Cast", "Div", "Round", "Clip", "Mul", "Where", "Greater", "Less", "Expand", "Reshape", "Unsqueeze", "Transpose"}:
                return "Requant"
            if "Neg" in opset:
                src = {self._upstream_module(i) for i in members}
                return "RoPE_k" if "k_proj" in src and "q_proj" not in src else "RoPE_q" if "q_proj" in src and "k_proj" not in src else "RoPE_qk"
            if opset == {"Concat"}:
                return "ConcatKVCache"
            if "Add" in opset and "Mul" in opset:
                return "ScaleAndMask"
            if opset == {"Mul"}:
                return "Scale"
        if last == "embeddings" and opset == {"Add"}:
            return "AddPositionEmbedding"
        if not s and opset == {"Slice"}:
            return "SliceSuffixTokens"
        if {"Sigmoid", "Mul"} <= opset and len(members) == 2:
            return "SiLU"
        if "Sin" in opset or "Cos" in opset:
            return "TimestepSinusoid"
        if "Tanh" in opset:
            return "GELU"
        if "LessOrEqual" in opset or ("And" in opset and not integer) or ("Where" in opset and "Concat" in opset and not integer):
            return "BuildMasks"
        if "CumSum" in opset or "ReduceSum" in opset:
            return "PositionIds"
        if last == "prefix_embed" and {"Mul", "Concat"} <= opset:
            return "ScaleAndConcatTokens"
        core = [op for op in dict.fromkeys(ops) if op not in GLUE_OPS] or list(dict.fromkeys(ops))
        return "_".join(core[:3])

    @staticmethod
    def _camel(token: str) -> str:
        return "".join(p[:1].upper() + p[1:] for p in re.split(r"[._]+", token) if p)

    # -- emission ---------------------------------------------------------------------------------

    def emit(self) -> onnx.ModelProto:  # noqa: F821
        onnx = self.onnx
        top = self.build_tree()
        self.functions: dict[str, object] = {}     # fn_name -> FunctionProto
        self._sigs: dict[str, list[tuple]] = collections.defaultdict(list)  # role -> [(signature, fn_name)]
        self.census = collections.Counter()
        top_nodes = []
        for g in top:
            top_nodes.append(self._emit_group(g))
        produced = {o for n in top_nodes for o in n.output}
        missing = [o for o in self.graph_outputs if o not in produced]
        if missing:
            raise RuntimeError(f"graph outputs not produced by any box: {missing}")
        self._name_edges(top_nodes)
        self._name_formal_inputs(top_nodes)
        used = set()
        for n in top_nodes:
            used.update(n.input)
        inits = [t for t in self.model.graph.initializer if t.name in used]
        edges = {t for n in top_nodes for t in list(n.input) + list(n.output)} - set(self.graph_inputs) - set(self.graph_outputs) - {t.name for t in inits}
        vinfo = [self.vinfo[t] for t in sorted(edges) if t in self.vinfo]
        graph = onnx.helper.make_graph(top_nodes, self.model.graph.name + "_collapsed",
                                       [i for i in self.model.graph.input if i.name in self.graph_inputs],
                                       list(self.model.graph.output), initializer=inits, value_info=vinfo,
                                       doc_string=self.model.graph.doc_string)
        opsets = list(self.model.opset_import) + [onnx.helper.make_opsetid(DOMAIN, 1)]
        out = onnx.helper.make_model(graph, producer_name="scripts/collapse_traced_onnx.py (grouped torch.onnx.export trace)",
                                     opset_imports=opsets, functions=list(self.functions.values()))
        out.ir_version = 10
        for p in self.model.metadata_props:
            out.metadata_props.append(p)
        LOGGER.info("top level: %d boxes; %d function types; %d ops inside functions",
                    len(top_nodes), len(self.functions), sum(len(f.node) for f in self.functions.values()))
        return out

    def _io_of(self, g: Group) -> tuple[list[str], list[str]]:
        inside = g.all_nodes()
        produced = {o for i in inside for o in self.nodes[i].output}
        ins, outs = [], []
        for i in sorted(inside):
            for t in self.nodes[i].input:
                if t and t not in produced and t not in ins:
                    ins.append(t)
        for i in sorted(inside):
            for o in self.nodes[i].output:
                if o in self.graph_outputs or any(c not in inside for c in self.consumers.get(o, [])):
                    if o not in outs:
                        outs.append(o)
        return ins, outs

    def _formal(self, t: str, taken: set) -> str:
        if t in self.init_names:
            m = re.search(r"layers\.\d+\.(.*)$", t)
            name = m.group(1) if m else ".".join(t.split(".")[-2:])
        else:
            name = "/".join(t.strip("/").split("/")[-2:])
        name = re.sub(r"[^A-Za-z0-9_./]", "_", name)
        base, k = name, 2
        while name in taken:
            name = f"{base}_{k}"
            k += 1
        taken.add(name)
        return name

    def _emit_group(self, g: Group):
        """Return the function-call NodeProto for g (emitting g's function type if new)."""
        onnx = self.onnx
        child_nodes = [self._emit_group(c) for c in g.children]
        ins, outs = self._io_of(g)
        # body items in a structural order (depth-first from the outputs, inputs visited in order), so two
        # bodies with the same wiring get the same node order whatever the trace numbering was
        items = [("n", i) for i in g.nodes] + [("c", k) for k in range(len(child_nodes))]
        node_of = lambda it: self.nodes[it[1]] if it[0] == "n" else child_nodes[it[1]]  # noqa: E731
        item_out = {o: it for it in items for o in node_of(it).output}
        order, done = [], set()

        def visit(it, stack=()):
            if it in done:
                return
            if it in stack:
                raise RuntimeError(f"cycle inside {g.path} at {node_of(it).name}")
            for t in node_of(it).input:
                src = item_out.get(t)
                if src is not None:
                    visit(src, stack + (it,))
            done.add(it)
            order.append(it)

        for t in outs:
            if t in item_out:
                visit(item_out[t])
        for it in sorted(items, key=lambda it: min(g.children[it[1]].all_nodes()) if it[0] == "c" else it[1]):
            visit(it)
        body = [(self.nodes[x] if kind == "n" else child_nodes[x]) for kind, x in order]
        # formal input / output order follows the structural body order, not trace numbering
        in_set, out_set, ins, outs = set(ins), set(outs), [], []
        for node in body:
            for t in node.input:
                if t in in_set and t not in ins:
                    ins.append(t)
            for o in node.output:
                if o in out_set and o not in outs:
                    outs.append(o)
        ins = [t for t in ins if t not in self.init_names] + [t for t in ins if t in self.init_names]
        # per-instance parameters: scalar Constants of this body (quantisation scales, shifts, clip bounds, axes) and
        # the parameters of nested boxes become *attributes* of this box's function, supplied at the call site.
        # Two boxes with the same wiring but different scales then share one function type, Netron lists the
        # values in the node's attributes, and onnxruntime substitutes them when it inlines the function.
        params: list[tuple[str, object]] = []      # (attribute name, TensorProto)
        param_ref: dict[tuple[int, str], str] = {}  # (id(body node), attribute name) -> parameter name
        taken_p: set = set()
        consumer_of = {}
        for pos, node in enumerate(body):
            for k, t in enumerate(node.input):
                consumer_of.setdefault(t, (node, k, pos))

        def pname(base):
            base = re.sub(r"[^A-Za-z0-9_.@]", "_", base)
            cand, k = base, 2
            while cand in taken_p:
                cand = f"{base}_{k}"
                k += 1
            taken_p.add(cand)
            return cand

        if self.params:   # names are structural (op + position in the body), so identical bodies get identical names
            for pos, node in enumerate(body):
                if node.domain == DOMAIN:
                    for a in node.attribute:
                        if a.type == onnx.AttributeProto.TENSOR:
                            name = pname(f"{node.op_type}@{pos}.{a.name}")
                            params.append((name, a.t))
                            param_ref[(id(node), a.name)] = name
                elif node.op_type == "Constant" and node.attribute and node.attribute[0].name == "value":
                    t = node.attribute[0].t
                    numel = 1
                    for d in t.dims:
                        numel *= d
                    if numel <= 1 and node.output[0] in consumer_of:
                        cn, slot, cpos = consumer_of[node.output[0]]
                        name = pname(f"{cn.op_type}@{cpos}.in{slot}")
                        params.append((name, t))
                        param_ref[(id(node), "value")] = name
        # signature for sharing function types (parameter values excluded, parameter names included)
        tindex = {t: ("in", k) for k, t in enumerate(ins)}
        sig = []
        for node in body:
            attrs = tuple(sorted((a.name, b"PARAM:" + param_ref[(id(node), a.name)].encode()) if (id(node), a.name) in param_ref
                                 else (a.name, self._attr_key(a)) for a in node.attribute))
            refs = tuple(tindex.get(t, ("x",)) for t in node.input)
            for o in node.output:
                tindex[o] = ("t", len(tindex))
            sig.append((node.op_type, node.domain, attrs, refs, len(node.output)))
        sig.append(tuple(tindex[o] for o in outs))
        sig = tuple(sig)
        fn_name = None
        for s, name in self._sigs[g.role]:
            if s == sig:
                fn_name = name
                break
        if fn_name is None:
            ops = {n.op_type for n in body}
            variant = g.role
            if g.role == "Linear":
                variant = "Linear_gemm" if "Gemm" in ops else "Linear_bias" if "Add" in ops else "Linear"
            elif g.role == "AdaRMSNorm" and len(outs) == 1 and g.path.endswith("/norm"):
                variant = "AdaRMSNorm_nogate"
            if self.int_graph:   # the int16 graph's vocabulary: IntLinear, IntRMSNorm, IntSoftmax, IntEulerStep ...
                base = variant[3:] if variant.startswith("Int") else variant
                if base.split("_")[0] in self.INT_PREFIX:
                    variant = "Int" + base
                variant = {"NoiseToState": "NoiseToEulerState"}.get(variant, variant)
            taken = {name for v in self._sigs.values() for _, name in v}
            fn_name, k = variant, 2
            while fn_name in taken:
                fn_name = f"{variant}_{k}"
                k += 1
            self._sigs[g.role].append((sig, fn_name))
            self.functions[fn_name] = self._make_function(fn_name, g, body, ins, outs, param_ref, [n for n, _ in params])
        g.fn_name = fn_name
        census = collections.Counter(n.op_type for n in body if n.op_type != "Constant")
        base = fn_name[3:] if fn_name.startswith("Int") and fn_name not in _ROLE_DOCS else fn_name
        doc = (_ROLE_DOCS.get(fn_name) or _ROLE_DOCS.get(base) or _ROLE_DOCS.get(g.role) or _ROLE_DOCS.get(re.sub(r"_\d+$", "", base), "")) + f" [{sum(census.values())} ops: " + ", ".join(f"{k} x{v}" for k, v in census.most_common()) + "]"
        if params:
            doc += f" {len(params)} scalar parameters (scales / shifts / bounds) in the attributes."
        self.census[fn_name] += 1
        call = onnx.helper.make_node(fn_name, ins, outs, name=g.path, domain=DOMAIN, doc_string=doc.strip())
        for name, t in params:
            a = call.attribute.add()
            a.name = name
            a.type = onnx.AttributeProto.TENSOR
            a.t.CopyFrom(t)
            a.t.name = ""
        return call

    INT_PREFIX = {"Linear", "RMSNorm", "AdaRMSNorm", "LayerNorm", "MatMul", "Softmax", "GELU", "GeGLUProduct", "ResidualAdd",
                  "GatedResidualAdd", "Embedding", "PositionTable", "Conv2d", "RoPE", "ConcatKVCache", "EulerStep", "Requant"}

    @staticmethod
    def _attr_key(a) -> bytes:
        if a.type == 4:  # TENSOR: ignore the embedded tensor name, which differs per trace site
            t = a.t
            payload = t.raw_data or b"".join(bytes(str(list(f)), "ascii") for f in (t.float_data, t.int32_data, t.int64_data, t.double_data))
            return bytes(f"{list(t.dims)}|{t.data_type}|", "ascii") + payload
        return a.SerializeToString()

    def _make_function(self, fn_name: str, g: Group, body, ins: list[str], outs: list[str], param_ref: dict, pnames: list[str]):
        onnx = self.onnx
        base = g.path.strip("/")
        bases = [b for b in (base, base.rpartition("/")[0]) if b]
        taken: set = set()

        def rel(name: str) -> str:
            name = name.strip("/")
            for b in bases:
                if name.startswith(b + "/"):
                    return name[len(b) + 1:]
            return name

        def uniq(name: str) -> str:
            cand, k = name, 2
            while cand in taken:
                cand = f"{name}_{k}"
                k += 1
            taken.add(cand)
            return cand

        rename = {t: self._formal(t, taken) if t in self.init_names else uniq("x") for t in ins}
        for n in body:
            multi = sum(1 for o in n.output if o) > 1
            for i, o in enumerate(n.output):
                if o and o not in rename:
                    rename[o] = uniq(rel(n.name) + (f":{i}" if multi else ""))
        nodes = []
        for n in body:
            c = onnx.NodeProto()
            c.CopyFrom(n)
            c.name = rel(n.name)
            for k, t in enumerate(c.input):
                c.input[k] = rename.get(t, t)
            for k, t in enumerate(c.output):
                c.output[k] = rename.get(t, t)
            for a in c.attribute:
                ref = param_ref.get((id(n), a.name))
                if ref is not None:   # value supplied by the caller's attribute of that name
                    a.ref_attr_name = ref
                    a.ClearField("t")
            nodes.append(c)
        opsets = list(self.model.opset_import) + [onnx.helper.make_opsetid(DOMAIN, 1)]
        fn = onnx.helper.make_function(DOMAIN, fn_name, [rename[t] for t in ins], [rename[t] for t in outs], nodes, opsets,
                                       attributes=pnames, doc_string=_ROLE_DOCS.get(g.role, g.role))
        for t in rename:
            v = self.vinfo.get(t)
            if v is not None:
                nv = onnx.ValueInfoProto()
                nv.CopyFrom(v)
                nv.name = rename[t]
                fn.value_info.append(nv)
        return fn

    def _name_edges(self, top_nodes: list) -> None:
        """Top-level edges take the name of the box that produces them (`vlm_prefill/layers.0`, `:i` when the box has
        several outputs); graph inputs / outputs and initializers keep theirs."""
        rename = {}
        for n in top_nodes:
            n.name = n.name.strip("/")
            multi = sum(1 for o in n.output if o) > 1
            for i, o in enumerate(n.output):
                if o and o not in self.graph_outputs:
                    rename[o] = n.name + (f":{i}" if multi else "")
        for n in top_nodes:
            for k, t in enumerate(n.input):
                n.input[k] = rename.get(t, t)
            for k, t in enumerate(n.output):
                n.output[k] = rename.get(t, t)
        for old, new in rename.items():
            self.vinfo_alias(old, new)

    def _name_formal_inputs(self, top_nodes: list) -> None:
        name_formal_inputs(top_nodes, list(self.functions.values()))


_PROVISIONAL = re.compile(r"x(_\d+)?$")


def _feeder_label(t: str) -> str:
    t = t.split("/")[-1]
    head, _, tail = t.rpartition(":")
    return tail if head and not tail.isdigit() else t


def _rename_function(f, rename: dict) -> None:
    for names in (f.input, f.output):
        for k, t in enumerate(names):
            names[k] = rename.get(t, t)
    for n in f.node:
        for names in (n.input, n.output):
            for k, t in enumerate(names):
                names[k] = rename.get(t, t)
    for v in f.value_info:
        v.name = rename.get(v.name, v.name)


def name_formal_inputs(top_nodes: list, functions: list) -> None:
    """A box's activation input is named after what feeds it when every call site agrees (`q_proj`, `attn_mask`),
    otherwise it stays `x`."""
    for _ in range(8):   # a box's name can depend on its parent's formal name: iterate to a fixpoint
        sites = collections.defaultdict(list)
        for nodes in [top_nodes] + [f.node for f in functions]:
            for n in nodes:
                if n.domain == DOMAIN:
                    sites[n.op_type].append(list(n.input))
        changed = False
        for f in functions:
            taken = set(f.input) | set(f.output) | {o for n in f.node for o in n.output}
            rename = {}
            for k, formal in enumerate(f.input):
                if not _PROVISIONAL.fullmatch(formal):
                    continue
                fed = {_feeder_label(s[k]) for s in sites[f.name] if k < len(s)}
                if any(_PROVISIONAL.fullmatch(t) for t in fed):
                    continue
                if len(fed) > 1:
                    fed = {re.sub(r"\d+", "N", t) for t in fed}   # kv_cache_layer0_key / kv_cache_layer1_key
                if len(fed) != 1:
                    continue
                base = fed.pop()
                if _PROVISIONAL.fullmatch(base):
                    continue
                cand, j = base, 2
                while cand in taken:
                    cand = f"{base}_{j}"
                    j += 1
                taken.add(cand)
                rename[formal] = cand
            if rename:
                _rename_function(f, rename)
                changed = True
        if not changed:
            break
    for f in functions:   # x, x_2, x_3 ... for the inputs that differ between call sites
        left = [t for t in f.input if _PROVISIONAL.fullmatch(t)]
        want = ["x"] + [f"x_{k}" for k in range(2, len(left) + 1)]
        if left and left != want:
            _rename_function(f, dict(zip(left, want, strict=True)))


# ----------------------------------------------------------------------------- io helpers


VIEW_CONST_OPS = {"Constant", "Shape", "ConstantOfShape"}
VIEW_GLUE_OPS = {"Cast", "Reshape", "Transpose", "Unsqueeze", "Squeeze", "Flatten", "Identity", "Expand"}


def prune_for_view(model) -> dict:
    """Viewer-only pass over every function body (and the top graph): drop the shape plumbing (Constant / Shape /
    ConstantOfShape chains and everything computed only from them) and the layout glue (Cast / Reshape / Transpose /
    Unsqueeze / Expand), rewiring each glue node's consumers to its data input, so a box shows just the arithmetic.
    Scalar parameters (function attributes) appear as named inputs of the op that uses them. The result is not
    executable; the full-weight file keeps every op."""
    stats = collections.Counter()

    def prune(nodes, formal_outputs):
        nodes = list(nodes)
        producer = {o: n for n in nodes for o in n.output}
        is_param = lambda n: n.op_type == "Constant" and n.attribute and n.attribute[0].ref_attr_name  # noqa: E731
        # 1. constant chains: Constant / Shape / ConstantOfShape and everything computed only from them
        const = set()
        changed = True
        while changed:
            changed = False
            for n in nodes:
                if id(n) in const or any(o in formal_outputs for o in n.output):
                    continue
                if n.op_type in VIEW_CONST_OPS or (n.input and all((not t) or (t in producer and id(producer[t]) in const) for t in n.input)):
                    const.add(id(n))
                    changed = True
        # 2. layout glue: consumers take the glue's data input instead (also inside constant chains, so a Cast or
        #    Unsqueeze of a scalar parameter shows the parameter itself). Glue that produces a function output is
        #    removed by giving the output's name to the op that feeds it, when that op is inside the body.
        rename = {}
        dropped_glue = set()

        def resolve(t):
            seen = set()
            while t in rename and t not in seen:
                seen.add(t)
                t = rename[t]
            return t

        formal_inputs = {t for n in nodes for t in n.input if t and t not in producer}
        for n in nodes:
            if n.op_type not in VIEW_GLUE_OPS or not n.input or not n.input[0]:
                continue
            if n.output[0] not in formal_outputs:
                rename[n.output[0]] = n.input[0]
                dropped_glue.add(id(n))
                continue
            # glue that produces a function output: give the output's name to the live op feeding the chain
            src_t = resolve(n.input[0])
            src = producer.get(src_t)
            if src is not None and id(src) not in dropped_glue and src_t not in formal_outputs and src_t not in formal_inputs:
                for k, o in enumerate(src.output):
                    if o == src_t:
                        src.output[k] = n.output[0]
                rename[src_t] = n.output[0]
                producer[n.output[0]] = src
                dropped_glue.add(id(n))
            else:
                n.input[0] = src_t   # pass-through from a formal input (or another output): keep the one glue op

        live = [n for n in nodes if id(n) not in const and id(n) not in dropped_glue]
        for n in live:
            for k, t in enumerate(n.input):
                n.input[k] = resolve(t)
        # 3. constants still used by a live op stay (a vector of per-head scales, a LUT); scalar parameters show up
        #    as the parameter's name on the consuming op; everything else of the chain goes
        used = {t for n in live for t in n.input if t}
        kept_const = []
        for n in reversed(nodes):
            if id(n) not in const or id(n) in dropped_glue:
                continue
            if any(o in used for o in n.output):
                if is_param(n):
                    pname = n.attribute[0].ref_attr_name
                    for m in live + kept_const:
                        for k, t in enumerate(m.input):
                            if t == n.output[0]:
                                m.input[k] = pname
                    stats["param"] += 1
                else:
                    kept_const.append(n)
                    used.update(t for t in n.input if t)
            else:
                stats["const"] += 1
        stats["glue"] += len(dropped_glue)
        order = {id(n): i for i, n in enumerate(nodes)}
        return sorted(live + kept_const, key=lambda n: order[id(n)])

    for f in model.functions:
        kept = prune(f.node, set(f.output))
        del f.node[:]
        f.node.extend(kept)
    kept = prune(model.graph.node, set(o.name for o in model.graph.output))
    del model.graph.node[:]
    model.graph.node.extend(kept)
    return dict(stats)


OUTPUT_NAMES = {
    "BuildPrefixMask": ("pad_mask", "position_ids", "attn_mask"),
    "BuildExpertMask": ("attn_mask", "position_ids"),
    "RoPETable": ("cos", "sin"),
    "RoPE": ("q", "k"),
    "AdaRMSNorm": ("normed", "gate"),
    "VLM_Layer": ("hidden_out", "k_cache", "v_cache"),
    "Expert_Layer": ("hidden_out",),
    "SigLIP_Layer": ("hidden_out",),
}
LAYERS = ("VLM_Layer", "Expert_Layer", "SigLIP_Layer")
FOLD_TABLES = {"RoPETable": "RoPE"}
_QKV = re.compile(r"(?:^|/)([qkv])_proj$")


def _scopes(model) -> list:
    return [(None, model.graph.node, model.graph.value_info)] + [(f, f.node, f.value_info) for f in model.functions]


def _set(names, new: list) -> None:
    del names[:]
    names.extend(new)


def _weight_slots(model) -> dict:
    """Function name -> indices of the inputs that are bound to weights at the call sites."""
    inits = {t.name for t in model.graph.initializer}
    slots = collections.defaultdict(set)
    for _ in range(8):
        before = sum(len(v) for v in slots.values())
        for owner, nodes, _vi in _scopes(model):
            fixed = inits if owner is None else {owner.input[k] for k in slots[owner.name]}
            for n in nodes:
                if n.domain == DOMAIN:
                    slots[n.op_type].update(k for k, t in enumerate(n.input) if t in fixed)
        if sum(len(v) for v in slots.values()) == before:
            break
    return slots


def drop_boundary_glue(model) -> int:
    """A layout op that only re-lays-out a box input or another box output into a box output (the K^T transpose, the
    head split of V that is the KV cache) goes: the callers use the tensor it was computed from."""
    graph_outputs = {o.name for o in model.graph.output}
    dropped, changed = 0, True
    while changed:
        changed = False
        for f in model.functions:
            for g in list(f.node):
                if g.op_type not in VIEW_GLUE_OPS or g.output[0] not in f.output:
                    continue
                j, src = list(f.output).index(g.output[0]), g.input[0]
                if src in f.output:
                    pick = lambda c: c.output[list(f.output).index(src)]  # noqa: E731
                elif src in f.input:
                    pick = lambda c: c.input[list(f.input).index(src)]  # noqa: E731
                else:
                    continue
                plan = []
                for owner, nodes, _vi in _scopes(model):
                    for c in nodes:
                        if c.domain != DOMAIN or c.op_type != f.name:
                            continue
                        dead, keep = c.output[j], pick(c)
                        if dead not in (graph_outputs if owner is None else owner.output):
                            plan.append((None, nodes, c, dead, keep))
                        elif owner is not None and keep not in owner.output and keep not in owner.input:
                            plan.append((owner, nodes, c, dead, keep))
                        else:
                            plan = None
                            break
                    if plan is None:
                        break
                if plan is None:
                    continue
                for owner, nodes, c, dead, keep in plan:
                    if owner is None:
                        for n in nodes:
                            for k, t in enumerate(n.input):
                                if t == dead:
                                    n.input[k] = keep
                    else:
                        owner.output[list(owner.output).index(dead)] = keep
                    del c.output[j]
                for n in f.node:
                    for k, t in enumerate(n.input):
                        if t == g.output[0]:
                            n.input[k] = src
                f.node.remove(g)
                del f.output[j]
                dropped += 1
                changed = True
    return dropped


def _calls(model, name: str) -> list:
    return [n for _owner, nodes, _vi in _scopes(model) for n in nodes if n.domain == DOMAIN and n.op_type == name]


def merge_duplicate_inputs(model) -> int:
    """Two inputs of a box that every call site binds to the same tensor become one."""
    merged = 0
    for f in model.functions:
        sites = _calls(model, f.name)
        for k in range(len(f.input) - 1, 0, -1):
            twin = next((i for i in range(k) if sites and all(c.input[i] == c.input[k] for c in sites)), None)
            if twin is None:
                continue
            stale = [v for v in f.value_info if v.name == f.input[k]]
            for v in stale:
                f.value_info.remove(v)
            _rename_function(f, {f.input[k]: f.input[twin]})
            del f.input[k]
            for c in sites:
                del c.input[k]
            merged += 1
    return merged


def fold_tables(model) -> int:
    """A table box computed once per stack and consumed only inside the layers (RoPE cos / sin from position_ids)
    is drawn inside the box that uses it, so a layer takes position_ids. The trace computes the table once."""
    import onnx

    fns = {f.name: f for f in model.functions}
    folded = 0
    for table, user in FOLD_TABLES.items():
        T, U = fns.get(table), fns.get(user)
        tables = [n for n in model.graph.node if n.domain == DOMAIN and n.op_type == table]
        if T is None or U is None or len(T.input) != 1 or len(tables) != len(_calls(model, table)):
            continue
        source = {o: (t, k) for t in tables for k, o in enumerate(t.output)}
        layer_slots: dict = {}
        ok = True
        for c in model.graph.node:
            hits = {source[t][1]: k for k, t in enumerate(c.input) if t in source}
            if not hits:
                continue
            slots = tuple(hits.get(k) for k in range(len(T.output)))
            ok &= c.domain == DOMAIN and c.op_type in fns and None not in slots and layer_slots.setdefault(c.op_type, slots) == slots
            ok &= len({id(source[c.input[k]][0]) for k in slots if k is not None}) == 1
        user_slots = None
        for name, slots in layer_slots.items():
            L = fns[name]
            formals = [L.input[k] for k in slots]
            ok &= all(any(t in source for t in c.input) for c in _calls(model, name))
            for n in L.node:
                hits = [k for k, t in enumerate(n.input) if t in formals]
                if not hits:
                    continue
                here = tuple(list(n.input).index(t) if t in n.input else None for t in formals)
                ok &= n.domain == DOMAIN and n.op_type == user and None not in here and user_slots in (None, here)
                user_slots = here
        users = _calls(model, user)
        ok &= user_slots is not None and all(any(c in L.node for L in (fns[name] for name in layer_slots)) for c in users)
        if not ok:
            continue

        def fold_slots(names, slots, new):
            _set(names, [new if k == slots[0] else t for k, t in enumerate(names) if k not in slots[1:]])

        shape = next((v for v in T.value_info if v.name == T.input[0]), None)
        for f, name in [(U, "x_998")] + [(fns[n], "x_999") for n in layer_slots]:
            if shape is not None:
                v = f.value_info.add()
                v.CopyFrom(shape)
                v.name = name
        nested = onnx.helper.make_node(table, ["x_998"], [U.input[k] for k in user_slots], name=tables[0].name.split("/")[-1],
                                       domain=DOMAIN, doc_string=tables[0].doc_string)
        nested.attribute.extend(tables[0].attribute)
        fold_slots(U.input, user_slots, "x_998")
        U.node.insert(0, nested)
        U.doc_string = f"{U.doc_string} The {table} is drawn inside; the trace computes it once per stack.".strip()
        for c in users:
            fold_slots(c.input, user_slots, "x_999")
        for name, slots in layer_slots.items():
            fold_slots(fns[name].input, slots, "x_999")
            for c in _calls(model, name):
                fold_slots(c.input, slots, source[c.input[slots[0]]][0].input[0])
        _set(model.graph.node, [n for n in model.graph.node if not any(n is t for t in tables)])
        folded += len(tables)
    return folded


def dedupe_functions(model) -> dict:
    """Box types whose pruned bodies are identical and whose names differ only by a numeric suffix become one type."""
    merged, seen = {}, {}
    for f in model.functions:
        ids = {t: ("in", k) for k, t in enumerate(f.input)}
        body = []
        for n in f.node:
            if n.domain == DOMAIN and n.op_type in merged:
                n.op_type = merged[n.op_type]
            attrs = tuple(sorted((a.name, a.ref_attr_name.encode() if a.ref_attr_name else Collapser._attr_key(a)) for a in n.attribute))  # noqa: SLF001
            refs = tuple(ids.get(t, ("free", t)) for t in n.input)
            for o in n.output:
                ids[o] = ("t", len(ids))
            body.append((n.op_type, n.domain, attrs, refs, len(n.output)))
        key = (re.sub(r"_\d+$", "", f.name), tuple(body), tuple(ids.get(o) for o in f.output), len(f.input))
        if key in seen:
            merged[f.name] = seen[key]
        else:
            seen[key] = f.name
    for n in model.graph.node:
        if n.domain == DOMAIN and n.op_type in merged:
            n.op_type = merged[n.op_type]
    _set(model.functions, [f for f in model.functions if f.name not in merged])
    return merged


def _level_order(nodes: list) -> list:
    """Nodes by depth from the inputs; q, k, v first within a depth, then the order they had. A side branch that is
    ready two or more levels before the op that joins it (the V projection, the V cache concat) is listed right
    before that op, which keeps it out of the main path in the viewer's layout."""
    prod = {o: n for n in nodes for o in n.output}
    pos = {id(n): i for i, n in enumerate(nodes)}
    depth: dict = {}

    def d(n) -> int:
        if id(n) not in depth:
            depth[id(n)] = 0 if n.op_type == "Constant" else 1 + max((d(prod[t]) for t in n.input if t in prod), default=0)
        return depth[id(n)]

    live = [n for n in nodes if n.op_type != "Constant"]
    for n in live:
        d(n)
    users = {id(n): [m for m in live if any(o in m.input for o in n.output)] for n in live}
    late: dict = {}

    def latest(n) -> int:
        if id(n) not in late:
            late[id(n)] = min((latest(m) - 1 for m in users[id(n)]), default=depth[id(n)])
        return late[id(n)]

    def rank(n) -> int:
        m = _QKV.search(n.name)
        return "qkv".index(m.group(1)) if m else 3

    by_level = sorted(live, key=lambda n: (depth[id(n)], rank(n), pos[id(n)]))
    order = [n for n in by_level if latest(n) - depth[id(n)] < 2]
    for n in reversed([n for n in by_level if latest(n) - depth[id(n)] >= 2]):
        order.insert(min(i for i, m in enumerate(order) if any(m is u for u in users[id(n)])), n)

    out, placed = [], set()
    for n in order:
        for t in n.input:
            c = prod.get(t)
            if c is not None and c.op_type == "Constant" and id(c) not in placed:
                placed.add(id(c))
                out.append(c)
        out.append(n)
    return out


def arrange_signatures(model) -> None:
    """Layer bodies in level order; every box lists the tensor it transforms first (the input whose shape an
    output keeps), then the other activations and the weights in the order the body uses them."""
    weights = _weight_slots(model)
    for f in model.functions:
        if f.name in LAYERS:
            _set(f.node, _level_order(list(f.node)))
        shape = {v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim) for v in f.value_info}
        first: dict = {}
        for n in f.node:
            for t in n.input:
                first.setdefault(t, len(first))
        use = lambda k: first.get(f.input[k], len(first))  # noqa: E731
        acts = [k for k in range(len(f.input)) if k not in weights[f.name]]
        out_shapes = {shape.get(o) for o in f.output} - {None}
        lead = next((k for k in acts if shape.get(f.input[k]) in out_shapes), None)
        in_perm = [k for k in [lead] if k is not None] + sorted((k for k in acts if k != lead), key=use) + sorted(weights[f.name], key=use)
        out_perm = list(range(len(f.output)))
        if lead is not None:
            out_perm.sort(key=lambda k: shape.get(f.output[k]) != shape[f.input[lead]])
        if in_perm == list(range(len(f.input))) and out_perm == list(range(len(f.output))):
            continue
        _set(f.input, [f.input[k] for k in in_perm])
        _set(f.output, [f.output[k] for k in out_perm])
        for _owner, nodes, _vi in _scopes(model):
            for n in nodes:
                if n.domain == DOMAIN and n.op_type == f.name:
                    _set(n.input, [n.input[k] for k in in_perm])
                    _set(n.output, [n.output[k] for k in out_perm])


def label_for_view(model) -> None:
    """The names Netron draws: box outputs from OUTPUT_NAMES (`attn_mask`, `k_cache`, `hidden_out`), box inputs
    after what feeds them, a layer's hidden-state input `hidden_in`."""
    weights = _weight_slots(model)
    graph_outputs = {o.name for o in model.graph.output}
    for f in model.functions:
        names = OUTPUT_NAMES.get(f.name, ())
        if len(names) == len(f.output):
            _rename_function(f, dict(zip(f.output, names, strict=True)))
    for owner, nodes, vi in _scopes(model):
        fixed = graph_outputs if owner is None else set(owner.output)
        rename = {}
        for n in nodes:
            names = OUTPUT_NAMES.get(n.op_type, ()) if n.domain == DOMAIN else ()
            if len(names) != len(n.output):
                names = range(len(n.output))
            for o, name in zip(n.output, names, strict=True):
                if o not in fixed and (names != range(len(n.output)) or re.fullmatch(re.escape(n.name) + r":\d+", o)):
                    rename[o] = f"{n.name}:{name}" if len(n.output) > 1 else n.name
        for n in nodes:
            for names in (n.input, n.output):
                for k, t in enumerate(names):
                    names[k] = rename.get(t, t)
        for v in vi:
            v.name = rename.get(v.name, v.name)
    for f in model.functions:
        _rename_function(f, {t: f"x_{1000 + k}" for k, t in enumerate(f.input) if k not in weights[f.name]})
    name_formal_inputs(list(model.graph.node), list(model.functions))
    for f in model.functions:
        if f.name in LAYERS and f.input and _PROVISIONAL.fullmatch(f.input[0]):
            _rename_function(f, {f.input[0]: "hidden_in"})
            left = [t for t in f.input if _PROVISIONAL.fullmatch(t)]
            _rename_function(f, dict(zip(left, ["x"] + [f"x_{k}" for k in range(2, len(left) + 1)], strict=False)))


def arrange_for_view(model) -> dict:
    """Viewer-only pass between prune_for_view and unwrap_small_boxes: boundary layout ops dropped, identical box
    types merged, the RoPE table drawn inside RoPE, layer bodies and signatures put in reading order, visible
    inputs / outputs named."""
    stats = {"boundary_glue": drop_boundary_glue(model), "merged_inputs": merge_duplicate_inputs(model),
             "merged_types": dedupe_functions(model), "folded_tables": fold_tables(model)}
    arrange_signatures(model)
    label_for_view(model)
    return stats


UNWRAP_OPS = {"MatMul", "Gemm", "Add", "Mul", "Sub", "Gather", "Concat", "Conv", "Softmax"}


def unwrap_small_boxes(model, max_ops: int = 2) -> dict:
    """Viewer-only pass after prune_for_view: a box whose pruned body is at most `max_ops` plain arithmetic ops (a Linear
    = MatMul + bias Add, a residual Add, the GeGLU product, Q.K^T, the Euler step) is replaced by those ops at every call
    site, so the picture shows `MatMul` with its weight attached instead of a box to open. One trailing layout op is
    allowed when it produces a box output (the value head split that is the KV cache). Boxes with a parameter still in
    use, with Softmax / Tanh / Equal style ops, or with nested boxes stay."""
    import onnx

    fns = {f.name: f for f in model.functions}
    small = {}
    for name, f in fns.items():
        live = [n for n in f.node if n.op_type != "Constant"]
        ops = [n.op_type for n in live]
        used_params = {t for n in f.node for t in n.input} & set(f.attribute)
        glue = [op for op in ops if op in VIEW_GLUE_OPS]
        if (len(live) <= max_ops and not used_params and all(n.domain in ("", "ai.onnx") for n in live)
                and all(op in UNWRAP_OPS or op in VIEW_GLUE_OPS for op in ops) and len(glue) <= 1 and len(glue) < len(live)):
            small[name] = f
    vinfo_of = {name: {v.name: v for v in f.value_info} for name, f in small.items()}
    # a shared box's internal shapes are those of its first traced instance: keep them on inlined edges only when
    # every call site of the box produces identically shaped outputs
    scopes = [(model.graph.node, list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output))]
    scopes += [(f.node, list(f.value_info)) for f in model.functions if f.name not in small]
    site_shapes = collections.defaultdict(set)
    for nodes, vis in scopes:
        shape = {v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim) for v in vis}
        for n in nodes:
            if n.domain == DOMAIN and n.op_type in small:
                site_shapes[n.op_type].add(tuple(shape.get(o) for o in n.output))
    uniform = {name for name in small if len(site_shapes[name]) == 1 and None not in next(iter(site_shapes[name]))}

    def inline(nodes, vinfo_out) -> list:
        out = []
        for n in nodes:
            f = small.get(n.op_type) if n.domain == DOMAIN else None
            if f is None:
                out.append(n)
                continue
            base = n.name.strip("/")
            m = dict(zip(f.input, n.input, strict=True))
            m.update(zip(f.output, n.output, strict=True))
            single = sum(b.op_type != "Constant" for b in f.node) == 1
            for b in f.node:
                c = onnx.NodeProto()
                c.CopyFrom(b)
                c.name = base if single and b.op_type != "Constant" else f"{base}/{b.name.split('/')[-1]}"
                c.doc_string = f"from {n.op_type}: {f.doc_string}".strip()
                for k, t in enumerate(c.input):
                    c.input[k] = m.get(t, f"{base}/{t}" if t else t)
                for k, t in enumerate(c.output):
                    if t not in m:
                        m[t] = f"{base}/{t}"
                        v = vinfo_of[n.op_type].get(t) if n.op_type in uniform else None
                        if v is not None:
                            nv = onnx.ValueInfoProto()
                            nv.CopyFrom(v)
                            nv.name = m[t]
                            vinfo_out.append(nv)
                    c.output[k] = m[t]
                out.append(c)
        return out

    for f in model.functions:
        if f.name in small:
            continue
        kept = inline(f.node, f.value_info)
        del f.node[:]
        f.node.extend(kept)
    kept = inline(model.graph.node, model.graph.value_info)
    del model.graph.node[:]
    model.graph.node.extend(kept)
    keep = [f for f in model.functions if f.name not in small]
    del model.functions[:]
    model.functions.extend(keep)
    return {name: [n.op_type for n in f.node if n.op_type != "Constant"] for name, f in small.items()}


UNUSED_OUTPUT = re.compile(r"_unused$")


def fuse_linear(model) -> int:
    """A linear layer with bias, traced as MatMul + Add, drawn as one Gemm with weight and bias attached."""
    import onnx

    inits = {t.name for t in model.graph.initializer}
    weights = _weight_slots(model)
    fused = 0
    for owner, nodes, vi in _scopes(model):
        fixed = inits if owner is None else {owner.input[k] for k in weights[owner.name]}
        ends = {o.name for o in model.graph.output} if owner is None else set(owner.output)
        users = collections.defaultdict(list)
        for n in nodes:
            for t in n.input:
                users[t].append(n)
        kept, gone = [], set()
        for n in nodes:
            if id(n) in gone:
                continue
            mid = n.output[0]
            add = users[mid][0] if n.op_type == "MatMul" and len(users[mid]) == 1 and mid not in ends else None
            bias = [t for t in add.input if t != mid] if add is not None and add.op_type == "Add" else []
            if len(bias) != 1 or bias[0] not in fixed or n.input[1] not in fixed:
                kept.append(n)
                continue
            name = n.name.rsplit("/", 1)[0] if n.name.endswith("/MatMul") else n.name
            kept.append(onnx.helper.make_node("Gemm", [n.input[0], n.input[1], bias[0]], list(add.output), name=name,
                                              doc_string=f"{n.doc_string} Traced as MatMul + Add.".strip()))
            gone.add(id(add))
            _set(vi, [v for v in vi if v.name != mid])
            fused += 1
        _set(nodes, kept)
    return fused


def hide_tap_outputs(model) -> list:
    """Graph outputs that only expose an internal edge (the K/V cache, x_t, v_t), or are marked unused, are not drawn
    as outputs; nodes that fed nothing else go with them."""
    import onnx

    used = {t for n in model.graph.node for t in n.input}
    outs = [onnx.ValueInfoProto() for _ in model.graph.output]
    for c, o in zip(outs, model.graph.output, strict=True):
        c.CopyFrom(o)
    keep = [o for o in outs if o.name not in used and not UNUSED_OUTPUT.search(o.name)]
    if not keep or len(keep) == len(outs):
        return []
    model.graph.value_info.extend(o for o in outs if o.name in used)
    _set(model.graph.output, keep)
    ends = {o.name for o in keep}
    nodes = list(model.graph.node)
    while True:
        used = {t for n in nodes for t in n.input} | ends
        alive = [n for n in nodes if any(o in used for o in n.output)]
        if len(alive) == len(nodes):
            break
        nodes = alive
    _set(model.graph.node, nodes)
    used = {t for n in nodes for t in n.input}
    dead = {t.name for t in model.graph.initializer} - used
    _set(model.graph.initializer, [t for t in model.graph.initializer if t.name not in dead])
    _set(model.graph.input, [i for i in model.graph.input if i.name not in dead])
    return [o.name for o in outs if o not in keep]


def attach_constants(model) -> int:
    """Top-level Constant nodes become tensors attached to the node that reads them."""
    kept = []
    for n in model.graph.node:
        if n.op_type == "Constant" and len(n.attribute) == 1 and n.attribute[0].name == "value":
            t = model.graph.initializer.add()
            t.CopyFrom(n.attribute[0].t)
            t.name = n.output[0]
        else:
            kept.append(n)
    moved = len(model.graph.node) - len(kept)
    _set(model.graph.node, kept)
    return moved


def order_top_level(model) -> None:
    """Every top-level node sits with the node that first reads it, so each stage is listed with what feeds it."""
    nodes = list(model.graph.node)
    pos = {id(n): k for k, n in enumerate(nodes)}
    prod = {o: n for n in nodes for o in n.output}
    feeds = collections.defaultdict(list)
    for n in nodes:
        for t in n.input:
            if t in prod and prod[t] is not n:
                feeds[id(prod[t])].append(n)
    owned = collections.defaultdict(list)
    roots = []
    for n in nodes:
        first = min(feeds[id(n)], key=lambda m: pos[id(m)], default=None)
        (roots if first is None else owned[id(first)]).append(n)
    want: dict = {}

    def visit(n) -> None:
        for m in owned[id(n)]:
            visit(m)
        want[id(n)] = len(want)

    for n in roots:
        visit(n)
    out, placed, left = [], set(), sorted(nodes, key=lambda n: want[id(n)])
    while left:
        n = next(m for m in left if all(t not in prod or id(prod[t]) in placed for t in m.input))
        left.remove(n)
        placed.add(id(n))
        out.append(n)
    _set(model.graph.node, out)


def plain_type_names(model) -> dict:
    """`Linear_bias_2` reads `Linear` once the plain variants were unwrapped and the name is free."""
    names = [f.name for f in model.functions]
    base = {name: re.sub(r"(_bias|_gemm)?(_\d+)?$", "", name) for name in names}
    rename = {name: b for name, b in base.items() if b != name and b not in names and list(base.values()).count(b) == 1}
    for f in model.functions:
        f.name = rename.get(f.name, f.name)
    for _owner, nodes, _vi in _scopes(model):
        for n in nodes:
            if n.domain == DOMAIN:
                n.op_type = rename.get(n.op_type, n.op_type)
    return rename


def tidy_top_level(model) -> dict:
    """Viewer-only pass after unwrap_small_boxes: bias linears drawn as one Gemm, tap outputs hidden, constants
    attached, top-level nodes listed stage by stage, leftover type suffixes dropped."""
    stats = {"fused_linear": fuse_linear(model), "hidden_outputs": hide_tap_outputs(model),
             "attached_constants": attach_constants(model)}
    order_top_level(model)
    stats["renamed_types"] = plain_type_names(model)
    return stats


def strip_weights(model) -> None:
    import onnx

    for t in model.graph.initializer:
        n = 1
        for d in t.dims:
            n *= d
        if n <= 64:
            continue
        dims = list(t.dims)
        arr = onnx.numpy_helper.to_array(t).reshape(-1)[:1].copy() if t.raw_data or t.float_data or t.int32_data or t.int64_data else None
        if arr is None:
            continue
        rep = onnx.numpy_helper.from_array(arr, t.name)
        t.CopyFrom(rep)
        del t.dims[:]
        t.dims.extend(dims)
        t.doc_string = "weights stripped for viewing (shape and dtype kept)"


def payload_bytes(model) -> int:
    return sum(len(t.raw_data) if t.raw_data else 8 * sum(len(f) for f in (t.float_data, t.int32_data, t.int64_data, t.double_data))
               for t in model.graph.initializer)


def make_feeds(m, seed: int = 0) -> dict:
    """Deterministic inputs: unit-normal float inputs (x_t_in zero), all-valid masks, random tokens, step 0."""
    import numpy as np
    import onnx

    rng = np.random.default_rng(seed)
    inits = {t.name for t in m.graph.initializer}
    feeds = {}
    for i in m.graph.input:
        if i.name in inits:
            continue
        tt = i.type.tensor_type
        shape = [d.dim_value or 1 for d in tt.shape.dim]
        et = tt.elem_type
        if et == onnx.TensorProto.FLOAT:
            feeds[i.name] = (rng.standard_normal(shape) * (0.0 if i.name == "x_t_in" else 1.0)).astype(np.float32)
        elif et == onnx.TensorProto.BOOL:
            feeds[i.name] = np.ones(shape, dtype=bool)
        elif et == onnx.TensorProto.INT64:
            feeds[i.name] = np.zeros(shape, dtype=np.int64) if i.name == "step_index" else rng.integers(1, 1000, size=shape, dtype=np.int64)
        else:
            raise ValueError(f"unhandled input dtype {et} for {i.name}")
    return feeds


def verify(flat_path: Path, new_path: Path, seed: int = 0) -> dict:
    import numpy as np
    import onnx
    import onnxruntime as ort

    m = onnx.load(str(flat_path), load_external_data=False)
    feeds = make_feeds(m, seed)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    res = {}
    outs = []
    for p in (flat_path, new_path):
        t0 = time.time()
        sess = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
        outs.append(sess.run(None, feeds))
        res[f"run_s_{p.parent.name}"] = round(time.time() - t0, 1)
    names = [o.name for o in m.graph.output]
    for name, a, b in zip(names, outs[0], outs[1], strict=True):
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        res[name] = {"max_abs_diff": float(d.max()) if d.size else 0.0, "ref_absmax": float(np.abs(a).max()) if a.size else 0.0,
                     "exact": bool((d == 0).all())}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="traced .onnx (torch.onnx.export output)")
    ap.add_argument("dst", type=Path, help="collapsed .onnx to write")
    ap.add_argument("--inline", nargs="*", default=list(DEFAULT_INLINE), help="scope names whose boxes are hoisted into their parent")
    ap.add_argument("--strip-weights", action="store_true", help="also write <dst>_noweights.onnx: the viewer file (tensor data dropped, shape/layout plumbing pruned)")
    ap.add_argument("--verify", action="store_true", help="run flat and collapsed models in onnxruntime and compare outputs")
    ap.add_argument("--no-full", action="store_true", help="skip the full-weight file (only the _noweights one)")
    ap.add_argument("--no-run-shapes", action="store_true", help="edge shapes from static inference only (no onnxruntime run)")
    ap.add_argument("--no-prune-view", action="store_true", help="keep Cast/Reshape/Unsqueeze and shape constants in the _noweights viewer file")
    ap.add_argument("--no-arrange", action="store_true", help="keep trace order, trace signatures and :i edge names in the _noweights viewer file")
    ap.add_argument("--no-unwrap", action="store_true", help="keep one-op boxes (Linear, ResidualAdd, ...) as boxes in the _noweights viewer file")
    ap.add_argument("--no-tidy", action="store_true", help="keep MatMul + Add pairs, every graph output and the trace's top-level order in the _noweights viewer file")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import onnx
    from onnx.external_data_helper import load_external_data_for_model
    from onnx.external_data_helper import load_external_data_for_tensor
    from onnx.external_data_helper import uses_external_data

    src = onnx.load(str(a.src), load_external_data=False)
    col = Collapser(src, tuple(a.inline), None if a.no_run_shapes else a.src)
    out = col.emit()
    a.dst.parent.mkdir(parents=True, exist_ok=True)
    report = {"src": str(a.src), "top_level_boxes": [(n.name, n.op_type) for n in out.graph.node],
              "function_types": {k: {"uses": col.census[k], "ops": len(f.node), "inputs": len(f.input)} for k, f in col.functions.items()}}
    if a.strip_weights:
        sm = onnx.ModelProto()
        sm.CopyFrom(out)
        strip_weights(sm)
        if not a.no_prune_view:
            report["view_pruned"] = prune_for_view(sm)
            LOGGER.info("viewer file: dropped %s", report["view_pruned"])
            if not a.no_arrange:
                report["view_arranged"] = arrange_for_view(sm)
                LOGGER.info("viewer file: arranged %s", report["view_arranged"])
            if not a.no_unwrap:
                report["view_unwrapped"] = unwrap_small_boxes(sm)
                LOGGER.info("viewer file: unwrapped %s", report["view_unwrapped"])
                if not a.no_tidy:
                    report["view_tidied"] = tidy_top_level(sm)
                    LOGGER.info("viewer file: tidied %s", report["view_tidied"])
        p = a.dst.with_name(a.dst.stem + "_noweights.onnx")
        onnx.save_model(sm, str(p))
        LOGGER.info("wrote %s (%.1f KB)", p, p.stat().st_size / 1e3)
        report["noweights"] = str(p)
    if not a.no_full:
        load_external_data_for_model(out, str(a.src.parent))
        for f in out.functions:  # function-body Constant attrs were copied before the data was loaded
            for n in f.node:
                for at in n.attribute:
                    if at.type == onnx.AttributeProto.TENSOR and uses_external_data(at.t):
                        load_external_data_for_tensor(at.t, str(a.src.parent))
                        del at.t.external_data[:]
                        at.t.data_location = onnx.TensorProto.DEFAULT
        for stale in a.dst.parent.glob(a.dst.name + "*"):
            if stale.name != a.dst.stem + "_noweights.onnx":
                stale.unlink()
        if payload_bytes(out) > 1_800_000_000:
            onnx.save_model(out, str(a.dst), save_as_external_data=True, all_tensors_to_one_file=True, location=a.dst.name + ".data", size_threshold=1024)
        else:
            onnx.save_model(out, str(a.dst))
        onnx.checker.check_model(str(a.dst))
        LOGGER.info("wrote %s (%.1f MB)", a.dst, sum(p.stat().st_size for p in a.dst.parent.glob(a.dst.name + "*")) / 1e6)
        if a.verify:
            report["verify"] = verify(a.src, a.dst)
            worst = max(v["max_abs_diff"] for k, v in report["verify"].items() if isinstance(v, dict))
            LOGGER.info("verify: worst max_abs_diff %.3g; %s", worst, json.dumps(report["verify"]))
    (a.dst.parent / (a.dst.stem + "_collapse_report.json")).write_text(json.dumps(report, indent=1))
    for name, op in report["top_level_boxes"]:
        print(f"{op:22s} {name}")


if __name__ == "__main__":
    main()
