#!/usr/bin/env python3
"""Lossless ONNX graph optimization for PP-OCRv6_det_medium, PP-OCRv6_rec_medium, and PP-OCRv5 cls_server.

Performs strictly L0-lossless algebraic transformations:
  1. Remove all Identity nodes.
  2. Fold Conv + Add(constant bias [1,C,1,1] or [C]) into Conv.bias.
  3. Fold Conv + BatchNormalization into Conv.weight & Conv.bias.
  4. RepLK / ACNet linear parallel branch structural reparameterization:
     Conv(K,K)(x) + Conv(K,1)(x) + Conv(1,K)(x) -> single Conv(K,K)(x) with zero accuracy loss!
  5. Export a fused-tail PP-OCRv6_rec_medium_argmax.onnx (appends ArgMax + ReduceMax over vocab 18,710)
     for OpenVINO GPU.0 / CPU co-processors (57.5 MB -> 6 KB D2H transfer).

Verifies max_abs_diff < 1e-4 against the original ONNX models using ONNXRuntime FP32.
"""
import argparse
import copy
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort


from .paths import OPT_DIR as OUT_DIR, get_rapidocr_models_dir

MODELS_DIR = get_rapidocr_models_dir()


def get_inits(graph: onnx.GraphProto) -> Dict[str, np.ndarray]:
    return {t.name: numpy_helper.to_array(t).copy() for t in graph.initializer}


def set_inits(graph: onnx.GraphProto, inits: Dict[str, np.ndarray]) -> None:
    del graph.initializer[:]
    for name, arr in inits.items():
        graph.initializer.append(numpy_helper.from_array(arr, name=name))


def strip_identities(graph: onnx.GraphProto) -> int:
    """Eliminate all Identity nodes by rewiring consumers."""
    graph_outputs = {o.name for o in graph.output}
    removed = 0
    changed = True
    while changed:
        changed = False
        remap: Dict[str, str] = {}
        new_nodes = []
        for n in graph.node:
            if n.op_type == "Identity" and n.output[0] not in graph_outputs:
                remap[n.output[0]] = n.input[0]
                removed += 1
                changed = True
            else:
                new_nodes.append(n)
        if remap:
            # Resolve chained remaps
            for k in list(remap.keys()):
                v = remap[k]
                while v in remap:
                    v = remap[v]
                remap[k] = v
            for n in new_nodes:
                for i, inp in enumerate(n.input):
                    if inp in remap:
                        n.input[i] = remap[inp]
            del graph.node[:]
            graph.node.extend(new_nodes)
    return removed


def build_use_maps(graph: onnx.GraphProto):
    prod = {}
    cons = defaultdict(list)
    for i, n in enumerate(graph.node):
        for o in n.output:
            if o:
                prod[o] = (i, n)
        for inp in n.input:
            if inp:
                cons[inp].append((i, n))
    return prod, cons


def fold_conv_add_bias(graph: onnx.GraphProto, inits: Dict[str, np.ndarray]) -> int:
    """Fold Conv(x, W[, b]) -> Add(y, const_bias[1,C,1,1] or [C]) into Conv(x, W, b_new)."""
    graph_outputs = {o.name for o in graph.output}
    _, cons = build_use_maps(graph)
    dead_indices = set()
    folded = 0

    for idx, n in enumerate(graph.node):
        if n.op_type != "Conv" or idx in dead_indices:
            continue
        y = n.output[0]
        if y in graph_outputs:
            continue
        c_list = cons.get(y, [])
        if len(c_list) != 1:
            continue
        a_idx, a_node = c_list[0]
        if a_node.op_type != "Add" or a_idx in dead_indices:
            continue
        other = a_node.input[1] if a_node.input[0] == y else a_node.input[0]
        if other not in inits:
            continue
        b_add = inits[other]
        w = inits[n.input[1]]
        cout = w.shape[0]
        if b_add.size != cout or b_add.ndim not in (1, 4):
            continue
        if b_add.ndim == 4 and list(b_add.shape) != [1, cout, 1, 1]:
            continue
        b_vec = b_add.reshape(cout).astype(np.float32)
        if len(n.input) >= 3 and n.input[2]:
            b_name = n.input[2]
            inits[b_name] = inits[b_name].astype(np.float32) + b_vec
        else:
            b_name = f"{n.name or f'conv_{idx}'}_folded_bias"
            inits[b_name] = b_vec
            if len(n.input) == 2:
                n.input.append(b_name)
            else:
                n.input[2] = b_name
        n.output[0] = a_node.output[0]
        dead_indices.add(a_idx)
        folded += 1

    if dead_indices:
        kept = [n for i, n in enumerate(graph.node) if i not in dead_indices]
        del graph.node[:]
        graph.node.extend(kept)
    return folded


def fold_conv_bn(graph: onnx.GraphProto, inits: Dict[str, np.ndarray]) -> int:
    """Fold Conv + BatchNormalization into Conv weight & bias."""
    graph_outputs = {o.name for o in graph.output}
    _, cons = build_use_maps(graph)
    dead_indices = set()
    folded = 0

    for idx, n in enumerate(graph.node):
        if n.op_type != "Conv" or idx in dead_indices:
            continue
        y = n.output[0]
        if y in graph_outputs:
            continue
        c_list = cons.get(y, [])
        if len(c_list) != 1:
            continue
        bn_idx, bn = c_list[0]
        if bn.op_type != "BatchNormalization" or bn_idx in dead_indices:
            continue
        if not all(inp in inits for inp in bn.input[1:5]):
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in bn.attribute}
        eps = float(attrs.get("epsilon", 1e-5))

        gamma = inits[bn.input[1]].astype(np.float64)
        beta = inits[bn.input[2]].astype(np.float64)
        mean = inits[bn.input[3]].astype(np.float64)
        var = inits[bn.input[4]].astype(np.float64)
        scale = gamma / np.sqrt(var + eps)

        w_name = n.input[1]
        w = inits[w_name].astype(np.float64)
        cout = w.shape[0]
        b = inits[n.input[2]].astype(np.float64) if (len(n.input) >= 3 and n.input[2]) else np.zeros(cout, dtype=np.float64)

        w_new = (w * scale.reshape(cout, 1, 1, 1)).astype(np.float32)
        b_new = ((b - mean) * scale + beta).astype(np.float32)

        # Clone weight name in case weight tensor is shared
        w_new_name = f"{w_name}_bnfolded_{idx}"
        b_new_name = f"{w_name}_bnfolded_b_{idx}"
        inits[w_new_name] = w_new
        inits[b_new_name] = b_new
        n.input[1] = w_new_name
        if len(n.input) == 2:
            n.input.append(b_new_name)
        else:
            n.input[2] = b_new_name
        n.output[0] = bn.output[0]
        dead_indices.add(bn_idx)
        folded += 1

    if dead_indices:
        kept = [n for i, n in enumerate(graph.node) if i not in dead_indices]
        del graph.node[:]
        graph.node.extend(kept)
    return folded


def fold_parallel_replk_convs(graph: onnx.GraphProto, inits: Dict[str, np.ndarray]) -> int:
    """Losslessly fold parallel linear Conv branches sharing the same input and summed via Add:
       e.g., Conv(7x7)(x) + Conv(7x1)(x) + Conv(1x7)(x) -> single Conv(7x7)(x).
    """
    graph_outputs = {o.name for o in graph.output}
    total_folded = 0

    while True:
        prod, cons = build_use_maps(graph)
        merged_this_pass = False

        for add_idx, add_node in enumerate(graph.node):
            if add_node.op_type != "Add":
                continue
            in0, in1 = add_node.input[0], add_node.input[1]
            if in0 not in prod or in1 not in prod:
                continue
            i0, n0 = prod[in0]
            i1, n1 = prod[in1]
            if n0.op_type != "Conv" or n1.op_type != "Conv":
                continue
            # Both must share exact same input tensor and only feed this Add
            if n0.input[0] != n1.input[0]:
                continue
            if in0 in graph_outputs or in1 in graph_outputs:
                continue
            if len(cons.get(in0, [])) != 1 or len(cons.get(in1, [])) != 1:
                continue

            a0 = {a.name: helper.get_attribute_value(a) for a in n0.attribute}
            a1 = {a.name: helper.get_attribute_value(a) for a in n1.attribute}
            if int(a0.get("group", 1)) != int(a1.get("group", 1)):
                continue
            if list(a0.get("strides", [1, 1])) != list(a1.get("strides", [1, 1])):
                continue
            if list(a0.get("dilations", [1, 1])) != list(a1.get("dilations", [1, 1])):
                continue

            w0 = inits[n0.input[1]].astype(np.float64)
            w1 = inits[n1.input[1]].astype(np.float64)
            if w0.shape[:2] != w1.shape[:2]:
                continue

            kh0, kw0 = w0.shape[2], w0.shape[3]
            kh1, kw1 = w1.shape[2], w1.shape[3]
            p0 = list(a0.get("pads", [0, 0, 0, 0]))
            p1 = list(a1.get("pads", [0, 0, 0, 0]))

            # Verify symmetric centered padding (standard RepLK / ACNet: pad = k//2)
            if p0 != [kh0 // 2, kw0 // 2, kh0 // 2, kw0 // 2]:
                continue
            if p1 != [kh1 // 2, kw1 // 2, kh1 // 2, kw1 // 2]:
                continue
            if (kh0 % 2 != 1) or (kw0 % 2 != 1) or (kh1 % 2 != 1) or (kw1 % 2 != 1):
                continue

            kh = max(kh0, kh1)
            kw = max(kw0, kw1)
            w_sum = np.zeros((w0.shape[0], w0.shape[1], kh, kw), dtype=np.float64)
            dh0, dw0 = (kh - kh0) // 2, (kw - kw0) // 2
            dh1, dw1 = (kh - kh1) // 2, (kw - kw1) // 2
            w_sum[:, :, dh0 : dh0 + kh0, dw0 : dw0 + kw0] += w0
            w_sum[:, :, dh1 : dh1 + kh1, dw1 : dw1 + kw1] += w1

            cout = w0.shape[0]
            b0 = inits[n0.input[2]].astype(np.float64) if (len(n0.input) >= 3 and n0.input[2]) else np.zeros(cout)
            b1 = inits[n1.input[2]].astype(np.float64) if (len(n1.input) >= 3 and n1.input[2]) else np.zeros(cout)
            b_sum = (b0 + b1).astype(np.float32)

            w_name = f"replk_fused_w_{add_idx}_{total_folded}"
            b_name = f"replk_fused_b_{add_idx}_{total_folded}"
            inits[w_name] = w_sum.astype(np.float32)
            inits[b_name] = b_sum

            fused_conv = helper.make_node(
                "Conv",
                inputs=[n0.input[0], w_name, b_name],
                outputs=[add_node.output[0]],
                name=f"RepLK_FusedConv_{kh}x{kw}_{total_folded}",
                kernel_shape=[kh, kw],
                pads=[kh // 2, kw // 2, kh // 2, kw // 2],
                strides=list(a0.get("strides", [1, 1])),
                dilations=list(a0.get("dilations", [1, 1])),
                group=int(a0.get("group", 1)),
            )

            # Replace add_node with fused_conv and remove n0, n1
            dead = {i0, i1, add_idx}
            new_nodes = []
            for idx, nd in enumerate(graph.node):
                if idx == add_idx:
                    new_nodes.append(fused_conv)
                elif idx not in dead:
                    new_nodes.append(nd)
            del graph.node[:]
            graph.node.extend(new_nodes)
            total_folded += 1
            merged_this_pass = True
            break

        if not merged_this_pass:
            break

    return total_folded


def prune_unused_inits(graph: onnx.GraphProto, inits: Dict[str, np.ndarray]) -> int:
    used = set()
    for n in graph.node:
        for inp in n.input:
            used.add(inp)
    for o in graph.output:
        used.add(o.name)
    before = len(inits)
    for k in list(inits.keys()):
        if k not in used:
            del inits[k]
    return before - len(inits)


def add_rec_argmax_tail(model: onnx.ModelProto) -> onnx.ModelProto:
    """Append ArgMax + ReduceMax over last axis (-1) so output is (argmax_idx [B,T], max_prob [B,T])."""
    m = copy.deepcopy(model)
    g = m.graph
    orig_out = g.output[0].name

    argmax_node = helper.make_node(
        "ArgMax",
        inputs=[orig_out],
        outputs=["rec_argmax_idx"],
        axis=-1,
        keepdims=0,
        name="FusedTail_ArgMax",
    )
    axes_name = "fused_tail_axes_neg1"
    g.initializer.append(numpy_helper.from_array(np.array([-1], dtype=np.int64), name=axes_name))
    # Use opset-compatible ReduceMax (attribute axes for opset < 18, input axes for opset >= 18)
    opset = max((op.version for op in m.opset_import if op.domain in ("", "ai.onnx")), default=13)
    if opset >= 18:
        rmax_node = helper.make_node(
            "ReduceMax",
            inputs=[orig_out, axes_name],
            outputs=["rec_max_prob"],
            keepdims=0,
            name="FusedTail_ReduceMax",
        )
    else:
        rmax_node = helper.make_node(
            "ReduceMax",
            inputs=[orig_out],
            outputs=["rec_max_prob"],
            axes=[-1],
            keepdims=0,
            name="FusedTail_ReduceMax",
        )
    g.node.extend([argmax_node, rmax_node])
    del g.output[:]
    g.output.extend([
        helper.make_tensor_value_info("rec_argmax_idx", TensorProto.INT64, [None, None]),
        helper.make_tensor_value_info("rec_max_prob", TensorProto.FLOAT, [None, None]),
    ])
    return m


def optimize_and_verify(src_path: Path, dst_path: Path, test_shape: Tuple[int, ...], export_argmax: bool = False) -> dict:
    model = onnx.load(str(src_path))
    g = model.graph
    n_orig = len(g.node)
    convs_orig = sum(1 for n in g.node if n.op_type == "Conv")

    inits = get_inits(g)
    n_id = strip_identities(g)
    n_bias = fold_conv_add_bias(g, inits)
    n_bn = fold_conv_bn(g, inits)
    n_replk = fold_parallel_replk_convs(g, inits)
    # Run one more BN fold in case RepLK exposed Conv->BN
    n_bn += fold_conv_bn(g, inits)
    n_pruned = prune_unused_inits(g, inits)
    set_inits(g, inits)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_path))

    # Strict numeric parity check against original ONNX in ORT FP32
    rng = np.random.default_rng(12345)
    x = rng.uniform(-1.0, 1.0, size=test_shape).astype(np.float32)

    s_orig = ort.InferenceSession(str(src_path), providers=["CPUExecutionProvider"])
    s_opt = ort.InferenceSession(str(dst_path), providers=["CPUExecutionProvider"])
    y_orig = s_orig.run(None, {s_orig.get_inputs()[0].name: x})[0]
    y_opt = s_opt.run(None, {s_opt.get_inputs()[0].name: x})[0]
    max_diff = float(np.max(np.abs(y_orig - y_opt)))
    mean_diff = float(np.mean(np.abs(y_orig - y_opt)))
    assert max_diff < 1e-4, f"Parity failed for {src_path.name}: max_abs_diff={max_diff}"

    argmax_ok = None
    if export_argmax:
        m_arg = add_rec_argmax_tail(model)
        arg_path = dst_path.with_name(dst_path.stem + "_argmax.onnx")
        onnx.save(m_arg, str(arg_path))
        s_arg = ort.InferenceSession(str(arg_path), providers=["CPUExecutionProvider"])
        idx_out, prob_out = s_arg.run(None, {s_arg.get_inputs()[0].name: x})
        ref_idx = y_orig.argmax(axis=-1)
        ref_prob = y_orig.max(axis=-1)
        assert np.array_equal(idx_out, ref_idx), "ArgMax mismatch!"
        assert float(np.max(np.abs(prob_out - ref_prob))) < 1e-5, "ReduceMax mismatch!"
        argmax_ok = True

    convs_opt = sum(1 for n in g.node if n.op_type == "Conv")
    stats = {
        "model": src_path.name,
        "nodes_before": n_orig,
        "nodes_after": len(g.node),
        "convs_before": convs_orig,
        "convs_after": convs_opt,
        "identities_removed": n_id,
        "conv_bias_folded": n_bias,
        "conv_bn_folded": n_bn,
        "replk_branches_folded": n_replk,
        "inits_pruned": n_pruned,
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "argmax_tail_verified": argmax_ok,
        "size_before_mb": round(src_path.stat().st_size / 1e6, 2),
        "size_after_mb": round(dst_path.stat().st_size / 1e6, 2),
    }
    print(f"[OPT OK] {src_path.name}: nodes {n_orig}->{len(g.node)}, convs {convs_orig}->{convs_opt}, "
          f"RepLK_folded={n_replk}, BN_folded={n_bn}, Bias_folded={n_bias}, "
          f"max_diff={max_diff:.2e}, size {stats['size_before_mb']}->{stats['size_after_mb']} MB")
    return stats


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    optimize_and_verify(
        MODELS_DIR / "PP-OCRv6_det_medium.onnx",
        OUT_DIR / "PP-OCRv6_det_medium_opt.onnx",
        test_shape=(1, 3, 256, 256),
    )
    optimize_and_verify(
        MODELS_DIR / "PP-OCRv6_rec_medium.onnx",
        OUT_DIR / "PP-OCRv6_rec_medium_opt.onnx",
        test_shape=(2, 3, 48, 160),
        export_argmax=True,
    )
    optimize_and_verify(
        MODELS_DIR / "ch_PP-LCNet_x1_0_textline_ori_cls_server.onnx",
        OUT_DIR / "ch_PP-LCNet_x1_0_textline_ori_cls_server_opt.onnx",
        test_shape=(2, 3, 80, 160),
    )


if __name__ == "__main__":
    main()
