#!/usr/bin/env python3
"""Offline graph compiler: compiles optimized ONNX models (PP-OCRv6_det_medium_opt, PP-OCRv6_rec_medium_opt,
ch_PP-LCNet_x1_0_textline_ori_cls_server_opt) into compact .r950m.json IR + 256-byte-aligned .r950m.bin weights
for our native VS 2022 C++20 + CUDA sm_50 engine.
"""
import json
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
from onnx import helper, numpy_helper


from .paths import COMPILED_DIR as OUT_DIR, OPT_DIR

# Activation enum (must match native/cuda_sm50/engine.cpp & kernels.cu)
ACT_NONE = 0
ACT_RELU = 1
ACT_GELU = 2
ACT_SILU = 3
ACT_HARDSWISH = 4
ACT_SIGMOID = 5

# Opcode enum (must match native/cuda_sm50/engine.cpp)
OP_CONV_1X1 = 1
OP_CONV_IM2COL = 2
OP_CONV_DEPTHWISE = 3
OP_CONV_TRANSPOSE_2X2 = 4
OP_LINEAR = 5
OP_VOCAB_ARGMAX_SOFTMAX = 6
OP_MHSA = 7
OP_LAYERNORM = 8
OP_MAXPOOL_2X2_SAME = 9
OP_AVGPOOL = 10
OP_GAP = 11
OP_RESIZE_NEAREST = 12
OP_CONCAT_C = 13
OP_ADD = 14
OP_MUL_CH = 15
OP_MUL_EW = 16
OP_ACT = 17
OP_SOFTMAX_LAST = 18
OP_NCHW_TO_BTC = 19
OP_BTC_ADD_NCHW_T = 20
OP_FLATTEN_2D = 21


class WeightPacker:
    """Packs float32 weights into a single 256-byte aligned binary buffer."""

    def __init__(self):
        self.chunks: List[bytes] = []
        self.offset = 0

    def add(self, arr: Optional[np.ndarray]) -> int:
        if arr is None:
            return -1
        a = np.ascontiguousarray(arr, dtype=np.float32)
        pad = (256 - (self.offset % 256)) % 256
        if pad:
            self.chunks.append(b"\x00" * pad)
            self.offset += pad
        off = self.offset
        raw = a.tobytes()
        self.chunks.append(raw)
        self.offset += len(raw)
        return off

    def to_bytes(self) -> bytes:
        return b"".join(self.chunks)


def compile_onnx_to_r950m(onnx_path: Path, out_prefix: Path, is_rec_argmax: bool = False) -> dict:
    model = onnx.load(str(onnx_path))
    g = model.graph
    nodes = list(g.node)
    inits = {t.name: numpy_helper.to_array(t).astype(np.float32) if t.data_type == 1 else numpy_helper.to_array(t)
             for t in g.initializer}

    # Build consumer map
    cons = defaultdict(list)
    for i, n in enumerate(nodes):
        for inp in n.input:
            if inp:
                cons[inp].append(i)

    consumed = set()
    ops: List[Dict[str, Any]] = []
    wp = WeightPacker()

    tensor_ids: Dict[str, int] = {}
    def tid(name: str) -> int:
        if name not in tensor_ids:
            tensor_ids[name] = len(tensor_ids)
        return tensor_ids[name]

    input_name = g.input[0].name
    input_tid = tid(input_name)

    def attrs_of(n) -> dict:
        out = {}
        for a in n.attribute:
            v = helper.get_attribute_value(a)
            if isinstance(v, bytes):
                v = v.decode()
            out[a.name] = v
        return out

    def match_gelu(start_tensor: str) -> Optional[Tuple[str, List[int]]]:
        """Match Div(x, sqrt2) -> Erf -> Add(1) -> Mul(x, add) -> Mul(0.5)."""
        c_list = cons.get(start_tensor, [])
        div_idx = None
        mul_idx = None
        for ci in c_list:
            if ci in consumed:
                continue
            op = nodes[ci].op_type
            if op == "Div" and nodes[ci].input[0] == start_tensor:
                div_idx = ci
            elif op == "Mul" and start_tensor in nodes[ci].input:
                mul_idx = ci
        if div_idx is None or mul_idx is None:
            return None
        c_div = cons.get(nodes[div_idx].output[0], [])
        if len(c_div) != 1 or nodes[c_div[0]].op_type != "Erf":
            return None
        erf_idx = c_div[0]
        c_erf = cons.get(nodes[erf_idx].output[0], [])
        if len(c_erf) != 1 or nodes[c_erf[0]].op_type != "Add":
            return None
        add_idx = c_erf[0]
        c_add = cons.get(nodes[add_idx].output[0], [])
        if len(c_add) != 1 or c_add[0] != mul_idx:
            return None
        c_mul = cons.get(nodes[mul_idx].output[0], [])
        if len(c_mul) != 1 or nodes[c_mul[0]].op_type != "Mul":
            return None
        mul2_idx = c_mul[0]
        return nodes[mul2_idx].output[0], [div_idx, erf_idx, add_idx, mul_idx, mul2_idx]

    def match_silu(start_tensor: str) -> Optional[Tuple[str, List[int]]]:
        """Match Sigmoid(x) -> Mul(x, sig)."""
        c_list = [ci for ci in cons.get(start_tensor, []) if ci not in consumed]
        if len(c_list) != 2:
            return None
        sig_idx = mul_idx = None
        for ci in c_list:
            if nodes[ci].op_type == "Sigmoid":
                sig_idx = ci
            elif nodes[ci].op_type == "Mul":
                mul_idx = ci
        if sig_idx is None or mul_idx is None:
            return None
        if nodes[sig_idx].output[0] in nodes[mul_idx].input:
            return nodes[mul_idx].output[0], [sig_idx, mul_idx]
        return None

    def match_hardswish(start_tensor: str) -> Optional[Tuple[str, List[int]]]:
        """Match HardSigmoid(x) -> Mul(x, hs)."""
        c_list = [ci for ci in cons.get(start_tensor, []) if ci not in consumed]
        if len(c_list) != 2:
            return None
        hs_idx = mul_idx = None
        for ci in c_list:
            if nodes[ci].op_type == "HardSigmoid":
                hs_idx = ci
            elif nodes[ci].op_type == "Mul":
                mul_idx = ci
        if hs_idx is None or mul_idx is None:
            return None
        if nodes[hs_idx].output[0] in nodes[mul_idx].input:
            return nodes[mul_idx].output[0], [hs_idx, mul_idx]
        return None

    def match_single_act(start_tensor: str) -> Tuple[int, str, List[int]]:
        """Try fusing GELU / SiLU / HardSwish / ReLU / Sigmoid consuming start_tensor exclusively."""
        m = match_gelu(start_tensor)
        if m is not None and len([ci for ci in cons[start_tensor] if ci not in consumed]) == 2:
            return ACT_GELU, m[0], m[1]
        m = match_silu(start_tensor)
        if m is not None:
            return ACT_SILU, m[0], m[1]
        m = match_hardswish(start_tensor)
        if m is not None:
            return ACT_HARDSWISH, m[0], m[1]
        c_list = [ci for ci in cons.get(start_tensor, []) if ci not in consumed]
        if len(c_list) == 1:
            ci = c_list[0]
            if nodes[ci].op_type == "Relu":
                return ACT_RELU, nodes[ci].output[0], [ci]
            if nodes[ci].op_type == "Sigmoid":
                return ACT_SIGMOID, nodes[ci].output[0], [ci]
        return ACT_NONE, start_tensor, []

    def try_fuse_residual_add(cur_out: str, act: int) -> Tuple[Optional[str], str, List[int]]:
        """If cur_out feeds ONLY an elementwise Add(other_ready, cur_out) and act == ACT_NONE (or safe post-act add),
        fuse the residual add into the conv/linear epilogue (only if other is already computed)."""
        c_list = [ci for ci in cons.get(cur_out, []) if ci not in consumed]
        if len(c_list) != 1:
            return None, cur_out, []
        ai = c_list[0]
        an = nodes[ai]
        if an.op_type != "Add":
            return None, cur_out, []
        other = an.input[1] if an.input[0] == cur_out else an.input[0]
        if other in inits:
            return None, cur_out, []
        # Only fuse if `other` is already produced (exists in tensor_ids)
        if other not in tensor_ids:
            return None, cur_out, []
        return other, an.output[0], [ai]

    def match_layernorm(idx: int) -> Optional[Tuple[dict, List[int]]]:
        """Match ReduceMean(-1) -> Sub -> Pow(2) -> ReduceMean(-1) -> Add(eps) -> Sqrt -> Div -> Mul(gamma) -> Add(beta)."""
        n = nodes[idx]
        if n.op_type != "ReduceMean":
            return None
        at = attrs_of(n)
        axes = list(at.get("axes", []))
        if axes != [-1]:
            return None
        if idx + 8 >= len(nodes):
            return None
        seq = [nodes[idx + k].op_type for k in range(9)]
        if seq != ["ReduceMean", "Sub", "Pow", "ReduceMean", "Add", "Sqrt", "Div", "Mul", "Add"]:
            return None
        x_name = n.input[0]
        eps = float(inits[nodes[idx + 4].input[1]].reshape(-1)[0])
        gamma = inits[nodes[idx + 7].input[1]].reshape(-1)
        beta = inits[nodes[idx + 8].input[1]].reshape(-1)
        out_name = nodes[idx + 8].output[0]
        op = {
            "op": OP_LAYERNORM,
            "name": f"LayerNorm_{idx}",
            "in": [tid(x_name)],
            "out": tid(out_name),
            "w_off": wp.add(gamma),
            "b_off": wp.add(beta),
            "params": {"dim": int(gamma.size), "eps": eps},
        }
        return op, list(range(idx, idx + 9))

    def match_mhsa(idx: int) -> Optional[Tuple[List[dict], List[int]]]:
        """Match LightSVTR Multi-Head Attention block starting at QKV MatMul [192, 576]."""
        n = nodes[idx]
        if n.op_type != "MatMul" or n.input[1] not in inits:
            return None
        w_qkv = inits[n.input[1]]
        if list(w_qkv.shape) != [192, 576]:
            return None
        # Expect: MatMul(0), Add(1), Reshape(2), Transpose(3), Slice/Squeeze Q(4,5), Mul(6), Add(7),
        # Slice/Squeeze K(8,9), Slice/Squeeze V(10,11), Transpose K(12), MatMul QK(13), Softmax(14),
        # MatMul AttnV(15), Transpose(16), Reshape(17), MatMul Proj(18), Add Proj(19)
        if idx + 19 >= len(nodes):
            return None
        if nodes[idx + 14].op_type != "Softmax" or nodes[idx + 18].op_type != "MatMul":
            return None
        x_name = n.input[0]
        b_qkv = inits[nodes[idx + 1].input[1]].reshape(-1)
        reshape_shape = inits[nodes[idx + 2].input[1]].tolist()
        num_heads = int(reshape_shape[3])
        head_dim = int(reshape_shape[4])
        q_scale = float(inits[nodes[idx + 6].input[1]].reshape(-1)[0])
        w_proj = inits[nodes[idx + 18].input[1]]
        b_proj = inits[nodes[idx + 19].input[1]].reshape(-1)
        out_name = nodes[idx + 19].output[0]
        used_idx = list(range(idx, idx + 20))

        # Check trailing residual Add
        res_name = None
        c_list = [ci for ci in cons.get(out_name, []) if ci not in consumed and ci not in used_idx]
        if len(c_list) == 1 and nodes[c_list[0]].op_type == "Add":
            ai = c_list[0]
            other = nodes[ai].input[1] if nodes[ai].input[0] == out_name else nodes[ai].input[0]
            if other in tensor_ids:
                res_name = other
                out_name = nodes[ai].output[0]
                used_idx.append(ai)

        qkv_tmp = f"__mhsa_qkv_{idx}"
        attn_tmp = f"__mhsa_attn_{idx}"
        sub_ops = [
            {
                "op": OP_LINEAR,
                "name": f"MHSA_QKV_{idx}",
                "in": [tid(x_name)],
                "out": tid(qkv_tmp),
                "w_off": wp.add(w_qkv),
                "b_off": wp.add(b_qkv),
                "params": {"in_dim": 192, "out_dim": 576, "act": ACT_NONE, "has_res": 0},
            },
            {
                "op": OP_MHSA,
                "name": f"MHSA_Core_{idx}",
                "in": [tid(qkv_tmp)],
                "out": tid(attn_tmp),
                "w_off": -1,
                "b_off": -1,
                "params": {"num_heads": num_heads, "head_dim": head_dim, "scale": q_scale},
            },
            {
                "op": OP_LINEAR,
                "name": f"MHSA_Proj_{idx}",
                "in": [tid(attn_tmp)] + ([tid(res_name)] if res_name else []),
                "out": tid(out_name),
                "w_off": wp.add(w_proj),
                "b_off": wp.add(b_proj),
                "params": {"in_dim": 192, "out_dim": 192, "act": ACT_NONE, "has_res": 1 if res_name else 0},
            },
        ]
        return sub_ops, used_idx

    # Main topological translation loop
    i = 0
    while i < len(nodes):
        if i in consumed:
            i += 1
            continue
        n = nodes[i]
        op_t = n.op_type

        # 1. LayerNorm fusion
        if op_t == "ReduceMean":
            ln = match_layernorm(i)
            if ln is not None:
                ops.append(ln[0])
                consumed.update(ln[1])
                i += 1
                continue
            # Otherwise GAP ReduceMean(axes=(2,3))
            at = attrs_of(n)
            assert list(at.get("axes", [])) == [2, 3], f"Unexpected ReduceMean axes: {at}"
            ops.append({
                "op": OP_GAP,
                "name": f"GAP_{i}",
                "in": [tid(n.input[0])],
                "out": tid(n.output[0]),
                "w_off": -1,
                "b_off": -1,
                "params": {},
            })
            consumed.add(i)
            i += 1
            continue

        if op_t == "GlobalAveragePool":
            ops.append({
                "op": OP_GAP,
                "name": f"GAP_{i}",
                "in": [tid(n.input[0])],
                "out": tid(n.output[0]),
                "w_off": -1,
                "b_off": -1,
                "params": {},
            })
            consumed.add(i)
            i += 1
            continue

        # 2. MHSA fusion (Rec SVTR neck)
        if op_t == "MatMul":
            mhsa = match_mhsa(i)
            if mhsa is not None:
                ops.extend(mhsa[0])
                consumed.update(mhsa[1])
                i += 1
                continue

            # Standard Linear: MatMul(X, W) [+ Add(bias)] [+ Act] [+ Res] OR Vocab 18,710 Classifier!
            w = inits[n.input[1]]
            in_dim, out_dim = int(w.shape[0]), int(w.shape[1])
            b = None
            cur_out = n.output[0]
            used = [i]

            c_list = [ci for ci in cons.get(cur_out, []) if ci not in consumed]
            if len(c_list) == 1 and nodes[c_list[0]].op_type == "Add":
                ai = c_list[0]
                other = nodes[ai].input[1] if nodes[ai].input[0] == cur_out else nodes[ai].input[0]
                if other in inits and inits[other].size == out_dim:
                    b = inits[other].reshape(out_dim)
                    cur_out = nodes[ai].output[0]
                    used.append(ai)

            # Check if this is the Rec 18,710-vocab Softmax classifier!
            c_after = [ci for ci in cons.get(cur_out, []) if ci not in consumed]
            if is_rec_argmax and out_dim > 1000 and len(c_after) == 1 and nodes[c_after[0]].op_type == "Softmax":
                sm_i = c_after[0]
                used.append(sm_i)
                # Pack W transposed as [out_dim, in_dim] or keep [in_dim, out_dim] for cuBLAS
                ops.append({
                    "op": OP_VOCAB_ARGMAX_SOFTMAX,
                    "name": f"FusedVocabArgMax_{i}",
                    "in": [tid(n.input[0])],
                    "out": tid(nodes[sm_i].output[0]),
                    "w_off": wp.add(w),
                    "b_off": wp.add(b if b is not None else np.zeros(out_dim, dtype=np.float32)),
                    "params": {"in_dim": in_dim, "vocab_size": out_dim},
                })
                consumed.update(used)
                i += 1
                continue

            act, cur_out, act_idx = match_single_act(cur_out)
            used.extend(act_idx)
            res_name, cur_out, res_idx = try_fuse_residual_add(cur_out, act)
            used.extend(res_idx)
            ops.append({
                "op": OP_LINEAR,
                "name": f"Linear_{i}",
                "in": [tid(n.input[0])] + ([tid(res_name)] if res_name else []),
                "out": tid(cur_out),
                "w_off": wp.add(w),
                "b_off": wp.add(b),
                "params": {"in_dim": in_dim, "out_dim": out_dim, "act": act, "has_res": 1 if res_name else 0},
            })
            consumed.update(used)
            i += 1
            continue

        # 3. Conv (1x1 / Depthwise / General im2col) + fused Act + optional Residual
        if op_t == "Conv":
            at = attrs_of(n)
            w = inits[n.input[1]]
            b = inits[n.input[2]].reshape(-1) if (len(n.input) >= 3 and n.input[2]) else None
            cout, cin_g, kh, kw = [int(x) for x in w.shape]
            group = int(at.get("group", 1))
            cin = cin_g * group
            sh, sw = [int(x) for x in at.get("strides", [1, 1])]
            pads = [int(x) for x in at.get("pads", [0, 0, 0, 0])]
            auto_pad = at.get("auto_pad", "")
            same_upper = 1 if auto_pad == "SAME_UPPER" else 0
            if same_upper:
                ph = (kh - 1) // 2
                pw = (kw - 1) // 2
            else:
                ph, pw = pads[0], pads[1]

            cur_out = n.output[0]
            used = [i]
            act, cur_out, act_idx = match_single_act(cur_out)
            used.extend(act_idx)
            res_name, cur_out, res_idx = try_fuse_residual_add(cur_out, act)
            used.extend(res_idx)

            if group == 1 and kh == 1 and kw == 1 and sh == 1 and sw == 1 and ph == 0 and pw == 0:
                opcode = OP_CONV_1X1
            elif group == cin and group == cout:
                opcode = OP_CONV_DEPTHWISE
            else:
                assert group == 1, f"Unsupported grouped conv: group={group}, cin={cin}, cout={cout}"
                opcode = OP_CONV_IM2COL

            ops.append({
                "op": opcode,
                "name": f"Conv_{kh}x{kw}_g{group}_{i}",
                "in": [tid(n.input[0])] + ([tid(res_name)] if res_name else []),
                "out": tid(cur_out),
                "w_off": wp.add(w),
                "b_off": wp.add(b),
                "params": {
                    "cin": cin, "cout": cout, "kh": kh, "kw": kw,
                    "sh": sh, "sw": sw, "ph": ph, "pw": pw,
                    "group": group, "act": act, "has_res": 1 if res_name else 0,
                    "extra": same_upper,
                },
            })
            consumed.update(used)
            i += 1
            continue

        # 4. ConvTranspose (2x2 stride 2 in Det)
        if op_t == "ConvTranspose":
            at = attrs_of(n)
            w = inits[n.input[1]]  # [Cin, Cout, Kh, Kw]
            cin, cout, kh, kw = [int(x) for x in w.shape]
            b = inits[n.input[2]].reshape(-1) if (len(n.input) >= 3 and n.input[2]) else None
            cur_out = n.output[0]
            used = [i]
            # Check trailing constant bias Add
            c_list = [ci for ci in cons.get(cur_out, []) if ci not in consumed]
            if b is None and len(c_list) == 1 and nodes[c_list[0]].op_type == "Add":
                ai = c_list[0]
                other = nodes[ai].input[1] if nodes[ai].input[0] == cur_out else nodes[ai].input[0]
                if other in inits and inits[other].size == cout:
                    b = inits[other].reshape(cout)
                    cur_out = nodes[ai].output[0]
                    used.append(ai)
            act, cur_out, act_idx = match_single_act(cur_out)
            used.extend(act_idx)
            ops.append({
                "op": OP_CONV_TRANSPOSE_2X2,
                "name": f"ConvTranspose2x2_{i}",
                "in": [tid(n.input[0])],
                "out": tid(cur_out),
                "w_off": wp.add(w),
                "b_off": wp.add(b),
                "params": {"cin": cin, "cout": cout, "act": act},
            })
            consumed.update(used)
            i += 1
            continue

        # 5. Pooling / Resize / Concat / Elementwise / Softmax
        if op_t == "MaxPool":
            ops.append({
                "op": OP_MAXPOOL_2X2_SAME,
                "name": f"MaxPool_{i}",
                "in": [tid(n.input[0])],
                "out": tid(n.output[0]),
                "w_off": -1, "b_off": -1, "params": {},
            })
            consumed.add(i); i += 1; continue

        if op_t == "AveragePool":
            at = attrs_of(n)
            ks = [int(x) for x in at["kernel_shape"]]
            st = [int(x) for x in at["strides"]]
            ops.append({
                "op": OP_AVGPOOL,
                "name": f"AvgPool_{i}",
                "in": [tid(n.input[0])],
                "out": tid(n.output[0]),
                "w_off": -1, "b_off": -1,
                "params": {"kh": ks[0], "kw": ks[1], "sh": st[0], "sw": st[1]},
            })
            consumed.add(i); i += 1; continue

        if op_t == "Resize":
            scales = inits[n.input[2]].tolist()
            ops.append({
                "op": OP_RESIZE_NEAREST,
                "name": f"Resize_{i}",
                "in": [tid(n.input[0])],
                "out": tid(n.output[0]),
                "w_off": -1, "b_off": -1,
                "params": {"scale_h": int(round(scales[2])), "scale_w": int(round(scales[3]))},
            })
            consumed.add(i); i += 1; continue

        if op_t == "Concat":
            at = attrs_of(n)
            axis = int(at.get("axis", 1))
            if axis == 1:
                ops.append({
                    "op": OP_CONCAT_C,
                    "name": f"ConcatC_{i}",
                    "in": [tid(x) for x in n.input],
                    "out": tid(n.output[0]),
                    "w_off": -1, "b_off": -1, "params": {},
                })
                consumed.add(i); i += 1; continue
            # Shape-calculation Concat (axis==0) is skipped as part of Reshape scaffolding
            consumed.add(i); i += 1; continue

        if op_t == "Add":
            ops.append({
                "op": OP_ADD,
                "name": f"Add_{i}",
                "in": [tid(n.input[0]), tid(n.input[1])],
                "out": tid(n.output[0]),
                "w_off": -1, "b_off": -1, "params": {},
            })
            consumed.add(i); i += 1; continue

        if op_t == "Mul":
            # Check constant scalar Mul (e.g. dropout scale 0.8 in cls_server)
            if n.input[1] in inits and inits[n.input[1]].size == 1:
                scale_val = float(inits[n.input[1]].reshape(-1)[0])
                ops.append({
                    "op": OP_MUL_EW,
                    "name": f"MulScalar_{i}",
                    "in": [tid(n.input[0])],
                    "out": tid(n.output[0]),
                    "w_off": -1, "b_off": -1,
                    "params": {"scale": scale_val},
                })
                consumed.add(i); i += 1; continue
            if n.input[0] in inits and inits[n.input[0]].size == 1:
                scale_val = float(inits[n.input[0]].reshape(-1)[0])
                ops.append({
                    "op": OP_MUL_EW,
                    "name": f"MulScalar_{i}",
                    "in": [tid(n.input[1])],
                    "out": tid(n.output[0]),
                    "w_off": -1, "b_off": -1,
                    "params": {"scale": scale_val},
                })
                consumed.add(i); i += 1; continue
            # In LCNetV4 SE-blocks: Mul(feat[B,C,H,W], gate[B,C,1,1])
            ops.append({
                "op": OP_MUL_CH,
                "name": f"MulSE_{i}",
                "in": [tid(n.input[0]), tid(n.input[1])],
                "out": tid(n.output[0]),
                "w_off": -1, "b_off": -1, "params": {},
            })
            consumed.add(i); i += 1; continue

        if op_t in ("Relu", "Sigmoid", "HardSigmoid"):
            act_code = ACT_RELU if op_t == "Relu" else (ACT_SIGMOID if op_t == "Sigmoid" else ACT_HARDSWISH)
            if op_t == "HardSigmoid":
                # Standalone HardSigmoid (SE gate in LCNetV4: HardSigmoid(1x1 conv out) -> Mul)
                act_code = 6  # ACT_HARDSIGMOID
            ops.append({
                "op": OP_ACT,
                "name": f"Act_{op_t}_{i}",
                "in": [tid(n.input[0])],
                "out": tid(n.output[0]),
                "w_off": -1, "b_off": -1,
                "params": {"act": act_code},
            })
            consumed.add(i); i += 1; continue

        if op_t == "Softmax":
            ops.append({
                "op": OP_SOFTMAX_LAST,
                "name": f"Softmax_{i}",
                "in": [tid(n.input[0])],
                "out": tid(n.output[0]),
                "w_off": -1, "b_off": -1, "params": {},
            })
            consumed.add(i); i += 1; continue

        # 6. Rec SVTR neck entry: Shape/Slice/Squeeze/Shape/Slice/Concat/Reshape/Transpose -> OP_NCHW_TO_BTC
        if op_t == "Shape" and i + 7 < len(nodes) and nodes[i + 6].op_type == "Reshape" and nodes[i + 7].op_type == "Transpose":
            src_tensor = n.input[0]
            out_tensor = nodes[i + 7].output[0]
            ops.append({
                "op": OP_NCHW_TO_BTC,
                "name": f"NCHW_to_BTC_{i}",
                "in": [tid(src_tensor)],
                "out": tid(out_tensor),
                "w_off": -1, "b_off": -1, "params": {},
            })
            consumed.update(range(i, i + 8))
            i += 8
            continue

        # 7. Rec SVTR neck exit: Reshape/Unsqueeze/Concat/Reshape/Transpose/Add(swish0)/Squeeze/Transpose -> OP_BTC_ADD_NCHW_T
        if op_t == "Reshape" and i + 7 < len(nodes) and nodes[i + 5].op_type == "Add" and nodes[i + 7].op_type == "Transpose":
            btc_in = nodes[i + 3].input[0]
            add_n = nodes[i + 5]
            nchw_other = add_n.input[1] if add_n.input[0] == nodes[i + 4].output[0] else add_n.input[0]
            out_tensor = nodes[i + 7].output[0]
            ops.append({
                "op": OP_BTC_ADD_NCHW_T,
                "name": f"BTC_Add_NCHW_T_{i}",
                "in": [tid(btc_in), tid(nchw_other)],
                "out": tid(out_tensor),
                "w_off": -1, "b_off": -1, "params": {},
            })
            consumed.update(range(i, i + 8))
            i += 8
            continue

        # 8. Cls tail flatten: Shape -> Slice -> Concat -> Reshape([B, 1280]) -> OP_FLATTEN_2D
        if op_t == "Shape" and i + 3 < len(nodes) and nodes[i + 3].op_type == "Reshape":
            src_tensor = n.input[0]
            out_tensor = nodes[i + 3].output[0]
            ops.append({
                "op": OP_FLATTEN_2D,
                "name": f"Flatten2D_{i}",
                "in": [tid(src_tensor)],
                "out": tid(out_tensor),
                "w_off": -1, "b_off": -1, "params": {},
            })
            consumed.update(range(i, i + 4))
            i += 4
            continue

        raise NotImplementedError(f"Unhandled ONNX node #{i} ({op_t}) in {onnx_path.name}: in={list(n.input)} out={list(n.output)}")

    output_name = g.output[0].name
    output_tid = tid(output_name)

    # Extract embedded character dictionary if present (for Rec)
    chars = None
    for prop in model.metadata_props:
        if prop.key == "character":
            chars = prop.value.splitlines()

    ir = {
        "model_name": onnx_path.name,
        "num_tensors": len(tensor_ids),
        "input_tid": input_tid,
        "output_tid": output_tid,
        "is_rec_argmax": is_rec_argmax,
        "weights_bytes": wp.offset,
        "ops": ops,
    }
    if chars is not None:
        ir["character_list"] = chars

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = Path(str(out_prefix) + ".r950m.json")
    bin_path = Path(str(out_prefix) + ".r950m.bin")
    json_path.write_text(json.dumps(ir, indent=2), encoding="utf-8")
    bin_path.write_bytes(wp.to_bytes())

    print(
        f"[COMPILED] {onnx_path.name}: {len(nodes)} ONNX nodes -> {len(ops)} fused native ops, "
        f"{len(tensor_ids)} tensors, weights={wp.offset / 1e6:.2f} MB -> {json_path.name}"
    )
    return ir


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    compile_onnx_to_r950m(OPT_DIR / "PP-OCRv6_det_medium_opt.onnx", OUT_DIR / "det_medium", is_rec_argmax=False)
    compile_onnx_to_r950m(OPT_DIR / "PP-OCRv6_rec_medium_opt.onnx", OUT_DIR / "rec_medium", is_rec_argmax=True)
    compile_onnx_to_r950m(OPT_DIR / "ch_PP-LCNet_x1_0_textline_ori_cls_server_opt.onnx", OUT_DIR / "cls_server", is_rec_argmax=False)


if __name__ == "__main__":
    main()
