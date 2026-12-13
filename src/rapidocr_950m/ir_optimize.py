#!/usr/bin/env python3
"""Offline algebraic IR optimization passes for RapidOCR-950M (.r950m.json/.bin).

Pass 1 (L0 Exact): Algebraic dead-channel folding (max|W| < 1e-4) + aligned-8 padding +
                   OP_GATHER_C / OP_SCATTER_ADD_C compaction for extreme sparse stages.
Pass 2 (Bimodal):  Bimodal spectral-gap dead-neuron folding (||Wa|| * ||Wb|| < imp_thresh * max).
"""
import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .paths import COMPILED_DIR

OP_CONV_1X1 = 1
OP_GATHER_C = 22
OP_SCATTER_ADD_C = 23


class WeightPacker:
    def __init__(self) -> None:
        self.chunks: List[bytes] = []
        self.offset = 0

    def add_f32(self, arr: Optional[np.ndarray]) -> int:
        if arr is None:
            return -1
        a = np.ascontiguousarray(arr, dtype=np.float32)
        off = self.offset
        raw = a.tobytes()
        pad = (256 - (len(raw) % 256)) % 256
        self.chunks.append(raw + b"\x00" * pad)
        self.offset += len(raw) + pad
        return off

    def add_i32(self, arr: np.ndarray) -> int:
        a = np.ascontiguousarray(arr, dtype=np.int32)
        off = self.offset
        raw = a.tobytes()
        pad = (256 - (len(raw) % 256)) % 256
        self.chunks.append(raw + b"\x00" * pad)
        self.offset += len(raw) + pad
        return off

    def to_bytes(self) -> bytes:
        return b"".join(self.chunks)


def apply_act_np(v: np.ndarray, act: int) -> np.ndarray:
    x = v.astype(np.float64)
    if act == 0:
        return x
    if act == 1:  # RELU
        return np.maximum(x, 0.0)
    if act == 2:  # GELU
        from math import erf
        vec_erf = np.vectorize(erf)
        return 0.5 * x * (1.0 + vec_erf(x * 0.7071067811865475))
    if act == 3:  # SILU
        return x / (1.0 + np.exp(-x))
    if act == 4:  # HARDSWISH
        return x * np.clip(x * (1.0 / 6.0) + 0.5, 0.0, 1.0)
    if act == 5:  # SIGMOID
        return 1.0 / (1.0 + np.exp(-x))
    if act == 6:  # HARDSIGMOID
        return np.clip(x * (1.0 / 6.0) + 0.5, 0.0, 1.0)
    return x


def _align8(n: int, cap: int) -> int:
    if n <= 0:
        return min(8, cap)
    return min(cap, ((n + 7) // 8) * 8)


def _load_op_weights(op: dict, raw: bytes) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load (w, b) as float32 numpy arrays using exact byte lengths from op metadata."""
    t = op["op"]
    p = op["params"]
    w = None
    b = None
    if op["w_off"] >= 0:
        if t == OP_CONV_1X1:
            cnt = p["cout"] * p["cin"]
            w = np.frombuffer(raw, np.float32, count=cnt, offset=op["w_off"]).reshape(p["cout"], p["cin"]).copy()
        elif t == 2:  # CONV_IM2COL
            cnt = p["cout"] * p["cin"] * p["kh"] * p["kw"]
            w = np.frombuffer(raw, np.float32, count=cnt, offset=op["w_off"]).copy()
        elif t == 3:  # CONV_DEPTHWISE
            cnt = p["cout"] * p["kh"] * p["kw"]
            w = np.frombuffer(raw, np.float32, count=cnt, offset=op["w_off"]).copy()
        elif t == 4:  # CONV_TRANSPOSE_2X2
            cnt = p["cin"] * p["cout"] * 4
            w = np.frombuffer(raw, np.float32, count=cnt, offset=op["w_off"]).copy()
        elif t == 5:  # LINEAR
            cnt = p["in_dim"] * p["out_dim"]
            w = np.frombuffer(raw, np.float32, count=cnt, offset=op["w_off"]).copy()
        elif t == 6:  # VOCAB_ARGMAX_SOFTMAX
            cnt = p["in_dim"] * p["vocab_size"]
            w = np.frombuffer(raw, np.float32, count=cnt, offset=op["w_off"]).copy()
        elif t == 8:  # LAYERNORM
            cnt = p["dim"]
            w = np.frombuffer(raw, np.float32, count=cnt, offset=op["w_off"]).copy()
        elif t == OP_GATHER_C:
            cnt = p["cout"]
            w = np.frombuffer(raw, np.int32, count=cnt, offset=op["w_off"]).copy()
        elif t == OP_SCATTER_ADD_C:
            cnt = p["cout"]
            w = np.frombuffer(raw, np.int32, count=cnt, offset=op["w_off"]).copy()
        else:
            raise ValueError(f"Unexpected w_off on op type {t}: {op}")

    if op["b_off"] >= 0:
        if t in (1, 2, 3, 4, OP_SCATTER_ADD_C):
            cnt = p["cout"]
        elif t == 5:
            cnt = p["out_dim"]
        elif t == 6:
            cnt = p["vocab_size"]
        elif t == 8:
            cnt = p["dim"]
        else:
            raise ValueError(f"Unexpected b_off on op type {t}: {op}")
        b = np.frombuffer(raw, np.float32, count=cnt, offset=op["b_off"]).copy()
    return w, b


def compact_ir_dead_channels(
    in_prefix: Path,
    out_prefix: Path,
    dead_eps: float = 1e-4,
    dead_imp: float = 0.0,
    io_compact_thresh: float = 0.72,
) -> dict:
    """Apply exact or bimodal algebraic dead-channel compaction to a compiled .r950m model."""
    ir = json.loads(Path(str(in_prefix) + ".r950m.json").read_text(encoding="utf-8"))
    raw = Path(str(in_prefix) + ".r950m.bin").read_bytes()
    ops = ir["ops"]

    # Decode all ops into mutable (op_dict, w_arr, b_arr)
    items = []
    for o in ops:
        w, b = _load_op_weights(o, raw)
        items.append([json.loads(json.dumps(o)), w, b])

    use_cnt: Dict[int, int] = {}
    for o, _, _ in items:
        for t in o["in"]:
            use_cnt[t] = use_cnt.get(t, 0) + 1

    next_tid = int(ir["num_tensors"])
    def alloc_tid() -> int:
        nonlocal next_tid
        t = next_tid
        next_tid += 1
        return t

    # Step 1: Fold dead hidden channels in single-consumer FFN pairs A(1x1) -> B(1x1)
    hidden_saved = 0
    hidden_orig = 0
    i = 0
    while i < len(items) - 1:
        oa, wa, ba = items[i]
        ob, wb, bb = items[i + 1]
        if (
            oa["op"] == OP_CONV_1X1
            and ob["op"] == OP_CONV_1X1
            and oa["params"].get("has_res", 0) == 0
            and ob["in"][0] == oa["out"]
            and use_cnt.get(oa["out"], 0) == 1
        ):
            cin = oa["params"]["cin"]
            mid = oa["params"]["cout"]
            cout = ob["params"]["cout"]
            act_a = oa["params"].get("act", 0)
            hidden_orig += mid

            dead = (np.max(np.abs(wa), axis=1) < dead_eps) | (np.max(np.abs(wb), axis=0) < dead_eps)
            if dead_imp > 0.0:
                imp = np.linalg.norm(wa, axis=1) * np.linalg.norm(wb, axis=0)
                mx = float(np.max(imp)) if imp.size else 1.0
                dead = dead | (imp < dead_imp * mx)

            alive_idx = np.where(~dead)[0]
            dead_idx = np.where(dead)[0]
            pad_mid = _align8(len(alive_idx), mid)

            if pad_mid < mid and len(dead_idx) > 0:
                # Exact constant contribution of dead hidden channels folded into b_b!
                ba_full = ba if ba is not None else np.zeros((mid,), dtype=np.float32)
                c_dead = apply_act_np(ba_full[dead_idx], act_a)  # float64
                delta_bb = (wb[:, dead_idx].astype(np.float64) @ c_dead).astype(np.float32)
                if bb is None:
                    bb = delta_bb
                else:
                    bb = (bb.astype(np.float64) + (wb[:, dead_idx].astype(np.float64) @ c_dead)).astype(np.float32)

                wa_new = np.zeros((pad_mid, cin), dtype=np.float32)
                ba_new = np.zeros((pad_mid,), dtype=np.float32)
                wb_new = np.zeros((cout, pad_mid), dtype=np.float32)
                if len(alive_idx) > 0:
                    wa_new[: len(alive_idx), :] = wa[alive_idx, :]
                    ba_new[: len(alive_idx)] = ba_full[alive_idx]
                    wb_new[:, : len(alive_idx)] = wb[:, alive_idx]

                oa["params"]["cout"] = pad_mid
                ob["params"]["cin"] = pad_mid
                items[i][1] = wa_new
                items[i][2] = ba_new if ba is not None else None
                items[i + 1][1] = wb_new
                items[i + 1][2] = bb
                hidden_saved += (mid - pad_mid)
        i += 1

    # Step 2: Compact extreme dead input/output channels via OP_GATHER_C / OP_SCATTER_ADD_C
    # Only on large 1x1 convs (Cin*Cout >= 128*256) where alive_ratio <= io_compact_thresh
    new_items = []
    io_compacted = 0
    for o, w, b in items:
        if o["op"] == OP_CONV_1X1 and o["params"]["cin"] * o["params"]["cout"] >= 128 * 256:
            cin = o["params"]["cin"]
            cout = o["params"]["cout"]
            act = o["params"].get("act", 0)
            has_res = o["params"].get("has_res", 0)

            # 2a. Input compaction (OP_GATHER_C)
            in_alive = np.where(np.max(np.abs(w), axis=0) >= dead_eps)[0]
            pad_in = _align8(len(in_alive), cin)
            if pad_in <= int(cin * io_compact_thresh) and pad_in < cin:
                g_tid = alloc_tid()
                idx_arr = np.full((pad_in,), -1, dtype=np.int32)
                if len(in_alive) > 0:
                    idx_arr[: len(in_alive)] = in_alive.astype(np.int32)
                g_op = {
                    "op": OP_GATHER_C,
                    "name": f"GatherC_{o['name']}",
                    "in": [o["in"][0]],
                    "out": g_tid,
                    "w_off": -1,
                    "b_off": -1,
                    "params": {"cin": cin, "cout": pad_in},
                }
                new_items.append([g_op, idx_arr, None])

                w_new = np.zeros((cout, pad_in), dtype=np.float32)
                if len(in_alive) > 0:
                    w_new[:, : len(in_alive)] = w[:, in_alive]
                w = w_new
                o["in"][0] = g_tid
                o["params"]["cin"] = pad_in
                cin = pad_in
                io_compacted += 1

            # 2b. Output compaction (OP_SCATTER_ADD_C) when act == 0 && has_res == 1
            if act == 0 and has_res == 1:
                out_alive = np.where(np.max(np.abs(w), axis=1) >= dead_eps)[0]
                pad_out = _align8(len(out_alive), cout)
                if pad_out <= int(cout * io_compact_thresh) and pad_out < cout:
                    c_tid = alloc_tid()
                    orig_out = o["out"]
                    res_tid = o["in"][1]

                    w_new = np.zeros((pad_out, cin), dtype=np.float32)
                    if len(out_alive) > 0:
                        w_new[: len(out_alive), :] = w[out_alive, :]

                    # Compact conv produces raw matmul output (no bias, no res); scatter_add fuses bias + res!
                    o_compact = json.loads(json.dumps(o))
                    o_compact["in"] = [o["in"][0]]
                    o_compact["out"] = c_tid
                    o_compact["params"]["cout"] = pad_out
                    o_compact["params"]["has_res"] = 0
                    new_items.append([o_compact, w_new, None])

                    rev_map = np.full((cout,), -1, dtype=np.int32)
                    for k, oc in enumerate(out_alive):
                        rev_map[int(oc)] = k
                    s_op = {
                        "op": OP_SCATTER_ADD_C,
                        "name": f"ScatterAddC_{o['name']}",
                        "in": [c_tid, res_tid],
                        "out": orig_out,
                        "w_off": -1,
                        "b_off": -1,
                        "params": {"cin": pad_out, "cout": cout},
                    }
                    new_items.append([s_op, rev_map, b])
                    io_compacted += 1
                    continue

        new_items.append([o, w, b])

    # Repack weights cleanly
    wp = WeightPacker()
    final_ops = []
    for o, w, b in new_items:
        if w is not None:
            if w.dtype == np.int32:
                o["w_off"] = wp.add_i32(w)
            else:
                o["w_off"] = wp.add_f32(w)
        else:
            o["w_off"] = -1
        o["b_off"] = wp.add_f32(b) if b is not None else -1
        final_ops.append(o)

    out_ir = dict(ir)
    out_ir["num_tensors"] = next_tid
    out_ir["weights_bytes"] = wp.offset
    out_ir["ops"] = final_ops

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out_prefix) + ".r950m.json").write_text(json.dumps(out_ir, indent=2), encoding="utf-8")
    Path(str(out_prefix) + ".r950m.bin").write_bytes(wp.to_bytes())

    print(
        f"[IR-OPT] {in_prefix.name} -> {out_prefix.name}: "
        f"ops {len(ops)}->{len(final_ops)}, hidden_dead={hidden_saved}/{hidden_orig}, "
        f"io_compacted={io_compacted}, weights {len(raw)/1e6:.2f}->{wp.offset/1e6:.2f} MB"
    )
    return out_ir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["exact", "bimodal"], default="exact")
    ap.add_argument("--dead-eps", type=float, default=1e-4)
    ap.add_argument("--dead-imp", type=float, default=0.01)
    args = ap.parse_args()

    suffix = "l0_compact" if args.mode == "exact" else "bimodal"
    imp = 0.0 if args.mode == "exact" else args.dead_imp
    for nm in ["det_medium", "rec_medium", "cls_server"]:
        compact_ir_dead_channels(
            COMPILED_DIR / nm,
            COMPILED_DIR / f"{nm}_{suffix}",
            dead_eps=args.dead_eps,
            dead_imp=imp,
        )


if __name__ == "__main__":
    main()
