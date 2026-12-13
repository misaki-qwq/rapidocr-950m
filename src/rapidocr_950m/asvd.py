#!/usr/bin/env python3
"""Independent-Calibration Cholesky-Whitened Activation-Aware SVD (ASVD) for RapidOCR-950M.

Zero test-set leakage: generates a completely independent synthetic calibration corpus at
<CACHE_DIR>/calib/ (seed=99999) and applies closed-form whitened SVD +
sensitivity-guided rank allocation + closed-form bias recalibration to PP-OCRv6_medium 1x1 convs.
"""
import argparse
import heapq
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper
from PIL import Image, ImageDraw, ImageFont

from rapidocr_950m.ir_optimize import (
    COMPILED_DIR,
    OP_CONV_1X1,
    WeightPacker,
    _align8,
    _load_op_weights,
    apply_act_np,
)

from .paths import CALIB_DIR, OPT_DIR

# Completely independent synthetic calibration vocabulary (never reads benchmark dataset!)
CALIB_CORPUS = [
    "深度神经网络矩阵低秩分解算法验证报告2026年12月",
    "NVIDIA Maxwell GM107 CUDA 12.9 SGEMM Kernel Benchmark",
    "财务结算单号:INV-20260891 金额￥18,450.75元 税率13%",
    "The quick brown fox jumps over the lazy dog 0123456789",
    "人工智能推理引擎延迟优化与显存复用技术白皮书",
    "HTTP/2.0 200 OK Content-Type: application/json; charset=utf-8",
    "上海浦东新区张江高科技园区科苑路888号A座1205室",
    "RMSE=0.00241, PSNR=42.8dB, Throughput=1,104.1 GFLOP/s",
    "合同编号：HT-2026-BJ-04928 甲方：星云科技有限公司",
    "PyTorch / ONNX / CUDA Driver API cuGraphLaunch Latency",
    "一二三四五六七八九十百千万亿零壹贰叁肆伍陆柒捌玖拾",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz",
    "联系电话：138-0013-8000 邮箱：support@example-cloud.org",
    "卷积神经网络深度可分离卷积与Winograd快速变换原理",
    "Order #8849201 | Qty: 42 | Unit: $129.99 | Total: $5,459.58",
    "中华人民共和国国家标准 GB/T 35273-2020 信息安全技术",
    "Fast Fourier Transform & Cholesky Factorization L*L^T = C",
    "北京海淀区中关村南大街5号 邮编100081 传真010-62780000",
    "温度监测：68.5°C 功耗：45.2W 频率：1124MHz 显存：1380MiB",
    "Warning: Buffer alignment must be a multiple of 256 bytes!",
]


def _find_fonts() -> List[str]:
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\consola.ttf",
    ]
    found = [p for p in candidates if Path(p).exists()]
    if not found:
        raise FileNotFoundError("No Windows system fonts found for independent calibration synthesis")
    return found


def generate_calib_rec_batches(n_lines: int = 192, seed: int = 99999) -> List[np.ndarray]:
    """Synthesize independent Rec calibration batches [B=6, 3, 48, W] (seed=99999)."""
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    fonts = _find_fonts()
    crops: List[np.ndarray] = []

    for i in range(n_lines):
        base = CALIB_CORPUS[i % len(CALIB_CORPUS)]
        # Random slice/combination to diversify lengths (short 4 chars -> long 48 chars)
        if rng.random() < 0.45:
            s0 = int(rng.integers(0, max(1, len(base) - 5)))
            ln = int(rng.integers(4, min(len(base) - s0, 22) + 1))
            txt = base[s0 : s0 + ln]
        else:
            txt = base
        f_path = fonts[int(rng.integers(0, len(fonts)))]
        # Use CJK-capable font when text has non-ASCII
        if any(ord(ch) > 127 for ch in txt):
            cjk = [p for p in fonts if any(k in p.lower() for k in ("msyh", "simhei", "simsun"))]
            if cjk:
                f_path = cjk[int(rng.integers(0, len(cjk)))]
        fsize = int(rng.integers(20, 36))
        font = ImageFont.truetype(f_path, fsize)

        bg_val = int(rng.integers(220, 256))
        fg_val = int(rng.integers(0, 65))
        tmp_img = Image.new("RGB", (1400, 80), (bg_val, bg_val, bg_val))
        dr = ImageDraw.Draw(tmp_img)
        bbox = dr.textbbox((8, 8), txt, font=font)
        tw = max(32, min(1350, bbox[2] - bbox[0] + 16))
        th = max(24, min(72, bbox[3] - bbox[1] + 12))
        img = Image.new("RGB", (tw, th), (bg_val, bg_val, bg_val))
        ImageDraw.Draw(img).text((8 - bbox[0], 6 - bbox[1]), txt, fill=(fg_val, fg_val, fg_val), font=font)
        arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        if rng.random() < 0.25:
            arr = cv2.GaussianBlur(arr, (3, 3), 0.5)
        crops.append(arr)

    # Pack into B=6 batches with width >= 320 matching real inference distribution
    crops.sort(key=lambda im: im.shape[1] / float(im.shape[0]))
    batches: List[np.ndarray] = []
    for b0 in range(0, len(crops), 6):
        sub = crops[b0 : b0 + 6]
        mw = max([320.0 / 48.0] + [im.shape[1] / float(im.shape[0]) for im in sub])
        bw = int(48 * mw)
        batch = np.zeros((len(sub), 3, 48, bw), dtype=np.float32)
        for k, im in enumerate(sub):
            h, w = im.shape[:2]
            rw = min(bw, int(math.ceil(48.0 * w / float(h))))
            rz = cv2.resize(im, (rw, 48)).astype(np.float32)
            batch[k, :, :, :rw] = (rz.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
        batches.append(batch)
    return batches


def generate_calib_det_batches(n_pages: int = 6, seed: int = 99999) -> List[np.ndarray]:
    """Synthesize independent Det calibration pages [1, 3, H, W] (seed=99999)."""
    rng = np.random.default_rng(seed + 7)
    fonts = _find_fonts()
    cjk = [p for p in fonts if any(k in p.lower() for k in ("msyh", "simhei", "simsun"))] or fonts
    batches: List[np.ndarray] = []
    sizes = [(640, 640), (736, 960), (960, 736), (800, 1024), (1024, 800), (768, 1152)]
    for i in range(n_pages):
        H, W = sizes[i % len(sizes)]
        bg = int(rng.integers(230, 256))
        img = Image.new("RGB", (W, H), (bg, bg, bg))
        dr = ImageDraw.Draw(img)
        y = 24
        while y < H - 48:
            fsize = int(rng.integers(16, 32))
            font = ImageFont.truetype(cjk[int(rng.integers(0, len(cjk)))], fsize)
            txt = CALIB_CORPUS[int(rng.integers(0, len(CALIB_CORPUS)))]
            x = int(rng.integers(16, 60))
            fg = int(rng.integers(0, 60))
            dr.text((x, y), txt, fill=(fg, fg, fg), font=font)
            y += fsize + int(rng.integers(10, 28))
        arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR).astype(np.float32)
        arr = ((arr.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5)[None, ...]
        batches.append(np.ascontiguousarray(arr, dtype=np.float32))
    return batches


def collect_onnx_conv1x1_stats(
    onnx_path: Path,
    batches: List[np.ndarray],
    cache_path: Path,
) -> Dict[int, dict]:
    """Collect exact float64 (C = E[X X^T], mu = E[X], spatial_hw) for every large 1x1 Conv node."""
    if cache_path.exists():
        data = np.load(str(cache_path), allow_pickle=True)
        return data["stats"].item()

    m = onnx.load(str(onnx_path))
    inits = {i.name: i for i in m.graph.initializer}
    node_in_map: Dict[int, str] = {}
    tensor_names: List[str] = []
    seen = set()

    for idx, n in enumerate(m.graph.node):
        if n.op_type == "Conv" and n.input[1] in inits:
            dims = list(inits[n.input[1]].dims)
            if len(dims) == 4 and dims[2] == 1 and dims[3] == 1 and dims[0] * dims[1] >= 128 * 256:
                inp_name = n.input[0]
                node_in_map[idx] = inp_name
                if inp_name not in seen:
                    seen.add(inp_name)
                    tensor_names.append(inp_name)
                    m.graph.output.append(helper.make_empty_tensor_value_info(inp_name))

    import openvino as ov
    tmp_onnx = CALIB_DIR / f"_calib_tmp_{onnx_path.name}"
    onnx.save(m, str(tmp_onnx))
    core = ov.Core()
    ov_m = core.read_model(str(tmp_onnx))
    compiled = core.compile_model(ov_m, "CPU", {"INFERENCE_NUM_THREADS": 4, "PERFORMANCE_HINT": "LATENCY"})
    req = compiled.create_infer_request()
    out_names_ov = [o.any_name for o in compiled.outputs]
    # Map requested tensor_names to output indices in compiled.outputs
    name_to_idx = {}
    for oi, out_port in enumerate(compiled.outputs):
        for nm in out_port.names:
            name_to_idx[nm] = oi
    ordered_pairs = [(tn, name_to_idx[tn]) for tn in tensor_names if tn in name_to_idx]

    sum_x: Dict[str, np.ndarray] = {}
    sum_xx: Dict[str, np.ndarray] = {}
    cnt_n: Dict[str, int] = {}
    hw_acc: Dict[str, float] = {}

    for bi, batch in enumerate(batches):
        req.infer(inputs=[batch])
        for tname, oi in ordered_pairs:
            arr = req.get_output_tensor(oi).data
            b, c, h, w = arr.shape
            x2d = arr.transpose(1, 0, 2, 3).reshape(c, -1).astype(np.float64)
            n_tok = x2d.shape[1]
            if tname not in sum_x:
                sum_x[tname] = np.zeros((c,), dtype=np.float64)
                sum_xx[tname] = np.zeros((c, c), dtype=np.float64)
                cnt_n[tname] = 0
                hw_acc[tname] = 0.0
            sum_x[tname] += x2d.sum(axis=1)
            sum_xx[tname] += x2d @ x2d.T
            cnt_n[tname] += n_tok
            hw_acc[tname] += float(h * w)
        if (bi + 1) % 4 == 0 or bi == len(batches) - 1:
            print(f"  [CALIB {onnx_path.name}] batch {bi+1}/{len(batches)}", flush=True)
    tmp_onnx.unlink(missing_ok=True)

    stats: Dict[int, dict] = {}
    for idx, tname in node_in_map.items():
        n_tok = max(cnt_n[tname], 1)
        stats[idx] = {
            "C": (sum_xx[tname] / n_tok).astype(np.float64),
            "mu": (sum_x[tname] / n_tok).astype(np.float64),
            "avg_hw": hw_acc[tname] / len(batches),
        }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(cache_path), stats=stats)
    print(f"  [CALIB SAVED] {cache_path} ({len(stats)} large 1x1 conv layers)")
    return stats


def _extract_onnx_idx(op_name: str) -> Optional[int]:
    m = re.search(r"_(\d+)$", op_name)
    return int(m.group(1)) if m else None


def build_asvd_ir(
    base_prefix: Path,
    stats: Dict[int, dict],
    out_prefix: Path,
    target_conv1x1_keep: float = 0.55,
    dead_eps: float = 1e-4,
    dead_imp: float = 0.01,
    min_rank_ratio: float = 0.12,
    protect_last_n: int = 2,
) -> dict:
    """Apply bimodal dead-channel folding + sensitivity-guided Cholesky-whitened ASVD to a compiled .r950m model."""
    ir = json.loads(Path(str(base_prefix) + ".r950m.json").read_text(encoding="utf-8"))
    raw = Path(str(base_prefix) + ".r950m.bin").read_bytes()

    items = []
    for o in ir["ops"]:
        w, b = _load_op_weights(o, raw)
        items.append([json.loads(json.dumps(o)), w, b])

    use_cnt: Dict[int, int] = {}
    for o, _, _ in items:
        for t in o["in"]:
            use_cnt[t] = use_cnt.get(t, 0) + 1

    # Track surviving input channel indices for downstream FFN ops (so we can slice stats[idx]['C']!)
    alive_in_map: Dict[int, Optional[np.ndarray]] = {}

    # Step 1: Bimodal dead-channel folding on FFN pairs A -> B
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
            cin, mid, cout = oa["params"]["cin"], oa["params"]["cout"], ob["params"]["cout"]
            act_a = oa["params"].get("act", 0)
            dead = (np.max(np.abs(wa), axis=1) < dead_eps) | (np.max(np.abs(wb), axis=0) < dead_eps)
            if dead_imp > 0.0:
                imp = np.linalg.norm(wa, axis=1) * np.linalg.norm(wb, axis=0)
                mx = float(np.max(imp)) if imp.size else 1.0
                dead = dead | (imp < dead_imp * mx)
            alive_idx = np.where(~dead)[0]
            dead_idx = np.where(dead)[0]
            pad_mid = _align8(len(alive_idx), mid)
            if pad_mid < mid and len(dead_idx) > 0:
                ba_full = ba if ba is not None else np.zeros((mid,), dtype=np.float32)
                c_dead = apply_act_np(ba_full[dead_idx], act_a)
                delta = wb[:, dead_idx].astype(np.float64) @ c_dead
                bb = (delta if bb is None else (bb.astype(np.float64) + delta)).astype(np.float32)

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
                # Record mapping from compacted col index -> original ONNX channel index (or -1 for pad)
                pad_map = np.full((pad_mid,), -1, dtype=np.int64)
                pad_map[: len(alive_idx)] = alive_idx
                alive_in_map[i + 1] = pad_map
        i += 1

    # Step 2: Compute Cholesky-whitened SVD decomposition for every large 1x1 Conv
    # Protect last `protect_last_n` large 1x1 convs (neck projections before SVTR/DB head)
    large_indices = [
        idx for idx, (o, w, _) in enumerate(items)
        if o["op"] == OP_CONV_1X1 and o["params"]["cin"] * o["params"]["cout"] >= 128 * 256
    ]
    protected = set(large_indices[-protect_last_n:]) if protect_last_n > 0 else set()

    svd_cache: Dict[int, dict] = {}
    total_base_macs = 0.0
    total_curr_macs = 0.0

    for idx in large_indices:
        o, w, b = items[idx]
        cin, cout = o["params"]["cin"], o["params"]["cout"]
        oidx = _extract_onnx_idx(o["name"])
        if oidx not in stats:
            continue
        st = stats[oidx]
        hw = st["avg_hw"]
        orig_macs = float(cin * cout) * hw
        total_base_macs += orig_macs
        total_curr_macs += orig_macs
        if idx in protected:
            continue

        C_full = st["C"]
        mu_full = st["mu"]
        amap = alive_in_map.get(idx)
        if amap is not None:
            C = np.zeros((cin, cin), dtype=np.float64)
            mu = np.zeros((cin,), dtype=np.float64)
            valid = np.where(amap >= 0)[0]
            orig_ids = amap[valid]
            C[np.ix_(valid, valid)] = C_full[np.ix_(orig_ids, orig_ids)]
            mu[valid] = mu_full[orig_ids]
        else:
            if C_full.shape[0] != cin:
                continue
            C = C_full.copy()
            mu = mu_full.copy()

        # Regularize covariance for numerical SPD stability
        ridge = 1e-5 * (float(np.trace(C)) / max(cin, 1)) + 1e-8
        C_reg = C + ridge * np.eye(cin, dtype=np.float64)
        try:
            L = np.linalg.cholesky(C_reg)
        except np.linalg.LinAlgError:
            C_reg = C + (1e-3 * (float(np.trace(C)) / max(cin, 1)) + 1e-6) * np.eye(cin, dtype=np.float64)
            L = np.linalg.cholesky(C_reg)

        W_f64 = w.astype(np.float64)
        W_tilde = W_f64 @ L
        U, S, Vt = np.linalg.svd(W_tilde, full_matrices=False)
        tot_e = max(float(np.sum(S ** 2)), 1e-12)
        rmax = min(cin, cout)
        # Max useful rank where 2-layer factored MACs < 0.88 * dense MACs
        r_break = int(math.floor(0.88 * cin * cout / max(cin + cout, 1)))
        r_break = (r_break // 8) * 8
        r_min = max(16, ((int(rmax * min_rank_ratio) + 7) // 8) * 8)
        if r_break <= r_min:
            continue

        svd_cache[idx] = {
            "U": U, "S": S, "Vt": Vt, "L": L, "mu": mu, "W": W_f64,
            "tot_e": tot_e, "cin": cin, "cout": cout, "hw": hw,
            "r_cur": None,  # None means still dense
            "r_break": r_break,
            "r_min": r_min,
            "dense_macs": orig_macs,
        }

    # Step 3: Sensitivity-guided greedy rank allocation!
    # Priority heap of (marginal_rel_error / saved_macs, idx, next_r)
    heap: List[Tuple[float, int, int]] = []
    for idx, info in svd_cache.items():
        rb = info["r_break"]
        S = info["S"]
        err = float(np.sum(S[rb:] ** 2)) / info["tot_e"]
        saved = info["dense_macs"] - float((info["cin"] + info["cout"]) * rb) * info["hw"]
        if saved > 0:
            heapq.heappush(heap, (err / saved, idx, rb))

    target_macs = total_base_macs * target_conv1x1_keep
    while heap and total_curr_macs > target_macs:
        score, idx, next_r = heapq.heappop(heap)
        info = svd_cache[idx]
        old_macs = info["dense_macs"] if info["r_cur"] is None else float((info["cin"] + info["cout"]) * info["r_cur"]) * info["hw"]
        new_macs = float((info["cin"] + info["cout"]) * next_r) * info["hw"]
        info["r_cur"] = next_r
        total_curr_macs -= (old_macs - new_macs)

        nr2 = next_r - 8
        if nr2 >= info["r_min"]:
            S = info["S"]
            d_err = float(np.sum(S[nr2:next_r] ** 2)) / info["tot_e"]
            d_saved = float(8 * (info["cin"] + info["cout"])) * info["hw"]
            heapq.heappush(heap, (d_err / d_saved, idx, nr2))

    # Step 4: Emit factored IR (each factored Conv_1x1 -> two back-to-back OP_CONV_1X1!)
    next_tid = int(ir["num_tensors"])
    def alloc_tid() -> int:
        nonlocal next_tid
        t = next_tid
        next_tid += 1
        return t

    new_items = []
    factored_cnt = 0
    for idx, (o, w, b) in enumerate(items):
        info = svd_cache.get(idx)
        if info is not None and info["r_cur"] is not None:
            r = info["r_cur"]
            cin, cout = info["cin"], info["cout"]
            L_inv = np.linalg.solve(info["L"], np.eye(cin, dtype=np.float64))
            W1 = (info["Vt"][:r, :] @ L_inv).astype(np.float32)  # [r, cin]
            W2 = (info["U"][:, :r] * info["S"][:r]).astype(np.float32)  # [cout, r]

            # Closed-form bias recalibration to cancel first-order mean shift
            W_hat = W2.astype(np.float64) @ W1.astype(np.float64)
            b_base = b.astype(np.float64) if b is not None else np.zeros((cout,), dtype=np.float64)
            b_new = (b_base + (info["W"] - W_hat) @ info["mu"]).astype(np.float32)

            mid_tid = alloc_tid()
            op1 = {
                "op": OP_CONV_1X1,
                "name": f"{o['name']}_asvd1_r{r}",
                "in": [o["in"][0]],
                "out": mid_tid,
                "w_off": -1,
                "b_off": -1,
                "params": {
                    "cin": cin, "cout": r, "kh": 1, "kw": 1, "sh": 1, "sw": 1,
                    "ph": 0, "pw": 0, "group": 1, "act": 0, "has_res": 0, "extra": 0,
                },
            }
            op2 = json.loads(json.dumps(o))
            op2["name"] = f"{o['name']}_asvd2_r{r}"
            op2["in"] = [mid_tid] + o["in"][1:]
            op2["params"]["cin"] = r
            new_items.append([op1, W1, None])
            new_items.append([op2, W2, b_new])
            factored_cnt += 1
        else:
            new_items.append([o, w, b])

    wp = WeightPacker()
    final_ops = []
    for o, w, b in new_items:
        if w is not None:
            o["w_off"] = wp.add_i32(w) if w.dtype == np.int32 else wp.add_f32(w)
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

    ratio = total_curr_macs / max(total_base_macs, 1.0)
    print(
        f"[ASVD] {base_prefix.name} -> {out_prefix.name}: factored={factored_cnt}/{len(svd_cache)} layers, "
        f"1x1_MACs={ratio*100:.1f}% of compacted ({1.0/max(ratio,1e-6):.2f}x), "
        f"weights {len(raw)/1e6:.2f}->{wp.offset/1e6:.2f} MB"
    )
    return out_ir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec-keep", type=float, default=0.55)
    ap.add_argument("--det-keep", type=float, default=0.65)
    ap.add_argument("--tag", type=str, default="l1_asvd55")
    ap.add_argument("--dead-imp", type=float, default=0.01)
    args = ap.parse_args()

    rec_cache = CALIB_DIR / "rec_medium_stats.npz"
    det_cache = CALIB_DIR / "det_medium_stats.npz"
    if not rec_cache.exists():
        print("[CALIB] Generating independent Rec calibration batches (seed=99999)...")
        rec_batches = generate_calib_rec_batches(96, seed=99999)
        rec_stats = collect_onnx_conv1x1_stats(OPT_DIR / "PP-OCRv6_rec_medium_opt.onnx", rec_batches, rec_cache)
    else:
        rec_stats = np.load(str(rec_cache), allow_pickle=True)["stats"].item()

    if not det_cache.exists():
        print("[CALIB] Generating independent Det calibration pages (seed=99999)...")
        det_batches = generate_calib_det_batches(6, seed=99999)
        det_stats = collect_onnx_conv1x1_stats(OPT_DIR / "PP-OCRv6_det_medium_opt.onnx", det_batches, det_cache)
    else:
        det_stats = np.load(str(det_cache), allow_pickle=True)["stats"].item()

    build_asvd_ir(
        COMPILED_DIR / "rec_medium", rec_stats, COMPILED_DIR / f"rec_medium_{args.tag}",
        target_conv1x1_keep=args.rec_keep, dead_imp=args.dead_imp, protect_last_n=2,
    )
    build_asvd_ir(
        COMPILED_DIR / "det_medium", det_stats, COMPILED_DIR / f"det_medium_{args.tag}",
        target_conv1x1_keep=args.det_keep, dead_imp=args.dead_imp, protect_last_n=4,
    )
    # Cls stays exact L0 compact
    cls_src_j = (COMPILED_DIR / "cls_server_l0_compact.r950m.json").read_text(encoding="utf-8")
    cls_src_b = (COMPILED_DIR / "cls_server_l0_compact.r950m.bin").read_bytes()
    (COMPILED_DIR / f"cls_server_{args.tag}.r950m.json").write_text(cls_src_j, encoding="utf-8")
    (COMPILED_DIR / f"cls_server_{args.tag}.r950m.bin").write_bytes(cls_src_b)


if __name__ == "__main__":
    main()
