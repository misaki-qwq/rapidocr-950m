#!/usr/bin/env python3
"""Per-op CUDA event profiler for our native CUDA sm_50 engine on PP-OCRv6_det_medium & PP-OCRv6_rec_medium."""
import ctypes
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rapidocr_950m.native_runner import COMPILED_DIR, NativeCudaEngine


OP_NAMES = {
    1: "CONV_1X1", 2: "CONV_IM2COL", 3: "CONV_DEPTHWISE", 4: "CONV_TRANSPOSE_2X2",
    5: "LINEAR", 6: "VOCAB_ARGMAX_SOFTMAX", 7: "MHSA", 8: "LAYERNORM",
    9: "MAXPOOL_2X2", 10: "AVGPOOL", 11: "GAP", 12: "RESIZE_NEAREST",
    13: "CONCAT_C", 14: "ADD", 15: "MUL_CH", 16: "MUL_EW",
    17: "ACT", 18: "SOFTMAX_LAST", 19: "NCHW_TO_BTC", 20: "BTC_ADD_NCHW_T", 21: "FLATTEN_2D",
}


def profile_one(eng: NativeCudaEngine, name: str, prefix: Path, shape: tuple) -> None:
    eng.dll.r950m_profile_fp32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
    ]
    eng.dll.r950m_profile_fp32.restype = ctypes.c_int

    h, ir = eng.load_model(prefix)
    n_ops = len(ir["ops"])
    x = np.random.randn(*shape).astype(np.float32)
    times = np.zeros((n_ops,), dtype=np.float32)
    arena_b = ctypes.c_size_t()
    b, c, ht, wt = shape
    rc = eng.dll.r950m_profile_fp32(h, x.ctypes.data, b, c, ht, wt, times.ctypes.data, ctypes.byref(arena_b))
    assert rc == 0, f"r950m_profile_fp32 failed rc={rc}"

    total = float(times.sum())
    by_type = defaultdict(float)
    cnt_type = defaultdict(int)
    for op, t in zip(ir["ops"], times):
        ot = OP_NAMES.get(op["op"], str(op["op"]))
        by_type[ot] += float(t)
        cnt_type[ot] += 1

    print(f"\n================ PROFILE: {name} @ {shape} | total={total:.2f} ms | arena={arena_b.value/1e6:.1f} MB ================")
    print("By Op Type:")
    for ot, ms in sorted(by_type.items(), key=lambda kv: -kv[1]):
        print(f"  {ot:22s}: {ms:7.2f} ms ({ms/max(total,1e-6)*100:5.1f}%)  x{cnt_type[ot]}")

    print("Top 12 Individual Ops:")
    ranked = sorted(enumerate(times), key=lambda kv: -kv[1])[:12]
    for idx, ms in ranked:
        op = ir["ops"][idx]
        ot = OP_NAMES.get(op["op"], str(op["op"]))
        p = op.get("params", {})
        print(f"  #{idx:3d} {op['name']:24s} [{ot:18s}] {ms:7.2f} ms ({ms/max(total,1e-6)*100:4.1f}%) params={p}")


def main() -> None:
    eng = NativeCudaEngine(use_cuda_graphs=False)
    try:
        profile_one(eng, "Det_TierM_1000x800", COMPILED_DIR / "det_medium", (1, 3, 800, 992))
        profile_one(eng, "Det_TierL_1600x2000", COMPILED_DIR / "det_medium", (1, 3, 1600, 1216))
        profile_one(eng, "Rec_Batch6_W640", COMPILED_DIR / "rec_medium", (6, 3, 48, 640))
        profile_one(eng, "Rec_Batch12_W320", COMPILED_DIR / "rec_medium", (12, 3, 48, 320))
    finally:
        eng.close()


if __name__ == "__main__":
    main()
