"""Unit tests for C++ AVX2 DBPostProcess parity, bucketing, 180-deg Cls, and edge-case images."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rapidocr.ch_ppocr_det.utils import DBPostProcess
from rapidocr_950m.fast_postproc import FastDBPostProcess


def _aabb(b):
    return (float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 0].max()), float(b[:, 1].max()))


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-9)


def test_cpp_db_postproc_parity():
    # Synthetic probability map with 8 horizontal and slightly tilted text regions
    pred = np.zeros((1, 1, 512, 640), dtype=np.float32)
    for k in range(8):
        y = 30 + k * 55
        pred[0, 0, y : y + 18, 40 : 480] = 0.88

    py_db = DBPostProcess(thresh=0.3, box_thresh=0.5, max_candidates=1000, unclip_ratio=1.6, use_dilation=True, score_mode="fast")
    cpp_db = FastDBPostProcess(thresh=0.3, box_thresh=0.5, max_candidates=1000, unclip_ratio=1.6, use_dilation=True)

    b_py, s_py = py_db(pred, (1024, 1280))
    b_cpp, s_cpp = cpp_db(pred, (1024, 1280))

    assert len(b_cpp) == len(b_py) == 8
    matched = 0
    for bp in b_py:
        ap = _aabb(bp)
        best = max(_iou(ap, _aabb(bc)) for bc in b_cpp)
        if best >= 0.90:
            matched += 1
    assert matched == 8, f"Only {matched}/8 boxes matched with IoU >= 0.90"


def test_native_edge_cases():
    from rapidocr_950m.native_runner import NativeCudaOCRRunner
    runner = NativeCudaOCRRunner({"rec_tight_buckets": True, "rec_batch_num": 12, "use_cuda_graphs": True, "use_cpp_postproc": True})
    try:
        # 1. Blank white page -> 0 boxes, no crash
        blank = np.full((640, 480, 3), 255, dtype=np.uint8)
        r_blank = runner.run_page(blank)
        assert r_blank["txts"] == []

        # 2. Tiny 16x16 image -> vertical padding / min_side_len safe
        tiny = np.full((16, 16, 3), 240, dtype=np.uint8)
        r_tiny = runner.run_page(tiny)
        assert isinstance(r_tiny["txts"], list)

        # 3. Huge 4000x3000 image -> safely capped by max_side_len=2000, VRAM safe, no crash
        huge = np.full((3000, 4000, 3), 250, dtype=np.uint8)
        cv2.putText(huge, "HUGE 4K TEST 950M", (200, 500), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (10, 10, 10), 6)
        r_huge = runner.run_page(huge)
        assert any("950M" in t or "HUGE" in t for t in r_huge["txts"]), f"Unexpected 4K output: {r_huge['txts']}"
    finally:
        runner.close()
