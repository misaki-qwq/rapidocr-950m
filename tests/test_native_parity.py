"""Numeric parity tests comparing our Native VS2022 + CUDA sm_50 Engine against ONNXRuntime FP32
on PP-OCRv6_det_medium, PP-OCRv6_rec_medium (with FusedVocabArgMax), and PP-OCRv5 cls_server.
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rapidocr_950m.native_runner import COMPILED_DIR, NativeCudaEngine
from rapidocr_950m.paths import OPT_DIR


@pytest.fixture(scope="module")
def cuda_engine():
    eng = NativeCudaEngine(use_cuda_graphs=False)
    yield eng
    eng.close()


def test_det_medium_parity(cuda_engine):
    h_det, _ = cuda_engine.load_model(COMPILED_DIR / "det_medium")
    rng = np.random.default_rng(42)
    x = rng.uniform(-1.0, 1.0, size=(1, 3, 256, 320)).astype(np.float32)

    s_ort = ort.InferenceSession(str(OPT_DIR / "PP-OCRv6_det_medium_opt.onnx"), providers=["CPUExecutionProvider"])
    y_ref = s_ort.run(None, {s_ort.get_inputs()[0].name: x})[0]
    y_gpu = cuda_engine.run_det(h_det, x)

    assert y_gpu.shape == y_ref.shape
    max_diff = float(np.max(np.abs(y_gpu - y_ref)))
    mean_diff = float(np.mean(np.abs(y_gpu - y_ref)))
    print(f"[PARITY DET] max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e}")
    assert max_diff < 1e-3, f"DET parity failed: max_diff={max_diff}"


def test_cls_server_parity(cuda_engine):
    h_cls, _ = cuda_engine.load_model(COMPILED_DIR / "cls_server")
    rng = np.random.default_rng(43)
    x = rng.uniform(-1.0, 1.0, size=(4, 3, 80, 160)).astype(np.float32)

    s_ort = ort.InferenceSession(str(OPT_DIR / "ch_PP-LCNet_x1_0_textline_ori_cls_server_opt.onnx"), providers=["CPUExecutionProvider"])
    y_ref = s_ort.run(None, {s_ort.get_inputs()[0].name: x})[0]
    y_gpu = cuda_engine.run_cls(h_cls, x)

    assert y_gpu.shape == y_ref.shape
    max_diff = float(np.max(np.abs(y_gpu - y_ref)))
    print(f"[PARITY CLS] max_diff={max_diff:.2e}")
    assert max_diff < 1e-3, f"CLS parity failed: max_diff={max_diff}"


def test_rec_medium_fused_vocab_argmax_parity(cuda_engine):
    h_rec, _ = cuda_engine.load_model(COMPILED_DIR / "rec_medium")
    rng = np.random.default_rng(44)
    x = rng.uniform(-1.0, 1.0, size=(3, 3, 48, 320)).astype(np.float32)

    s_ort = ort.InferenceSession(str(OPT_DIR / "PP-OCRv6_rec_medium_opt.onnx"), providers=["CPUExecutionProvider"])
    y_ref = s_ort.run(None, {s_ort.get_inputs()[0].name: x})[0]
    ref_idx = y_ref.argmax(axis=-1)
    ref_prob = y_ref.max(axis=-1)

    gpu_idx, gpu_prob = cuda_engine.run_rec_argmax(h_rec, x)
    assert gpu_idx.shape == ref_idx.shape
    agree = float(np.mean(gpu_idx == ref_idx))
    prob_diff = float(np.max(np.abs(gpu_prob - ref_prob)))
    print(f"[PARITY REC] argmax_agree={agree:.4%}, max_prob_diff={prob_diff:.2e}")
    assert agree >= 0.99, f"REC argmax agreement too low: {agree}"
    assert prob_diff < 1e-3, f"REC prob diff too high: {prob_diff}"
