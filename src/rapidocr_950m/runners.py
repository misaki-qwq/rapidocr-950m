"""Unified OCR runner adapters for bench.py (stock RapidOCR, OpenVINO GPU.0, Native CUDA sm_50, 3-device hetero)."""
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR


from .paths import get_rapidocr_models_dir

MODELS_DIR = get_rapidocr_models_dir()


class StockRapidOCRRunner:
    """Wraps stock RapidOCR 3.10.1 with PP-OCRv6_medium + PP-OCRv5 cls_server."""

    def __init__(self, cfg: Dict[str, Any]):
        eng_str = cfg.get("engine", "onnxruntime").lower()
        eng_map = {
            "onnxruntime": EngineType.ONNXRUNTIME,
            "openvino": EngineType.OPENVINO,
        }
        eng = eng_map[eng_str]

        params: Dict[str, Any] = {
            "Global.model_root_dir": str(MODELS_DIR),
            "Global.log_level": "error",
            "Det.ocr_version": OCRVersion.PPOCRV6,
            "Det.model_type": ModelType.MEDIUM,
            "Det.engine_type": eng,
            "Cls.ocr_version": OCRVersion.PPOCRV5,
            "Cls.model_type": ModelType.SERVER,
            "Cls.engine_type": eng,
            "Rec.ocr_version": OCRVersion.PPOCRV6,
            "Rec.model_type": ModelType.MEDIUM,
            "Rec.engine_type": eng,
        }
        if "extra_params" in cfg:
            params.update(cfg["extra_params"])

        self.ocr = RapidOCR(params=params)

    def run_page(self, img_bgr: np.ndarray) -> Dict[str, Any]:
        res = self.ocr(img_bgr)
        txts = list(res.txts) if res and res.txts is not None else []
        boxes = res.boxes.tolist() if res and res.boxes is not None else []
        scores = [float(s) for s in res.scores] if res and res.scores is not None else []
        el = getattr(res, "elapse_list", None) or [0.0, 0.0, 0.0]
        return {
            "txts": txts,
            "boxes": boxes,
            "scores": scores,
            "elapse": {
                "det_ms": float(el[0] or 0.0) * 1000.0,
                "cls_ms": float(el[1] or 0.0) * 1000.0,
                "rec_ms": float(el[2] or 0.0) * 1000.0,
            },
        }

    def close(self) -> None:
        pass


def build_runner(cfg: Dict[str, Any]):
    kind = cfg.get("kind", "stock")
    if kind == "stock":
        return StockRapidOCRRunner(cfg)
    if kind == "native_cuda":
        from rapidocr_950m.native_runner import NativeCudaOCRRunner
        return NativeCudaOCRRunner(cfg)
    if kind == "ov_igpu":
        from rapidocr_950m.ov_igpu_runner import OpenVINOIGPURunner
        return OpenVINOIGPURunner(cfg)
    if kind == "hetero":
        from rapidocr_950m.hetero_engine import HeteroOCRRunner
        return HeteroOCRRunner(cfg)
    raise ValueError(f"Unknown runner kind: {kind}")
