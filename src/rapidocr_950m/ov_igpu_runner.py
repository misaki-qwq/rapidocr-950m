"""OpenVINO GPU.0 (Intel HD Graphics 530 native FP16) & tuned CPU runner/co-processor.

Uses our lossless-optimized ONNX models (RepLK-folded Det, BN-folded Cls, ArgMax+ReduceMax fused Rec)
with persistent compiled blob cache under RAPIDOCR_950M_OV_CACHE_DIR.
"""
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import openvino as ov
from rapidocr.ch_ppocr_cls.utils import ClsPostProcess
from rapidocr.ch_ppocr_det.main import TextDetector
from rapidocr.ch_ppocr_det.utils import DBPostProcess, DetPreProcess
from rapidocr.ch_ppocr_rec.utils import CTCLabelDecode
from rapidocr.utils.process_img import (
    apply_vertical_padding,
    get_rotate_crop_image,
    map_boxes_to_original,
    resize_image_within_bounds,
)


from .paths import OPT_DIR, OV_CACHE_DIR


class OpenVINORecWorker:
    """Reusable OpenVINO Rec worker (supports GPU.0 HD 530 FP16 or CPU FP32/INT8) with fused ArgMax+ReduceMax."""

    def __init__(
        self,
        device: str = "GPU.0",
        precision_hint: str = "f16",
        model_path: Optional[Path] = None,
        num_threads: int = 4,
    ):
        OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.core = ov.Core()
        self.core.set_property({"CACHE_DIR": str(OV_CACHE_DIR)})
        self.device = device
        mp = model_path or (OPT_DIR / "PP-OCRv6_rec_medium_opt_argmax.onnx")
        self.ov_model = self.core.read_model(str(mp))

        # Extract embedded character dictionary
        rt_info = self.ov_model.get_rt_info()
        self.character_list = rt_info["framework"]["character"].value.splitlines()

        props: Dict[str, Any] = {"INFERENCE_PRECISION_HINT": precision_hint, "PERFORMANCE_HINT": "LATENCY"}
        if device == "CPU":
            props["INFERENCE_NUM_THREADS"] = num_threads
        self.compiled = self.core.compile_model(self.ov_model, device, props)
        self.req = self.compiled.create_infer_request()
        self.rec_post = CTCLabelDecode(character=self.character_list)

    def infer_batch_argmax(self, batch_nchw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self.req.infer(inputs=[np.ascontiguousarray(batch_nchw, dtype=np.float32)])
        idx = self.req.get_output_tensor(0).data.copy()
        prob = self.req.get_output_tensor(1).data.copy()
        return idx, prob

    def recognize_crops(
        self,
        crops: List[np.ndarray],
        batch_num: int = 8,
        tight_buckets: bool = True,
        buckets: Optional[List[int]] = None,
    ) -> Tuple[List[str], List[float]]:
        n = len(crops)
        if n == 0:
            return [], []
        img_h = 48
        b_list = buckets or [96, 160, 224, 320, 448, 640, 896, 1280, 1792, 2048]
        widths = [im.shape[1] / float(im.shape[0]) for im in crops]
        order = np.argsort(np.array(widths))
        rec_txts = [""] * n
        rec_scores = [0.0] * n

        def pick_bw(need_w: int) -> int:
            for b in b_list:
                if need_w <= b:
                    return b
            return ((need_w + 31) // 32) * 32

        if tight_buckets:
            groups: Dict[int, List[int]] = {}
            for idx in order:
                bw = pick_bw(max(int(math.ceil(img_h * widths[idx])), 32))
                groups.setdefault(bw, []).append(int(idx))
            batches = []
            for bw in sorted(groups.keys()):
                idxs = groups[bw]
                for b0 in range(0, len(idxs), batch_num):
                    batches.append((bw, idxs[b0 : b0 + batch_num]))
        else:
            batches = []
            for b0 in range(0, n, batch_num):
                idxs = [int(x) for x in order[b0 : min(n, b0 + batch_num)]]
                max_wh = max([320.0 / 48.0] + [widths[i] for i in idxs])
                bw = int(img_h * max_wh)
                if self.device.startswith("GPU"):
                    bw = max(320, ((bw + 63) // 64) * 64)
                batches.append((bw, idxs))

        for bw, idxs in batches:
            bs = len(idxs)
            batch = np.zeros((bs, 3, img_h, bw), dtype=np.float32)
            for k, idx in enumerate(idxs):
                im = crops[idx]
                h, w = im.shape[:2]
                rw = min(bw, int(math.ceil(img_h * (w / float(h)))))
                rz = cv2.resize(im, (rw, img_h)).astype(np.float32)
                batch[k, :, :, :rw] = (rz.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
            p_idx, p_prob = self.infer_batch_argmax(batch)
            line_res, _ = self.rec_post((p_idx, p_prob), False)
            for k, (txt, sc) in enumerate(line_res):
                orig_i = idxs[k]
                rec_txts[orig_i] = txt
                rec_scores[orig_i] = float(sc)

        return rec_txts, rec_scores


class OpenVINOClsWorker:
    """Reusable OpenVINO Cls worker (PP-OCRv5 cls_server) on GPU.0 FP16 or CPU."""

    def __init__(self, device: str = "GPU.0", precision_hint: str = "f16", cls_thresh: float = 0.9):
        OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.core = ov.Core()
        self.core.set_property({"CACHE_DIR": str(OV_CACHE_DIR)})
        mp = OPT_DIR / "ch_PP-LCNet_x1_0_textline_ori_cls_server_opt.onnx"
        self.ov_model = self.core.read_model(str(mp))
        props: Dict[str, Any] = {"INFERENCE_PRECISION_HINT": precision_hint, "PERFORMANCE_HINT": "LATENCY"}
        self.compiled = self.core.compile_model(self.ov_model, device, props)
        self.req = self.compiled.create_infer_request()
        self.cls_post = ClsPostProcess(["0", "180"])
        self.cls_thresh = cls_thresh

    def classify_and_rotate(self, crops: List[np.ndarray], batch_num: int = 16) -> List[np.ndarray]:
        n = len(crops)
        if n == 0:
            return crops
        img_h, img_w = 80, 160
        out = list(crops)
        for beg in range(0, n, batch_num):
            end = min(n, beg + batch_num)
            bs = end - beg
            batch = np.zeros((bs, 3, img_h, img_w), dtype=np.float32)
            for k, idx in enumerate(range(beg, end)):
                im = out[idx]
                h, w = im.shape[:2]
                rw = min(img_w, int(math.ceil(img_h * (w / float(h)))))
                rz = cv2.resize(im, (rw, img_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                batch[k, :, :, :rw] = (rz.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
            self.req.infer(inputs=[batch])
            probs = self.req.get_output_tensor(0).data.copy()
            for k, (label, score) in enumerate(self.cls_post(probs)):
                if "180" in label and score > self.cls_thresh:
                    out[beg + k] = cv2.rotate(out[beg + k], 1)
        return out


class OpenVINOIGPURunner:
    """Full end-to-end OCR runner on Intel HD Graphics 530 (OpenVINO GPU.0 FP16) or tuned CPU."""

    def __init__(self, cfg: Dict[str, Any]):
        device = cfg.get("device", "GPU.0")
        precision = cfg.get("precision_hint", "f16" if device.startswith("GPU") else "f32")
        self.rec_batch_num = int(cfg.get("rec_batch_num", 8))
        self.cls_batch_num = int(cfg.get("cls_batch_num", 16))
        self.tight_buckets = bool(cfg.get("rec_tight_buckets", True))
        self.text_score = float(cfg.get("text_score", 0.5))

        OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.core = ov.Core()
        self.core.set_property({"CACHE_DIR": str(OV_CACHE_DIR)})
        det_m = self.core.read_model(str(OPT_DIR / "PP-OCRv6_det_medium_opt.onnx"))
        props: Dict[str, Any] = {"INFERENCE_PRECISION_HINT": precision, "PERFORMANCE_HINT": "LATENCY"}
        self.det_compiled = self.core.compile_model(det_m, device, props)
        self.det_req = self.det_compiled.create_infer_request()

        self.cls_worker = OpenVINOClsWorker(device=device, precision_hint=precision)
        self.rec_worker = OpenVINORecWorker(device=device, precision_hint=precision)

        self.det_pre = DetPreProcess(736, "min", [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        self.det_post = DBPostProcess(
            thresh=0.3, box_thresh=0.5, max_candidates=1000, unclip_ratio=1.6, use_dilation=True, score_mode="fast"
        )

    def run_page(self, ori_img: np.ndarray) -> Dict[str, Any]:
        op_record: Dict[str, Any] = {}
        img, ratio_h, ratio_w = resize_image_within_bounds(ori_img, 30, 2000)
        op_record["preprocess"] = {"ratio_h": ratio_h, "ratio_w": ratio_w}
        img, op_record = apply_vertical_padding(img, op_record, 8, 30)

        t0 = time.perf_counter()
        inp = self.det_pre(img)
        if inp is None:
            return {"txts": [], "boxes": [], "scores": [], "elapse": {"det_ms": 0.0, "cls_ms": 0.0, "rec_ms": 0.0}}
        self.det_req.infer(inputs=[inp])
        preds = self.det_req.get_output_tensor(0).data.copy()
        boxes, _ = self.det_post(preds, (img.shape[0], img.shape[1]))
        det_ms = (time.perf_counter() - t0) * 1000.0
        if len(boxes) == 0:
            return {"txts": [], "boxes": [], "scores": [], "elapse": {"det_ms": det_ms, "cls_ms": 0.0, "rec_ms": 0.0}}
        boxes = TextDetector.sorted_boxes(boxes)

        crops = [get_rotate_crop_image(img, b) for b in boxes]

        t1 = time.perf_counter()
        crops = self.cls_worker.classify_and_rotate(crops, batch_num=self.cls_batch_num)
        cls_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        txts, scores = self.rec_worker.recognize_crops(crops, batch_num=self.rec_batch_num, tight_buckets=self.tight_buckets)
        rec_ms = (time.perf_counter() - t2) * 1000.0

        ori_h, ori_w = ori_img.shape[:2]
        mapped_boxes = map_boxes_to_original(boxes, op_record, ori_h, ori_w)
        f_boxes, f_txts, f_scores = [], [], []
        for b, t, s in zip(mapped_boxes, txts, scores):
            if s >= self.text_score:
                f_boxes.append(b.tolist())
                f_txts.append(t)
                f_scores.append(float(s))

        return {
            "txts": f_txts,
            "boxes": f_boxes,
            "scores": f_scores,
            "elapse": {"det_ms": det_ms, "cls_ms": cls_ms, "rec_ms": rec_ms},
        }

    def close(self) -> None:
        pass
