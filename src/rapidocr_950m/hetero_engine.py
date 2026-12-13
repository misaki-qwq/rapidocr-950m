"""3-Device Heterogeneous OCR Engine:
  - dGPU: NVIDIA GeForce GTX 950M (Native VS2022 C++20 + CUDA sm_50 engine)
  - iGPU: Intel HD Graphics 530 (OpenVINO GPU.0 native FP16)
  - CPU:  Intel Core i5-6300HQ (C++ AVX2+OpenMP DBPostProcess + optional OpenVINO CPU Rec/Cls)

Supports both low-latency single-page bucket splitting and multi-page stage-overlapped streaming.
"""
import math
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from rapidocr.ch_ppocr_det.main import TextDetector
from rapidocr.utils.process_img import (
    apply_vertical_padding,
    get_rotate_crop_image,
    map_boxes_to_original,
    resize_image_within_bounds,
)

from rapidocr_950m.native_runner import NativeCudaOCRRunner
from rapidocr_950m.ov_igpu_runner import OpenVINOClsWorker, OpenVINORecWorker


class HeteroOCRRunner:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.dgpu = NativeCudaOCRRunner(cfg.get("dgpu_cfg", cfg))
        self.use_igpu_rec = bool(cfg.get("use_igpu_rec", True))
        self.use_igpu_cls = bool(cfg.get("use_igpu_cls", False))
        self.use_cpu_rec = bool(cfg.get("use_cpu_rec", False))
        # Fraction of total Rec pixel-width work routed to HD 530 (calibrated empirically)
        self.igpu_rec_share = float(cfg.get("igpu_rec_share", 0.22))
        self.cpu_rec_share = float(cfg.get("cpu_rec_share", 0.12))
        self.igpu_batch_num = int(cfg.get("igpu_batch_num", 8))
        self.cpu_batch_num = int(cfg.get("cpu_batch_num", 6))

        self.igpu_rec = OpenVINORecWorker("GPU.0", "f16") if self.use_igpu_rec else None
        self.igpu_cls = OpenVINOClsWorker("GPU.0", "f16") if self.use_igpu_cls else None
        self.cpu_rec = OpenVINORecWorker("CPU", "f32", num_threads=3) if self.use_cpu_rec else None

        self._pool = ThreadPoolExecutor(max_workers=3)
        self._dgpu_lock = threading.Lock()
        self._igpu_lock = threading.Lock()

    def _run_rec_hetero(self, crops: List[np.ndarray]) -> Tuple[List[str], List[float]]:
        n = len(crops)
        if n == 0:
            return [], []
        # For very few lines (<= 4), dGPU alone has lowest synchronization overhead
        if n <= 4 or (not self.use_igpu_rec and not self.use_cpu_rec):
            with self._dgpu_lock:
                return self.dgpu._run_rec(crops)

        # Estimate per-line compute cost proportional to scaled width
        widths = [max(32, int(math.ceil(48.0 * im.shape[1] / float(im.shape[0])))) for im in crops]
        total_w = sum(widths)
        order = sorted(range(n), key=lambda i: widths[i])

        # Assign shortest lines to CPU (if enabled), medium-short lines to HD 530, heavy/wide lines to GTX 950M
        cpu_idx, igpu_idx, dgpu_idx = [], [], []
        acc_cpu = 0.0
        acc_igpu = 0.0
        cpu_target = total_w * self.cpu_rec_share if self.use_cpu_rec else 0.0
        igpu_target = total_w * self.igpu_rec_share if self.use_igpu_rec else 0.0

        for idx in order:
            w = widths[idx]
            if self.use_cpu_rec and acc_cpu + w <= cpu_target and len(cpu_idx) < n - 2:
                cpu_idx.append(idx)
                acc_cpu += w
            elif self.use_igpu_rec and acc_igpu + w <= igpu_target and len(igpu_idx) < n - 1:
                igpu_idx.append(idx)
                acc_igpu += w
            else:
                dgpu_idx.append(idx)

        futs = []
        if igpu_idx:
            sub_igpu = [crops[i] for i in igpu_idx]
            def _do_igpu():
                with self._igpu_lock:
                    return self.igpu_rec.recognize_crops(sub_igpu, batch_num=self.igpu_batch_num, tight_buckets=False)
            futs.append(("igpu", igpu_idx, self._pool.submit(_do_igpu)))
        if cpu_idx:
            sub_cpu = [crops[i] for i in cpu_idx]
            futs.append(("cpu", cpu_idx, self._pool.submit(
                self.cpu_rec.recognize_crops, sub_cpu, self.cpu_batch_num, False
            )))

        txts = [""] * n
        scores = [0.0] * n
        if dgpu_idx:
            sub_dgpu = [crops[i] for i in dgpu_idx]
            with self._dgpu_lock:
                dt, ds = self.dgpu._run_rec(sub_dgpu)
            for k, orig_i in enumerate(dgpu_idx):
                txts[orig_i] = dt[k]
                scores[orig_i] = ds[k]

        for _, idxs, fut in futs:
            st, ss = fut.result()
            for k, orig_i in enumerate(idxs):
                txts[orig_i] = st[k]
                scores[orig_i] = ss[k]
        return txts, scores

    def run_page(self, ori_img: np.ndarray) -> Dict[str, Any]:
        op_record: Dict[str, Any] = {}
        img, ratio_h, ratio_w = resize_image_within_bounds(ori_img, 30, 2000)
        op_record["preprocess"] = {"ratio_h": ratio_h, "ratio_w": ratio_w}
        img, op_record = apply_vertical_padding(img, op_record, 8, 30)

        t0 = time.perf_counter()
        with self._dgpu_lock:
            boxes, _ = self.dgpu._run_det(img)
        det_ms = (time.perf_counter() - t0) * 1000.0
        if boxes is None or len(boxes) == 0:
            return {"txts": [], "boxes": [], "scores": [], "elapse": {"det_ms": det_ms, "cls_ms": 0.0, "rec_ms": 0.0}}

        crops = [get_rotate_crop_image(img, b) for b in boxes]

        t1 = time.perf_counter()
        if self.use_igpu_cls and self.igpu_cls is not None:
            with self._igpu_lock:
                crops = self.igpu_cls.classify_and_rotate(crops)
        else:
            with self._dgpu_lock:
                crops = self.dgpu._run_cls(crops)
        cls_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        txts, scores = self._run_rec_hetero(crops)
        rec_ms = (time.perf_counter() - t2) * 1000.0

        ori_h, ori_w = ori_img.shape[:2]
        mapped_boxes = map_boxes_to_original(boxes, op_record, ori_h, ori_w)
        f_boxes, f_txts, f_scores = [], [], []
        for b, t, s in zip(mapped_boxes, txts, scores):
            if s >= self.dgpu.text_score:
                f_boxes.append(b.tolist())
                f_txts.append(t)
                f_scores.append(float(s))

        return {
            "txts": f_txts,
            "boxes": f_boxes,
            "scores": f_scores,
            "elapse": {"det_ms": det_ms, "cls_ms": cls_ms, "rec_ms": rec_ms},
        }

    def run_stream(self, images: List[np.ndarray]) -> List[Dict[str, Any]]:
        """Multi-page stage-overlapped streaming pipeline:
        Overlaps CPU preprocess/crop + dGPU Det/Rec + HD530 Rec/Cls across queued pages.
        """
        n = len(images)
        results: List[Optional[Dict[str, Any]]] = [None] * n
        q_det_done: "queue.Queue[Optional[Tuple[int, np.ndarray, dict, Any, float]]]" = queue.Queue(maxsize=3)

        def stage_det_producer():
            for idx, ori_img in enumerate(images):
                op_record: Dict[str, Any] = {}
                img, ratio_h, ratio_w = resize_image_within_bounds(ori_img, 30, 2000)
                op_record["preprocess"] = {"ratio_h": ratio_h, "ratio_w": ratio_w}
                img, op_record = apply_vertical_padding(img, op_record, 8, 30)
                t0 = time.perf_counter()
                with self._dgpu_lock:
                    boxes, _ = self.dgpu._run_det(img)
                det_ms = (time.perf_counter() - t0) * 1000.0
                q_det_done.put((idx, ori_img, img, op_record, boxes, det_ms))
            q_det_done.put(None)

        def stage_cls_rec_consumer():
            while True:
                item = q_det_done.get()
                if item is None:
                    break
                idx, ori_img, img, op_record, boxes, det_ms = item
                if boxes is None or len(boxes) == 0:
                    results[idx] = {"txts": [], "boxes": [], "scores": [], "elapse": {"det_ms": det_ms, "cls_ms": 0.0, "rec_ms": 0.0}}
                    continue
                crops = [get_rotate_crop_image(img, b) for b in boxes]
                t1 = time.perf_counter()
                if self.use_igpu_cls and self.igpu_cls is not None:
                    with self._igpu_lock:
                        crops = self.igpu_cls.classify_and_rotate(crops)
                else:
                    with self._dgpu_lock:
                        crops = self.dgpu._run_cls(crops)
                cls_ms = (time.perf_counter() - t1) * 1000.0

                t2 = time.perf_counter()
                txts, scores = self._run_rec_hetero(crops)
                rec_ms = (time.perf_counter() - t2) * 1000.0

                ori_h, ori_w = ori_img.shape[:2]
                mapped_boxes = map_boxes_to_original(boxes, op_record, ori_h, ori_w)
                f_boxes, f_txts, f_scores = [], [], []
                for b, t, s in zip(mapped_boxes, txts, scores):
                    if s >= self.dgpu.text_score:
                        f_boxes.append(b.tolist())
                        f_txts.append(t)
                        f_scores.append(float(s))
                results[idx] = {
                    "txts": f_txts,
                    "boxes": f_boxes,
                    "scores": f_scores,
                    "elapse": {"det_ms": det_ms, "cls_ms": cls_ms, "rec_ms": rec_ms},
                }

        t_prod = threading.Thread(target=stage_det_producer, daemon=True)
        t_cons = threading.Thread(target=stage_cls_rec_consumer, daemon=True)
        t_prod.start()
        t_cons.start()
        t_prod.join()
        t_cons.join()
        return results  # type: ignore[return-value]

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        self.dgpu.close()
