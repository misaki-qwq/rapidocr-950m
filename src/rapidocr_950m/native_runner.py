"""Python ctypes wrapper & RapidOCR pipeline runner for native VS 2022 C++20 + CUDA sm_50 engine."""
import ctypes
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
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


from .paths import BUILD_DIR, COMPILED_DIR, get_nvidia_dir

VENV_NVIDIA = get_nvidia_dir()


class COpDesc(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("op", ctypes.c_int32),
        ("n_in", ctypes.c_int32),
        ("in_tids", ctypes.c_int32 * 4),
        ("out_tid", ctypes.c_int32),
        ("w_off", ctypes.c_int64),
        ("b_off", ctypes.c_int64),
        ("i_params", ctypes.c_int32 * 12),
        ("f_params", ctypes.c_float * 4),
    ]


def _pack_op_desc(d: dict) -> COpDesc:
    c = COpDesc()
    c.op = int(d["op"])
    ins = d["in"]
    c.n_in = len(ins)
    for k in range(min(4, len(ins))):
        c.in_tids[k] = int(ins[k])
    c.out_tid = int(d["out"])
    c.w_off = int(d["w_off"])
    c.b_off = int(d["b_off"])
    p = d.get("params", {})
    # i_params: cin/in_dim/num_heads/dim, cout/out_dim/head_dim/vocab, kh, kw, sh/scale_h, sw/scale_w, ph, pw, group, act, has_res, extra
    c.i_params[0] = int(p.get("cin", p.get("in_dim", p.get("num_heads", p.get("dim", 0)))))
    c.i_params[1] = int(p.get("cout", p.get("out_dim", p.get("head_dim", p.get("vocab_size", 0)))))
    c.i_params[2] = int(p.get("kh", 0))
    c.i_params[3] = int(p.get("kw", 0))
    c.i_params[4] = int(p.get("sh", p.get("scale_h", 1)))
    c.i_params[5] = int(p.get("sw", p.get("scale_w", 1)))
    c.i_params[6] = int(p.get("ph", 0))
    c.i_params[7] = int(p.get("pw", 0))
    c.i_params[8] = int(p.get("group", 1))
    c.i_params[9] = int(p.get("act", 0))
    c.i_params[10] = int(p.get("has_res", 0))
    c.i_params[11] = int(p.get("extra", 0))
    c.f_params[0] = float(p.get("eps", p.get("scale", 0.0)))
    return c


class NativeCudaEngine:
    """Low-level wrapper around rapidocr_cuda_sm50.dll."""

    def __init__(
        self,
        dll_path: Optional[Path] = None,
        cubin_path: Optional[Path] = None,
        use_cuda_graphs: bool = False,
    ):
        for sub in ["cuda_runtime/bin", "cublas/bin", "cuda_nvrtc/bin"]:
            p = VENV_NVIDIA / sub
            if p.exists():
                os.add_dll_directory(str(p))
                os.environ["PATH"] = str(p) + os.pathsep + os.environ.get("PATH", "")

        dll_p = dll_path or (BUILD_DIR / "rapidocr_cuda_sm50.dll")
        cubin_p = cubin_path or (BUILD_DIR / "kernels_sm50.cubin")
        cublas_p = VENV_NVIDIA / "cublas" / "bin" / "cublas64_12.dll"

        self.dll = ctypes.CDLL(str(dll_p))
        self.dll.r950m_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        self.dll.r950m_init.restype = ctypes.c_void_p
        self.dll.r950m_set_graphs.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.dll.r950m_set_graphs.restype = None
        self.dll.r950m_load_model.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(COpDesc),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self.dll.r950m_load_model.restype = ctypes.c_void_p
        self.dll.r950m_run_fp32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
        ]
        self.dll.r950m_run_fp32.restype = ctypes.c_int
        self.dll.r950m_run_u8_bgr.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
        ]
        self.dll.r950m_run_u8_bgr.restype = ctypes.c_int
        self.dll.r950m_run_u8_bgr_masked.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
        ]
        self.dll.r950m_run_u8_bgr_masked.restype = ctypes.c_int
        self.dll.r950m_free_model.argtypes = [ctypes.c_void_p]
        self.dll.r950m_destroy.argtypes = [ctypes.c_void_p]

        self.ctx = self.dll.r950m_init(str(cubin_p).encode(), str(cublas_p).encode(), 1 if use_cuda_graphs else 0)
        if not self.ctx:
            raise RuntimeError("r950m_init failed!")
        self._models: List[int] = []

    def load_model(self, prefix: Path) -> Tuple[int, dict]:
        ir = json.loads(Path(str(prefix) + ".r950m.json").read_text(encoding="utf-8"))
        bin_p = Path(str(prefix) + ".r950m.bin")
        ops_c = (COpDesc * len(ir["ops"]))(*[_pack_op_desc(op) for op in ir["ops"]])
        h = self.dll.r950m_load_model(
            self.ctx,
            str(bin_p).encode(),
            ops_c,
            len(ir["ops"]),
            int(ir["num_tensors"]),
            int(ir["input_tid"]),
            int(ir["output_tid"]),
            1 if ir.get("is_rec_argmax", False) else 0,
        )
        if not h:
            raise RuntimeError(f"r950m_load_model failed for {prefix}")
        self._models.append(h)
        return h, ir

    def run_det(self, handle: int, x_nchw: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x_nchw, dtype=np.float32)
        b, c, h, w = x.shape
        out = np.empty((b, 1, h, w), dtype=np.float32)
        os4 = (ctypes.c_int * 4)()
        rc = self.dll.r950m_run_fp32(handle, x.ctypes.data, b, c, h, w, out.ctypes.data, os4)
        if rc != 0:
            raise RuntimeError(f"r950m_run_fp32 (det) failed rc={rc}")
        return out

    def run_det_u8(self, handle: int, img_bgr_hwc: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(img_bgr_hwc, dtype=np.uint8)
        h, w, _ = x.shape
        out = np.empty((1, 1, h, w), dtype=np.float32)
        os4 = (ctypes.c_int * 4)()
        rc = self.dll.r950m_run_u8_bgr(handle, x.ctypes.data, 1, h, w, out.ctypes.data, os4)
        if rc != 0:
            raise RuntimeError(f"r950m_run_u8_bgr (det) failed rc={rc}")
        return out

    def run_cls(self, handle: int, x_nchw: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x_nchw, dtype=np.float32)
        b, c, h, w = x.shape
        out = np.empty((b, 2), dtype=np.float32)
        os4 = (ctypes.c_int * 4)()
        rc = self.dll.r950m_run_fp32(handle, x.ctypes.data, b, c, h, w, out.ctypes.data, os4)
        if rc != 0:
            raise RuntimeError(f"r950m_run_fp32 (cls) failed rc={rc}")
        return out

    def run_rec_argmax(self, handle: int, x_nchw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.ascontiguousarray(x_nchw, dtype=np.float32)
        b, c, h, w = x.shape
        # T = floor(w / 8) for PP-OCRv6_rec_medium (exact shape returned in os4)
        max_t = (w + 7) // 8 + 4
        raw = np.empty((b * max_t * 2,), dtype=np.float32)
        os4 = (ctypes.c_int * 4)()
        rc = self.dll.r950m_run_fp32(handle, x.ctypes.data, b, c, h, w, raw.ctypes.data, os4)
        if rc != 0:
            raise RuntimeError(f"r950m_run_fp32 (rec) failed rc={rc}")
        ob, ot = int(os4[0]), int(os4[1])
        m = ob * ot
        # Packed as [M] int32 idx then [M] float32 prob
        idx = np.frombuffer(raw[:m].tobytes(), dtype=np.int32).reshape(ob, ot).copy()
        prob = raw[m : 2 * m].reshape(ob, ot).copy()
        return idx, prob

    def run_cls_u8_masked(self, handle: int, imgs_bhwc: np.ndarray, rws: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(imgs_bhwc, dtype=np.uint8)
        r = np.ascontiguousarray(rws, dtype=np.int32)
        b, h, w, _ = x.shape
        out = np.empty((b, 2), dtype=np.float32)
        os4 = (ctypes.c_int * 4)()
        rc = self.dll.r950m_run_u8_bgr_masked(handle, x.ctypes.data, r.ctypes.data, b, h, w, out.ctypes.data, os4)
        if rc != 0:
            raise RuntimeError(f"r950m_run_u8_bgr_masked (cls) failed rc={rc}")
        return out

    def run_rec_argmax_u8_masked(self, handle: int, imgs_bhwc: np.ndarray, rws: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.ascontiguousarray(imgs_bhwc, dtype=np.uint8)
        r = np.ascontiguousarray(rws, dtype=np.int32)
        b, h, w, _ = x.shape
        max_t = (w + 7) // 8 + 4
        raw = np.empty((b * max_t * 2,), dtype=np.float32)
        os4 = (ctypes.c_int * 4)()
        rc = self.dll.r950m_run_u8_bgr_masked(handle, x.ctypes.data, r.ctypes.data, b, h, w, raw.ctypes.data, os4)
        if rc != 0:
            raise RuntimeError(f"r950m_run_u8_bgr_masked (rec) failed rc={rc}")
        ob, ot = int(os4[0]), int(os4[1])
        m = ob * ot
        idx = np.frombuffer(raw[:m].tobytes(), dtype=np.int32).reshape(ob, ot).copy()
        prob = raw[m : 2 * m].reshape(ob, ot).copy()
        return idx, prob

    def run_rec_argmax_u8(self, handle: int, imgs_bhwc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.ascontiguousarray(imgs_bhwc, dtype=np.uint8)
        b, h, w, _ = x.shape
        max_t = (w + 7) // 8 + 4
        raw = np.empty((b * max_t * 2,), dtype=np.float32)
        os4 = (ctypes.c_int * 4)()
        rc = self.dll.r950m_run_u8_bgr(handle, x.ctypes.data, b, h, w, raw.ctypes.data, os4)
        if rc != 0:
            raise RuntimeError(f"r950m_run_u8_bgr (rec) failed rc={rc}")
        ob, ot = int(os4[0]), int(os4[1])
        m = ob * ot
        idx = np.frombuffer(raw[:m].tobytes(), dtype=np.int32).reshape(ob, ot).copy()
        prob = raw[m : 2 * m].reshape(ob, ot).copy()
        return idx, prob

    def close(self) -> None:
        if getattr(self, "ctx", None):
            for h in self._models:
                self.dll.r950m_free_model(h)
            self._models.clear()
            self.dll.r950m_destroy(self.ctx)
            self.ctx = None


class NativeCudaOCRRunner:
    """Full end-to-end RapidOCR runner powered by our native VS 2022 + CUDA sm_50 engine."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.use_cuda_graphs = bool(cfg.get("use_cuda_graphs", False))
        self.use_gpu_u8 = bool(cfg.get("use_gpu_u8_preproc", False))
        self.rec_batch_num = int(cfg.get("rec_batch_num", 6))
        self.cls_batch_num = int(cfg.get("cls_batch_num", 64))
        self.tight_buckets = bool(cfg.get("rec_tight_buckets", False))
        self.rec_buckets = list(cfg.get("rec_buckets", [96, 160, 224, 320, 448, 640, 896, 1280, 1792, 2048]))
        self.rec_align_w = int(cfg.get("rec_align_w", 1))
        self.cls_zero_copy = bool(cfg.get("cls_zero_copy", True))
        self.det_limit_type = str(cfg.get("det_limit_type", "min"))
        self.det_limit_side_len = int(cfg.get("det_limit_side_len", 736))
        self.text_score = float(cfg.get("text_score", 0.5))
        self.cls_thresh = float(cfg.get("cls_thresh", 0.9))

        variant = str(cfg.get("model_variant", "")).strip()
        suf = f"_{variant}" if variant else ""
        det_name = str(cfg.get("det_ir_name", f"det_medium{suf}"))
        cls_name = str(cfg.get("cls_ir_name", f"cls_server{suf}"))
        rec_name = str(cfg.get("rec_ir_name", f"rec_medium{suf}"))

        self.engine = NativeCudaEngine(use_cuda_graphs=self.use_cuda_graphs)
        self.h_det, _ = self.engine.load_model(COMPILED_DIR / det_name)
        self.h_cls, _ = self.engine.load_model(COMPILED_DIR / cls_name)
        self.h_rec, rec_ir = self.engine.load_model(COMPILED_DIR / rec_name)

        self.det_pre = DetPreProcess(self.det_limit_side_len, self.det_limit_type, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        if bool(cfg.get("use_cpp_postproc", False)):
            from rapidocr_950m.fast_postproc import FastDBPostProcess
            self.det_post = FastDBPostProcess(
                thresh=0.3, box_thresh=0.5, max_candidates=1000, unclip_ratio=1.6, use_dilation=True
            )
        else:
            self.det_post = DBPostProcess(
                thresh=0.3, box_thresh=0.5, max_candidates=1000, unclip_ratio=1.6, use_dilation=True, score_mode="fast"
            )
        self.cls_post = ClsPostProcess(["0", "180"])
        self.rec_post = CTCLabelDecode(character=rec_ir["character_list"])

    def _run_det(self, img: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[List[float]]]:
        ori_shape = (img.shape[0], img.shape[1])
        if self.use_gpu_u8:
            resized = self.det_pre.resize(img)
            if resized is None:
                return None, None
            preds = self.engine.run_det_u8(self.h_det, resized)
        else:
            inp = self.det_pre(img)
            if inp is None:
                return None, None
            preds = self.engine.run_det(self.h_det, inp)
        boxes, scores = self.det_post(preds, ori_shape)
        if len(boxes) < 1:
            return None, None
        boxes = TextDetector.sorted_boxes(boxes)
        return boxes, scores

    def _run_cls(self, crop_list: List[np.ndarray]) -> List[np.ndarray]:
        img_list = crop_list if self.cls_zero_copy else [im.copy() for im in crop_list]
        n = len(img_list)
        if n == 0:
            return img_list
        # PP-OCRv5 cls_server expects [3, 80, 160] squeezed aspect
        img_h, img_w = 80, 160
        for beg in range(0, n, self.cls_batch_num):
            end = min(n, beg + self.cls_batch_num)
            bs = end - beg
            if self.use_gpu_u8:
                batch_u8 = np.empty((bs, img_h, img_w, 3), dtype=np.uint8)
                rws = np.empty((bs,), dtype=np.int32)
                for k, idx in enumerate(range(beg, end)):
                    im = img_list[idx]
                    h, w = im.shape[:2]
                    rw = min(img_w, int(math.ceil(img_h * (w / float(h)))))
                    rws[k] = rw
                    batch_u8[k, :, :rw, :] = cv2.resize(im, (rw, img_h), interpolation=cv2.INTER_LINEAR)
                probs = self.engine.run_cls_u8_masked(self.h_cls, batch_u8, rws)
            else:
                batch = np.zeros((bs, 3, img_h, img_w), dtype=np.float32)
                for k, idx in enumerate(range(beg, end)):
                    im = img_list[idx]
                    h, w = im.shape[:2]
                    rw = min(img_w, int(math.ceil(img_h * (w / float(h)))))
                    rz = cv2.resize(im, (rw, img_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                    rz = (rz.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
                    batch[k, :, :, :rw] = rz
                probs = self.engine.run_cls(self.h_cls, batch)
            cls_res = self.cls_post(probs)
            for k, (label, score) in enumerate(cls_res):
                if "180" in label and score > self.cls_thresh:
                    img_list[beg + k] = cv2.rotate(img_list[beg + k], 1)
        return img_list

    def _bucket_width(self, target_w: int) -> int:
        for b in self.rec_buckets:
            if target_w <= b:
                return b
        return ((target_w + 31) // 32) * 32

    def _run_rec(self, img_list: List[np.ndarray]) -> Tuple[List[str], List[float]]:
        n = len(img_list)
        if n == 0:
            return [], []
        img_h = 48
        widths = [im.shape[1] / float(im.shape[0]) for im in img_list]
        order = np.argsort(np.array(widths))
        rec_txts = [""] * n
        rec_scores = [0.0] * n

        # Group by tight bucket or sequential stock batching
        if self.tight_buckets:
            bucket_groups: Dict[int, List[int]] = {}
            for idx in order:
                need_w = int(math.ceil(img_h * widths[idx]))
                bw = self._bucket_width(max(need_w, 32))
                bucket_groups.setdefault(bw, []).append(int(idx))
            batches = []
            for bw in sorted(bucket_groups.keys()):
                idxs = bucket_groups[bw]
                for b0 in range(0, len(idxs), self.rec_batch_num):
                    batches.append((bw, idxs[b0 : b0 + self.rec_batch_num]))
        else:
            batches = []
            for b0 in range(0, n, self.rec_batch_num):
                idxs = [int(x) for x in order[b0 : min(n, b0 + self.rec_batch_num)]]
                max_wh = max([320.0 / 48.0] + [widths[i] for i in idxs])
                bw = int(img_h * max_wh)
                if self.rec_align_w > 1:
                    bw = max(320, ((bw + self.rec_align_w - 1) // self.rec_align_w) * self.rec_align_w)
                batches.append((bw, idxs))

        for bw, idxs in batches:
            bs = len(idxs)
            if self.use_gpu_u8:
                batch_u8 = np.empty((bs, img_h, bw, 3), dtype=np.uint8)
                rws = np.empty((bs,), dtype=np.int32)
                for k, idx in enumerate(idxs):
                    im = img_list[idx]
                    h, w = im.shape[:2]
                    rw = min(bw, int(math.ceil(img_h * (w / float(h)))))
                    rws[k] = rw
                    batch_u8[k, :, :rw, :] = cv2.resize(im, (rw, img_h))
                p_idx, p_prob = self.engine.run_rec_argmax_u8_masked(self.h_rec, batch_u8, rws)
            else:
                batch = np.zeros((bs, 3, img_h, bw), dtype=np.float32)
                for k, idx in enumerate(idxs):
                    im = img_list[idx]
                    h, w = im.shape[:2]
                    rw = min(bw, int(math.ceil(img_h * (w / float(h)))))
                    rz = cv2.resize(im, (rw, img_h)).astype(np.float32)
                    batch[k, :, :, :rw] = (rz.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
                p_idx, p_prob = self.engine.run_rec_argmax(self.h_rec, batch)

            line_res, _ = self.rec_post((p_idx, p_prob), False)
            for k, (txt, sc) in enumerate(line_res):
                orig_i = idxs[k]
                rec_txts[orig_i] = txt
                rec_scores[orig_i] = float(sc)

        return rec_txts, rec_scores

    def run_page(self, ori_img: np.ndarray) -> Dict[str, Any]:
        # Match RapidOCR preprocess_img exactly
        op_record: Dict[str, Any] = {}
        img, ratio_h, ratio_w = resize_image_within_bounds(ori_img, 30, 2000)
        op_record["preprocess"] = {"ratio_h": ratio_h, "ratio_w": ratio_w}
        img, op_record = apply_vertical_padding(img, op_record, 8, 30)

        t0 = time.perf_counter()
        boxes, _ = self._run_det(img)
        det_ms = (time.perf_counter() - t0) * 1000.0
        if boxes is None or len(boxes) == 0:
            return {"txts": [], "boxes": [], "scores": [], "elapse": {"det_ms": det_ms, "cls_ms": 0.0, "rec_ms": 0.0}}

        crops = [get_rotate_crop_image(img, b) for b in boxes]

        t1 = time.perf_counter()
        crops = self._run_cls(crops)
        cls_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        txts, scores = self._run_rec(crops)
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

    def run_stream(self, images: List[np.ndarray]) -> List[Dict[str, Any]]:
        """Pure GTX 950M producer-consumer streaming: CPU prefetches resize/pad of page N+1 while 950M runs page N."""
        import queue
        import threading

        n = len(images)
        results: List[Optional[Dict[str, Any]]] = [None] * n
        q_pre: "queue.Queue[Optional[Tuple[int, np.ndarray, np.ndarray, dict, Any]]]" = queue.Queue(maxsize=3)

        def _producer() -> None:
            for idx, ori_img in enumerate(images):
                op_record: Dict[str, Any] = {}
                img, ratio_h, ratio_w = resize_image_within_bounds(ori_img, 30, 2000)
                op_record["preprocess"] = {"ratio_h": ratio_h, "ratio_w": ratio_w}
                img, op_record = apply_vertical_padding(img, op_record, 8, 30)
                det_in = self.det_pre.resize(img) if self.use_gpu_u8 else self.det_pre(img)
                q_pre.put((idx, ori_img, img, op_record, det_in))
            q_pre.put(None)

        t = threading.Thread(target=_producer, daemon=True)
        t.start()
        while True:
            item = q_pre.get()
            if item is None:
                break
            idx, ori_img, img, op_record, det_in = item
            t0 = time.perf_counter()
            if det_in is None:
                boxes = None
            else:
                preds = self.engine.run_det_u8(self.h_det, det_in) if self.use_gpu_u8 else self.engine.run_det(self.h_det, det_in)
                boxes, _ = self.det_post(preds, (img.shape[0], img.shape[1]))
                if len(boxes) < 1:
                    boxes = None
                else:
                    boxes = TextDetector.sorted_boxes(boxes)
            det_ms = (time.perf_counter() - t0) * 1000.0
            if boxes is None or len(boxes) == 0:
                results[idx] = {"txts": [], "boxes": [], "scores": [], "elapse": {"det_ms": det_ms, "cls_ms": 0.0, "rec_ms": 0.0}}
                continue
            crops = [get_rotate_crop_image(img, b) for b in boxes]
            t1 = time.perf_counter()
            crops = self._run_cls(crops)
            cls_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            txts, scores = self._run_rec(crops)
            rec_ms = (time.perf_counter() - t2) * 1000.0
            ori_h, ori_w = ori_img.shape[:2]
            mapped_boxes = map_boxes_to_original(boxes, op_record, ori_h, ori_w)
            f_boxes, f_txts, f_scores = [], [], []
            for b, tx, sc in zip(mapped_boxes, txts, scores):
                if sc >= self.text_score:
                    f_boxes.append(b.tolist())
                    f_txts.append(tx)
                    f_scores.append(float(sc))
            results[idx] = {
                "txts": f_txts,
                "boxes": f_boxes,
                "scores": f_scores,
                "elapse": {"det_ms": det_ms, "cls_ms": cls_ms, "rec_ms": rec_ms},
            }
        t.join()
        return [r for r in results if r is not None]

    def close(self) -> None:
        self.engine.close()
