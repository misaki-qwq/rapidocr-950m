"""Fast C++ AVX2+OpenMP DBPostProcess replacement (zero Shapely/pyclipper Python loop overhead)."""
import ctypes
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


from .paths import BUILD_DIR


class FastDBPostProcess:
    def __init__(
        self,
        thresh: float = 0.3,
        box_thresh: float = 0.5,
        max_candidates: int = 1000,
        unclip_ratio: float = 1.6,
        use_dilation: bool = True,
        dll_path: Path = BUILD_DIR / "rapidocr_postproc.dll",
    ):
        self.thresh = thresh
        self.box_thresh = box_thresh
        self.max_candidates = max_candidates
        self.unclip_ratio = unclip_ratio
        self.min_size = 3
        self.dilation_kernel = np.ones((2, 2), dtype=np.uint8) if use_dilation else None

        self.dll = ctypes.CDLL(str(dll_path))
        self.dll.fast_db_score_and_unclip.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]

    @staticmethod
    def _mini_box(contour: np.ndarray) -> Tuple[np.ndarray, float]:
        rect = cv2.minAreaRect(contour)
        pts = cv2.boxPoints(rect)
        # Order clockwise: tl, tr, br, bl
        order = np.argsort(pts[:, 0])
        left = pts[order[:2]]
        right = pts[order[2:]]
        left = left[np.argsort(left[:, 1])]
        right = right[np.argsort(right[:, 1])]
        box = np.array([left[0], right[0], right[1], left[1]], dtype=np.float32)
        return box, float(min(rect[1]))

    def __call__(self, pred: np.ndarray, ori_shape: Tuple[int, int]) -> Tuple[np.ndarray, List[float]]:
        src_h, src_w = ori_shape
        pmap = np.ascontiguousarray(pred[0, 0], dtype=np.float32)
        h, w = pmap.shape
        mask = (pmap > self.thresh).astype(np.uint8)
        if self.dilation_kernel is not None:
            mask = cv2.dilate(mask, self.dilation_kernel)

        contours, _ = cv2.findContours(mask * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        n_cand = min(len(contours), self.max_candidates)
        if n_cand == 0:
            return np.empty((0, 4, 2), dtype=np.float32), []

        quads = []
        for idx in range(n_cand):
            box, sside = self._mini_box(contours[idx])
            if sside >= self.min_size:
                quads.append(box)
        if not quads:
            return np.empty((0, 4, 2), dtype=np.float32), []

        quads_arr = np.ascontiguousarray(np.stack(quads, axis=0), dtype=np.float32)
        n = quads_arr.shape[0]
        scores_out = np.empty((n,), dtype=np.float32)
        quads_out = np.empty((n, 4, 2), dtype=np.float32)
        valid_out = np.empty((n,), dtype=np.int32)

        self.dll.fast_db_score_and_unclip(
            pmap.ctypes.data, h, w,
            quads_arr.ctypes.data, n,
            self.box_thresh, self.unclip_ratio,
            src_w, src_h,
            scores_out.ctypes.data, quads_out.ctypes.data, valid_out.ctypes.data,
        )

        keep = valid_out == 1
        if not np.any(keep):
            return np.empty((0, 4, 2), dtype=np.float32), []
        out_boxes = quads_out[keep]
        out_scores = scores_out[keep].tolist()

        # Final width/height > 3 filter matching RapidOCR
        final_boxes, final_scores = [], []
        for b, sc in zip(out_boxes, out_scores):
            rw = int(np.linalg.norm(b[0] - b[1]))
            rh = int(np.linalg.norm(b[0] - b[3]))
            if rw > 3 and rh > 3:
                final_boxes.append(b)
                final_scores.append(sc)
        if not final_boxes:
            return np.empty((0, 4, 2), dtype=np.float32), []
        return np.array(final_boxes, dtype=np.float32), final_scores
