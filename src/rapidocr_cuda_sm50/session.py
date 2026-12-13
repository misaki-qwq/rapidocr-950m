"""Drop-in RapidOCR InferSession adapter powered by standalone rapidocr_cuda_sm50."""

import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from rapidocr.inference_engine.base import InferSession
from rapidocr.utils.log import logger
from rapidocr.utils.typings import TaskType

from .engine import MODELS_DIR, NativeCudaEngine

_ENGINE_LOCK = threading.Lock()
_SHARED_ENGINE: Optional[NativeCudaEngine] = None
_SHARED_MODELS: Dict[str, Tuple[int, dict]] = {}
# Above a 4K-capped 2000x1500 page (2,983,936 px); guards extreme aspect-ratio upscaling bombs
_MAX_DET_PIXELS = 3_000_000
_GUARD_TARGET_PIXELS = 2_400_000


def _get_shared_engine(use_cuda_graphs: bool = True) -> NativeCudaEngine:
    global _SHARED_ENGINE
    with _ENGINE_LOCK:
        if _SHARED_ENGINE is None:
            _SHARED_ENGINE = NativeCudaEngine(use_cuda_graphs=use_cuda_graphs)
        return _SHARED_ENGINE


def _get_or_load_model(engine: NativeCudaEngine, ir_prefix: Path) -> Tuple[int, dict]:
    key = str(ir_prefix)
    with _ENGINE_LOCK:
        if key not in _SHARED_MODELS:
            _SHARED_MODELS[key] = engine.load_model(ir_prefix)
        return _SHARED_MODELS[key]


class CudaSm50InferSession(InferSession):
    """First-class RapidOCR InferSession for NVIDIA GeForce GTX 950M (Maxwell sm_50)."""

    def __init__(self, cfg: Any):
        self.cfg = cfg
        self.task_type = cfg.task_type
        self._fallback = None
        self._ir: Dict[str, Any] = {}
        self._handle: Optional[int] = None
        self._engine: Optional[NativeCudaEngine] = None

        eng_cfg = cfg.get("engine_cfg", {}) or {}
        variant = os.environ.get("RAPIDOCR_950M_VARIANT") or str(
            eng_cfg.get("model_variant", "l0_compact")
        )
        use_graphs = bool(eng_cfg.get("use_cuda_graphs", True))
        custom_path = cfg.get("model_path", None)

        task_spec_map = {
            TaskType.DET: ("det_medium", "medium"),
            TaskType.CLS: ("cls_server", "server"),
            TaskType.REC: ("rec_medium", "medium"),
        }
        spec = task_spec_map.get(self.task_type)
        base_name, expected_mtype = spec if spec else (None, None)

        req_mtype = cfg.get("model_type", None)
        req_mtype_val = getattr(req_mtype, "value", str(req_mtype).lower() if req_mtype else None)
        mtype_mismatch = (
            expected_mtype is not None
            and req_mtype_val is not None
            and req_mtype_val != expected_mtype
        )

        suf = f"_{variant}" if variant else ""
        ir_prefix = MODELS_DIR / f"{base_name}{suf}" if base_name else None

        if (
            custom_path is not None
            or mtype_mismatch
            or ir_prefix is None
            or not Path(str(ir_prefix) + ".r950m.json").exists()
        ):
            logger.warning(
                "CudaSm50InferSession: custom/mismatched model or missing IR (%s); falling back to ONNXRuntime.",
                ir_prefix,
            )
            self._init_fallback(cfg)
            return

        try:
            self._engine = _get_shared_engine(use_cuda_graphs=use_graphs)
            self._handle, self._ir = _get_or_load_model(self._engine, ir_prefix)
            logger.info("CudaSm50InferSession loaded %s (graphs=%s)", ir_prefix.name, use_graphs)
        except Exception as exc:
            logger.warning("CudaSm50InferSession GPU init failed (%s); falling back to ONNXRuntime.", exc)
            self._engine = None
            self._handle = None
            self._init_fallback(cfg)

    def _init_fallback(self, cfg: Any) -> None:
        from omegaconf import OmegaConf
        from rapidocr.inference_engine.onnxruntime import OrtInferSession

        fb_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
        fb_cfg.engine_type = "onnxruntime"
        if "engine_cfg" not in fb_cfg or fb_cfg.engine_cfg is None:
            fb_cfg.engine_cfg = OmegaConf.create(
                {
                    "enable_cpu_mem_arena": True,
                    "intra_op_num_threads": 4,
                    "inter_op_num_threads": 1,
                }
            )
        self._fallback = OrtInferSession(fb_cfg)

    def __call__(self, input_content: np.ndarray) -> np.ndarray:
        if self._fallback is not None:
            return self._fallback(input_content)
        assert self._engine is not None and self._handle is not None
        with _ENGINE_LOCK:
            if self.task_type == TaskType.DET:
                if (
                    input_content.ndim == 4
                    and input_content.shape[0] == 1
                    and input_content.shape[1] == 3
                ):
                    _, _, h, w = input_content.shape
                    if h * w > _MAX_DET_PIXELS:
                        scale = (_GUARD_TARGET_PIXELS / float(h * w)) ** 0.5
                        hs = max(32, int(round(h * scale / 32.0)) * 32)
                        ws = max(32, int(round(w * scale / 32.0)) * 32)
                        scaled = np.empty((1, 3, hs, ws), dtype=np.float32)
                        for c_idx in range(3):
                            scaled[0, c_idx] = cv2.resize(
                                input_content[0, c_idx],
                                (ws, hs),
                                interpolation=cv2.INTER_LINEAR,
                            )
                        out_small = self._engine.run_det(self._handle, scaled)
                        out_full = cv2.resize(
                            out_small[0, 0], (w, h), interpolation=cv2.INTER_LINEAR
                        )
                        return out_full.reshape(1, 1, h, w)
                return self._engine.run_det(self._handle, input_content)
            if self.task_type == TaskType.CLS:
                return self._engine.run_cls(self._handle, input_content)
            raise RuntimeError("For Rec task, RapidOCR should call infer_argmax() directly.")

    def infer_argmax(self, input_content: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self._fallback is not None:
            return self._fallback.infer_argmax(input_content)
        assert self._engine is not None and self._handle is not None
        with _ENGINE_LOCK:
            return self._engine.run_rec_argmax(self._handle, input_content)

    def have_key(self, key: str = "character") -> bool:
        if self._fallback is not None:
            return self._fallback.have_key(key)
        return key == "character" and "character_list" in self._ir

    def get_character_list(self, key: str = "character") -> List[str]:
        if self._fallback is not None:
            return self._fallback.get_character_list(key)
        return list(self._ir["character_list"])
