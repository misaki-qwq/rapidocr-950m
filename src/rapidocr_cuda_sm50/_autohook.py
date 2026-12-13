"""Zero-overhead stdlib-only import hook that auto-attaches cuda_sm50 to any installed RapidOCR.

Survives `pip install -U rapidocr` automatically because site-packages/rapidocr/ is never mutated on disk.
Set environment variable `RAPIDOCR_CUDA_SM50_DISABLE=1` to disable cleanly at any time.
"""

from enum import Enum
import importlib.abc
import os
from pathlib import Path
import sys


def _is_disabled() -> bool:
    return os.environ.get("RAPIDOCR_CUDA_SM50_DISABLE") == "1"


def _hook_typings(mod) -> None:
    if _is_disabled():
        return
    try:
        orig = getattr(mod, "EngineType", None)
        if orig is None or hasattr(orig, "CUDA_SM50"):
            return
        members = [(m.name, m.value) for m in orig] + [("CUDA_SM50", "cuda_sm50")]
        extended = Enum(
            "EngineType",
            members,
            module=mod.__name__,
            qualname="EngineType",
        )
        mod.EngineType = extended
    except Exception:
        pass


def _hook_base(mod) -> None:
    if _is_disabled():
        return
    try:
        orig_get_engine = getattr(mod, "get_engine", None)
        if orig_get_engine is None or getattr(orig_get_engine, "_r950m_hooked", False):
            return

        def _hooked_get_engine(engine_type):
            if getattr(engine_type, "value", engine_type) == "cuda_sm50":
                mod.logger.info("Using engine_name: cuda_sm50")
                from rapidocr_cuda_sm50.session import CudaSm50InferSession

                return CudaSm50InferSession
            return orig_get_engine(engine_type)

        _hooked_get_engine._r950m_hooked = True  # type: ignore[attr-defined]
        mod.get_engine = _hooked_get_engine
    except Exception:
        pass


def _hook_main(mod) -> None:
    if _is_disabled():
        return
    try:
        cls = getattr(mod, "RapidOCR", None)
        if cls is None:
            return
        orig_load_config = getattr(cls, "_load_config", None)
        if orig_load_config is None or getattr(orig_load_config, "_r950m_hooked", False):
            return

        def _hooked_load_config(self, config_path, params):
            if _is_disabled() or (config_path is not None and Path(config_path).exists()):
                return orig_load_config(self, config_path, params)
            try:
                from omegaconf import open_dict
                from rapidocr.utils.typings import EngineType, ModelType, OCRVersion

                cfg = mod.ParseParams.load(mod.DEFAULT_CFG_PATH)
                with open_dict(cfg.EngineConfig):
                    cfg.EngineConfig.cuda_sm50 = {
                        "model_variant": "l0_compact",
                        "use_cuda_graphs": True,
                    }

                cuda_eng = EngineType.CUDA_SM50
                cfg.Det.engine_type = cuda_eng
                if hasattr(ModelType, "MEDIUM"):
                    cfg.Det.model_type = ModelType.MEDIUM
                if hasattr(OCRVersion, "PPOCRV6"):
                    cfg.Det.ocr_version = OCRVersion.PPOCRV6

                cfg.Cls.engine_type = cuda_eng
                if hasattr(ModelType, "SERVER"):
                    cfg.Cls.model_type = ModelType.SERVER
                if hasattr(OCRVersion, "PPOCRV5"):
                    cfg.Cls.ocr_version = OCRVersion.PPOCRV5
                cfg.Cls.cls_image_shape = [3, 80, 160]
                cfg.Cls.cls_batch_num = 16

                cfg.Rec.engine_type = cuda_eng
                if hasattr(ModelType, "MEDIUM"):
                    cfg.Rec.model_type = ModelType.MEDIUM
                if hasattr(OCRVersion, "PPOCRV6"):
                    cfg.Rec.ocr_version = OCRVersion.PPOCRV6

                if params:
                    cfg = mod.ParseParams.update_batch(cfg, params)

                if cfg.Global.model_root_dir is None:
                    cfg.Global.model_root_dir = mod.root_dir / "models"
                return cfg
            except Exception as exc:
                mod.logger.warning(
                    "rapidocr_cuda_sm50 auto-hook fell back to stock config (%s)", exc
                )
                return orig_load_config(self, config_path, params)

        _hooked_load_config._r950m_hooked = True  # type: ignore[attr-defined]
        cls._load_config = _hooked_load_config
    except Exception:
        pass


_TARGET_HOOKS = {
    "rapidocr.utils.typings": _hook_typings,
    "rapidocr.inference_engine.base": _hook_base,
    "rapidocr.main": _hook_main,
}


class _PostExecLoader(importlib.abc.Loader):
    def __init__(self, real_loader, hook):
        self._real = real_loader
        self._hook = hook

    def create_module(self, spec):
        if hasattr(self._real, "create_module"):
            return self._real.create_module(spec)
        return None

    def exec_module(self, module):
        self._real.exec_module(module)
        self._hook(module)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _RapidOCRHookFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._in_progress = set()

    def find_spec(self, fullname, path, target=None):
        hook = _TARGET_HOOKS.get(fullname)
        if hook is None or fullname in self._in_progress or _is_disabled():
            return None
        self._in_progress.add(fullname)
        try:
            for finder in list(sys.meta_path):
                if finder is self or isinstance(finder, _RapidOCRHookFinder):
                    continue
                if not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostExecLoader(spec.loader, hook)
                    return spec
            return None
        finally:
            self._in_progress.discard(fullname)


def install() -> None:
    if _is_disabled():
        return
    if not any(isinstance(f, _RapidOCRHookFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _RapidOCRHookFinder())
    for mod_name, hook in _TARGET_HOOKS.items():
        if mod_name in sys.modules:
            hook(sys.modules[mod_name])
