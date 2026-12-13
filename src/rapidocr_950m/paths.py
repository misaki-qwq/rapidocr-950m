"""Centralized, environment-configurable runtime and cache path resolution.

Zero hardcoded user or drive-letter paths: override via environment variables
(`RAPIDOCR_950M_CACHE_DIR`, `RAPIDOCR_MODELS_DIR`, `RAPIDOCR_NVIDIA_DIR`, `VS2022_VCVARS`).
"""

import importlib
import os
import subprocess
from pathlib import Path
from typing import Optional

CACHE_DIR = Path(os.environ.get("RAPIDOCR_950M_CACHE_DIR", Path.cwd() / ".cache"))
BUILD_DIR = Path(os.environ.get("RAPIDOCR_950M_BUILD_DIR", CACHE_DIR / "builds"))
OPT_DIR = Path(os.environ.get("RAPIDOCR_950M_OPT_DIR", CACHE_DIR / "models-opt"))
COMPILED_DIR = Path(os.environ.get("RAPIDOCR_950M_COMPILED_DIR", OPT_DIR / "compiled"))
DATASET_DIR = Path(os.environ.get("RAPIDOCR_950M_DATASET_DIR", CACHE_DIR / "dataset"))
CALIB_DIR = Path(os.environ.get("RAPIDOCR_950M_CALIB_DIR", CACHE_DIR / "calib"))
OV_CACHE_DIR = Path(os.environ.get("RAPIDOCR_950M_OV_CACHE_DIR", CACHE_DIR / "ov_cache"))
TMP_DIR = Path(os.environ.get("RAPIDOCR_950M_TMP_DIR", CACHE_DIR / "tmp"))


def get_rapidocr_models_dir() -> Path:
    env = os.environ.get("RAPIDOCR_MODELS_DIR")
    if env:
        return Path(env)
    try:
        mod = importlib.import_module("rapidocr")
        if getattr(mod, "__file__", None):
            return Path(mod.__file__).resolve().parent / "models"
    except Exception:
        pass
    return CACHE_DIR / "rapidocr-models"


def get_nvidia_dir() -> Path:
    env = os.environ.get("RAPIDOCR_NVIDIA_DIR")
    if env:
        return Path(env)
    try:
        nv = importlib.import_module("nvidia")
        paths = list(getattr(nv, "__path__", []))
        if paths:
            return Path(paths[0])
    except Exception:
        pass
    return CACHE_DIR / "venv" / "Lib" / "site-packages" / "nvidia"


def find_vs2022_vcvars() -> Optional[Path]:
    env = os.environ.get("VS2022_VCVARS")
    if env:
        p = Path(env)
        if p.exists():
            return p

    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / (
        r"Microsoft Visual Studio\Installer\vswhere.exe"
    )
    if vswhere.exists():
        try:
            out = subprocess.check_output(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).strip()
            if out:
                cand = Path(out) / r"VC\Auxiliary\Build\vcvars64.bat"
                if cand.exists():
                    return cand
        except Exception:
            pass

    pf = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    for edition in ("BuildTools", "Community", "Professional", "Enterprise"):
        cand = pf / "Microsoft Visual Studio" / "2022" / edition / r"VC\Auxiliary\Build\vcvars64.bat"
        if cand.exists():
            return cand
    return None


def resolve_manifest_path(manifest_path: str) -> Path:
    p = Path(manifest_path)
    if p.exists():
        return p
    alt = CACHE_DIR / p
    if alt.exists():
        return alt
    return p
