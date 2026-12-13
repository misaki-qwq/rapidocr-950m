#!/usr/bin/env python3
"""Install self-contained `rapidocr_cuda_sm50` runtime package + zero-patch auto-hook into a target Python.

Copies only the minimal production runtime payload (Python package, rapidocr_cuda_sm50.dll,
kernels_sm50.cubin, cublas64_12.dll, cublasLt64_12.dll, and compiled l0_compact models)
into the target Python's site-packages so it runs completely decoupled from this repo.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rapidocr_950m.paths import BUILD_DIR, COMPILED_DIR, get_nvidia_dir

PKG_SRC = ROOT / "src" / "rapidocr_cuda_sm50"
VERSION = "1.0.0"


def resolve_site_packages(target_python: str) -> Path:
    out = subprocess.check_output(
        [target_python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        text=True,
    ).strip()
    return Path(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Install standalone rapidocr_cuda_sm50 plugin")
    ap.add_argument("--target-python", default=sys.executable, help="Path to target python.exe")
    ap.add_argument("--variant", default="l0_compact", help="Compiled model variant (default: l0_compact)")
    ap.add_argument("--build-dir", type=Path, default=BUILD_DIR)
    ap.add_argument("--compiled-dir", type=Path, default=COMPILED_DIR)
    ap.add_argument("--nvidia-dir", type=Path, default=get_nvidia_dir())
    args = ap.parse_args()

    site_packages = resolve_site_packages(args.target_python)
    pkg_dst = site_packages / "rapidocr_cuda_sm50"
    bin_dst = pkg_dst / "assets" / "bin"
    mod_dst = pkg_dst / "assets" / "models"
    dist_info = site_packages / f"rapidocr_cuda_sm50-{VERSION}.dist-info"

    bin_dst.mkdir(parents=True, exist_ok=True)
    mod_dst.mkdir(parents=True, exist_ok=True)
    dist_info.mkdir(parents=True, exist_ok=True)

    # 1. Copy Python package source files
    for py_file in PKG_SRC.glob("*.py"):
        shutil.copy2(py_file, pkg_dst / py_file.name)

    # 2. Copy native runtime binaries & cuBLAS 12 DLLs
    bin_sources = [
        args.build_dir / "rapidocr_cuda_sm50.dll",
        args.build_dir / "kernels_sm50.cubin",
        args.nvidia_dir / "cublas" / "bin" / "cublas64_12.dll",
        args.nvidia_dir / "cublas" / "bin" / "cublasLt64_12.dll",
    ]
    for src in bin_sources:
        if not src.exists():
            raise FileNotFoundError(f"Required runtime binary not found: {src}")
        shutil.copy2(src, bin_dst / src.name)

    # 3. Copy compiled models
    suf = f"_{args.variant}" if args.variant else ""
    for base in ("det_medium", "cls_server", "rec_medium"):
        for ext in (".r950m.bin", ".r950m.json"):
            src = args.compiled_dir / f"{base}{suf}{ext}"
            if not src.exists():
                raise FileNotFoundError(f"Required compiled model not found: {src}")
            shutil.copy2(src, mod_dst / src.name)

    # 4. Write minimal PEP 376 dist-info and stdlib-only auto-hook .pth
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\n"
        f"Name: rapidocr-cuda-sm50\n"
        f"Version: {VERSION}\n"
        f"Summary: Self-contained native GTX 950M (Maxwell sm_50) CUDA inference backend and auto-hook for RapidOCR\n"
        f"Requires-Python: >=3.11\n",
        encoding="utf-8",
    )
    (dist_info / "INSTALLER").write_text("local\n", encoding="utf-8")
    (site_packages / "rapidocr_cuda_sm50_autohook.pth").write_text(
        "import rapidocr_cuda_sm50._autohook as _h; _h.install()\n",
        encoding="utf-8",
    )

    total_mb = sum(p.stat().st_size for p in pkg_dst.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"[OK] Installed standalone rapidocr_cuda_sm50 ({total_mb:.2f} MB) into {site_packages}")


if __name__ == "__main__":
    main()
