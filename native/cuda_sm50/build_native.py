#!/usr/bin/env python3
"""Build script for RapidOCR-950M native CUDA sm_50 cubin + VS 2022 C++20 DLL."""
import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rapidocr_950m.paths import BUILD_DIR, find_vs2022_vcvars, get_nvidia_dir

CUDA_DIR = ROOT / "native" / "cuda_sm50"
VENV_NVIDIA = get_nvidia_dir()
PTXAS_EXE = VENV_NVIDIA / "cuda_nvcc" / "bin" / "ptxas.exe"
NVRTC_DLL = VENV_NVIDIA / "cuda_nvrtc" / "bin" / "nvrtc64_120_0.dll"
CUDA_INC = VENV_NVIDIA / "cuda_runtime" / "include"
NVCC_INC = VENV_NVIDIA / "cuda_nvcc" / "include"
CUBLAS_INC = VENV_NVIDIA / "cublas" / "include"
CUDA_LIB = VENV_NVIDIA / "cuda_runtime" / "lib" / "x64" / "cuda.lib"
VS2022_VCVARS = find_vs2022_vcvars()


def build_cubin(cu_path: Path, cubin_out: Path, fast_math: bool = True) -> str:
    import os
    nvrtc_dir = NVRTC_DLL.parent
    os.add_dll_directory(str(nvrtc_dir))
    os.environ["PATH"] = str(nvrtc_dir) + os.pathsep + os.environ.get("PATH", "")
    src = cu_path.read_text(encoding="utf-8")
    nvrtc = ctypes.CDLL(str(NVRTC_DLL))
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), cu_path.name.encode(), 0, None, None)
    assert rc == 0, f"nvrtcCreateProgram failed: {rc}"
    opt_list = [b"--gpu-architecture=compute_50"]
    if fast_math:
        opt_list.append(b"--use_fast_math")
    opts = (ctypes.c_char_p * len(opt_list))(*opt_list)
    rc = nvrtc.nvrtcCompileProgram(prog, len(opt_list), opts)
    log_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    log_buf = ctypes.create_string_buffer(log_sz.value)
    nvrtc.nvrtcGetProgramLog(prog, log_buf)
    if rc != 0:
        raise RuntimeError(f"NVRTC compile failed ({rc}):\n{log_buf.value.decode()}")
    ptx_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx_buf)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    cubin_out.parent.mkdir(parents=True, exist_ok=True)
    ptx_out = cubin_out.with_suffix(".ptx")
    ptx_out.write_bytes(ptx_buf.raw[: ptx_sz.value])

    r = subprocess.run(
        [str(PTXAS_EXE), "-arch=sm_50", "-O3", "-v", str(ptx_out), "-o", str(cubin_out)],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ptxas failed:\n{r.stdout}\n{r.stderr}")
    report = (r.stdout + "\n" + r.stderr).strip()
    print(f"[CUBIN OK] {cubin_out} ({cubin_out.stat().st_size / 1024:.1f} KB)")
    print(report)
    return report


def build_dll(cpp_path: Path, dll_out: Path, extra_link: str = "") -> None:
    assert VS2022_VCVARS is not None and VS2022_VCVARS.exists(), (
        "VS 2022 vcvars64.bat not found; set VS2022_VCVARS environment variable."
    )
    dll_out.parent.mkdir(parents=True, exist_ok=True)
    obj_out = dll_out.with_suffix(".obj")
    bat_path = dll_out.with_suffix(".build.bat")
    link_part = f" /link {extra_link}" if extra_link else ""
    bat_content = (
        "@echo off\r\n"
        f'call "{VS2022_VCVARS}" >nul\r\n'
        "if errorlevel 1 exit /b 1\r\n"
        f'cl.exe /nologo /utf-8 /O2 /arch:AVX2 /fp:fast /openmp /std:c++20 /EHsc /MD /LD '
        f'/I"{CUDA_INC}" /I"{NVCC_INC}" /I"{CUBLAS_INC}" '
        f'"{cpp_path}" /Fo"{obj_out}" /Fe"{dll_out}"{link_part}\r\n'
    )
    bat_path.write_text(bat_content, encoding="utf-8")
    r = subprocess.run(["cmd.exe", "/c", str(bat_path)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"VS 2022 cl.exe failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")
    print(f"[DLL OK] {dll_out} ({dll_out.stat().st_size / 1024:.1f} KB)")
    if r.stdout.strip():
        print(r.stdout.strip())


def main() -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    build_cubin(CUDA_DIR / "kernels.cu", BUILD_DIR / "kernels_sm50.cubin", fast_math=True)
    if VS2022_VCVARS is not None and VS2022_VCVARS.exists():
        build_dll(CUDA_DIR / "engine.cpp", BUILD_DIR / "rapidocr_cuda_sm50.dll", extra_link=f'"{CUDA_LIB}"')
        post_cpp = ROOT / "native" / "cpp_postproc" / "postproc.cpp"
        if post_cpp.exists():
            build_dll(post_cpp, BUILD_DIR / "rapidocr_postproc.dll")
    else:
        print(f"[INFO] VS 2022 still finishing install ({VS2022_VCVARS} not ready yet); cubin built successfully.")


if __name__ == "__main__":
    main()
