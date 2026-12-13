#!/usr/bin/env python3
"""Hardware micro-benchmark probe for GTX 950M (sm_50 via NVRTC+ptxas+CUDA Driver+cuBLAS+cuDNN),
Intel HD Graphics 530 (OpenVINO GPU.0 FP16), and Intel Core i5-6300HQ (OpenVINO CPU FP32).

Produces configs/hw_measured.json and feeds scripts/ceiling.py to build THEORY.md.
"""
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import openvino as ov


import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
from rapidocr_950m.paths import TMP_DIR, get_nvidia_dir

VENV_NVIDIA = get_nvidia_dir()
CUDA_RT_INC = VENV_NVIDIA / "cuda_runtime" / "include"
PTXAS_EXE = VENV_NVIDIA / "cuda_nvcc" / "bin" / "ptxas.exe"


def _add_nvidia_dll_dirs() -> None:
    for sub in ["cuda_runtime/bin", "cublas/bin", "cuda_nvrtc/bin", "cudnn/bin"]:
        p = VENV_NVIDIA / sub
        if p.exists():
            os.add_dll_directory(str(p))
            os.environ["PATH"] = str(p) + os.pathsep + os.environ.get("PATH", "")


CUDA_KERNELS_SRC = r"""
extern "C" {

__global__ void copy_float4(const float4* __restrict__ src, float4* __restrict__ dst, unsigned long long n4) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = idx; i < n4; i += stride) {
        dst[i] = __ldg(&src[i]);
    }
}

__device__ __forceinline__ float half_to_float(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short float_to_half(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__global__ void fp16_storage_scale(const uint4* __restrict__ src, uint4* __restrict__ dst, unsigned long long n8, float scale) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = idx; i < n8; i += stride) {
        uint4 v = __ldg(&src[i]);
        unsigned short* ih = reinterpret_cast<unsigned short*>(&v);
        uint4 out;
        unsigned short* oh = reinterpret_cast<unsigned short*>(&out);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float f = half_to_float(ih[k]) * scale + 0.01f;
            oh[k] = float_to_half(f);
        }
        dst[i] = out;
    }
}

__global__ void empty_kernel(float* p) {
    if (threadIdx.x == 0 && blockIdx.x == 0) p[0] += 1.0f;
}

// Maxwell sm_50 64x64x8 double-buffered register-blocked SGEMM (16x16 threads, 4x4 micro-tile)
__global__ void sm50_sgemm_64x64(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[2][8][65];
    __shared__ float Bs[2][8][65];
    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int bx = blockIdx.x * 64, by = blockIdx.y * 64;
    float acc[4][4] = {{0.f}};

    int num_tiles = (K + 7) >> 3;
    int cur = 0;
    if (num_tiles > 0) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 256;
            int ar = idx >> 3, ac = idx & 7;
            int gm = by + ar, gk = ac;
            As[0][ac][ar] = (gm < M && gk < K) ? __ldg(&A[gm * K + gk]) : 0.f;
            int br = idx >> 6, bc = idx & 63;
            int gkb = br, gn = bx + bc;
            Bs[0][br][bc] = (gkb < K && gn < N) ? __ldg(&B[gkb * N + gn]) : 0.f;
        }
    }
    __syncthreads();

    for (int t = 0; t < num_tiles; ++t) {
        int nxt = cur ^ 1;
        if (t + 1 < num_tiles) {
            int k0 = (t + 1) << 3;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int idx = tid + p * 256;
                int ar = idx >> 3, ac = idx & 7;
                int gm = by + ar, gk = k0 + ac;
                As[nxt][ac][ar] = (gm < M && gk < K) ? __ldg(&A[gm * K + gk]) : 0.f;
                int br = idx >> 6, bc = idx & 63;
                int gkb = k0 + br, gn = bx + bc;
                Bs[nxt][br][bc] = (gkb < K && gn < N) ? __ldg(&B[gkb * N + gn]) : 0.f;
            }
        }
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            float a0 = As[cur][kk][ty*4+0], a1 = As[cur][kk][ty*4+1], a2 = As[cur][kk][ty*4+2], a3 = As[cur][kk][ty*4+3];
            float b0 = Bs[cur][kk][tx*4+0], b1 = Bs[cur][kk][tx*4+1], b2 = Bs[cur][kk][tx*4+2], b3 = Bs[cur][kk][tx*4+3];
            acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a0, b1, acc[0][1]); acc[0][2] = fmaf(a0, b2, acc[0][2]); acc[0][3] = fmaf(a0, b3, acc[0][3]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]); acc[1][2] = fmaf(a1, b2, acc[1][2]); acc[1][3] = fmaf(a1, b3, acc[1][3]);
            acc[2][0] = fmaf(a2, b0, acc[2][0]); acc[2][1] = fmaf(a2, b1, acc[2][1]); acc[2][2] = fmaf(a2, b2, acc[2][2]); acc[2][3] = fmaf(a2, b3, acc[2][3]);
            acc[3][0] = fmaf(a3, b0, acc[3][0]); acc[3][1] = fmaf(a3, b1, acc[3][1]); acc[3][2] = fmaf(a3, b2, acc[3][2]); acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }
        cur = nxt;
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gm = by + ty * 4 + i;
        if (gm < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gn = bx + tx * 4 + j;
                if (gn < N) C[gm * N + gn] = acc[i][j];
            }
        }
    }
}

}
"""


def compile_sm50_cubin(src: str) -> tuple:
    """Compile CUDA C++ to PTX via NVRTC, then to native sm_50 SASS cubin via ptxas -v."""
    nvrtc = ctypes.CDLL(str(VENV_NVIDIA / "cuda_nvrtc" / "bin" / "nvrtc64_120_0.dll"))
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"hw_probe.cu", 0, None, None)
    assert rc == 0, f"nvrtcCreateProgram failed: {rc}"
    opts = (ctypes.c_char_p * 2)(b"--gpu-architecture=compute_50", b"--use_fast_math")
    rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
    log_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    log_buf = ctypes.create_string_buffer(log_sz.value)
    nvrtc.nvrtcGetProgramLog(prog, log_buf)
    if rc != 0:
        raise RuntimeError(f"NVRTC compile error ({rc}):\n{log_buf.value.decode()}")
    ptx_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx_buf)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    ptx_bytes = ptx_buf.raw[: ptx_sz.value]
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(TMP_DIR)) as td:
        ptx_f = Path(td) / "probe.ptx"
        cubin_f = Path(td) / "probe.cubin"
        ptx_f.write_bytes(ptx_bytes)
        r = subprocess.run(
            [str(PTXAS_EXE), "-arch=sm_50", "-O3", "-v", str(ptx_f), "-o", str(cubin_f)],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, f"ptxas failed:\n{r.stdout}\n{r.stderr}"
        return cubin_f.read_bytes(), (r.stdout + "\n" + r.stderr).strip()


def probe_cuda_sm50() -> dict:
    _add_nvidia_dll_dirs()
    cubin, ptxas_log = compile_sm50_cubin(CUDA_KERNELS_SRC)
    print("=== PTXAS sm_50 REGISTER & SMEM REPORT ===", flush=True)
    print(ptxas_log, flush=True)

    cuda = ctypes.CDLL("nvcuda.dll")
    cudart = ctypes.CDLL(str(VENV_NVIDIA / "cuda_runtime" / "bin" / "cudart64_12.dll"))
    cublas = ctypes.CDLL(str(VENV_NVIDIA / "cublas" / "bin" / "cublas64_12.dll"))

    def chk_cu(rc, msg):
        if rc != 0:
            raise RuntimeError(f"CUDA Driver error {rc} at {msg}")

    chk_cu(cuda.cuInit(0), "cuInit")
    dev = ctypes.c_int()
    chk_cu(cuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    name_buf = ctypes.create_string_buffer(128)
    chk_cu(cuda.cuDeviceGetName(name_buf, 128, dev), "cuDeviceGetName")

    def dev_attr(attr_id):
        v = ctypes.c_int()
        chk_cu(cuda.cuDeviceGetAttribute(ctypes.byref(v), attr_id, dev), f"attr {attr_id}")
        return v.value

    ctx = ctypes.c_void_p()
    chk_cu(cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate_v2")

    mod = ctypes.c_void_p()
    chk_cu(cuda.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(cubin)), "cuModuleLoadData")

    def get_fn(fname: str):
        fn = ctypes.c_void_p()
        chk_cu(cuda.cuModuleGetFunction(ctypes.byref(fn), mod, fname.encode()), f"getfn {fname}")
        return fn

    fn_copy = get_fn("copy_float4")
    fn_fp16 = get_fn("fp16_storage_scale")
    fn_empty = get_fn("empty_kernel")
    fn_sgemm = get_fn("sm50_sgemm_64x64")

    stream = ctypes.c_void_p()
    chk_cu(cuda.cuStreamCreate(ctypes.byref(stream), 0), "cuStreamCreate")
    ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
    chk_cu(cuda.cuEventCreate(ctypes.byref(ev0), 0), "cuEventCreate0")
    chk_cu(cuda.cuEventCreate(ctypes.byref(ev1), 0), "cuEventCreate1")

    def elapsed_ms():
        ms = ctypes.c_float()
        chk_cu(cuda.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1), "elapsed")
        return float(ms.value)

    # 1. D2D VRAM bandwidth (64 MB src -> 64 MB dst)
    bw_bytes = 64 * 1024 * 1024
    d_src, d_dst = ctypes.c_uint64(), ctypes.c_uint64()
    chk_cu(cuda.cuMemAlloc_v2(ctypes.byref(d_src), ctypes.c_size_t(bw_bytes)), "alloc src")
    chk_cu(cuda.cuMemAlloc_v2(ctypes.byref(d_dst), ctypes.c_size_t(bw_bytes)), "alloc dst")
    chk_cu(cuda.cuMemsetD8_v2(d_src, 0x3F, ctypes.c_size_t(bw_bytes)), "memset")

    def pack_args(*objs):
        return (ctypes.c_void_p * len(objs))(*(ctypes.addressof(o) for o in objs))

    n4 = ctypes.c_uint64(bw_bytes // 16)
    args_copy = pack_args(d_src, d_dst, n4)
    for _ in range(3):
        chk_cu(cuda.cuLaunchKernel(fn_copy, 320, 1, 1, 256, 1, 1, 0, stream, args_copy, None), "copy warm")
    chk_cu(cuda.cuStreamSynchronize(stream), "sync")
    t_d2d = []
    for _ in range(9):
        chk_cu(cuda.cuEventRecord(ev0, stream), "e0")
        chk_cu(cuda.cuLaunchKernel(fn_copy, 320, 1, 1, 256, 1, 1, 0, stream, args_copy, None), "copy")
        chk_cu(cuda.cuEventRecord(ev1, stream), "e1")
        chk_cu(cuda.cuEventSynchronize(ev1), "esync")
        t_d2d.append(elapsed_ms())
    d2d_med = float(np.median(t_d2d))
    d2d_gbs = (2.0 * bw_bytes) / (d2d_med * 1e-3) / 1e9

    # 1b. FP16-storage scale (same 16M elements = 32 MB R + 32 MB W)
    n8 = ctypes.c_uint64((bw_bytes // 2) // 16)
    scale_c = ctypes.c_float(1.01)
    args_fp16 = pack_args(d_src, d_dst, n8, scale_c)
    for _ in range(3):
        chk_cu(cuda.cuLaunchKernel(fn_fp16, 320, 1, 1, 256, 1, 1, 0, stream, args_fp16, None), "fp16 warm")
    chk_cu(cuda.cuStreamSynchronize(stream), "sync")
    t_fp16 = []
    for _ in range(9):
        chk_cu(cuda.cuEventRecord(ev0, stream), "e0")
        chk_cu(cuda.cuLaunchKernel(fn_fp16, 320, 1, 1, 256, 1, 1, 0, stream, args_fp16, None), "fp16")
        chk_cu(cuda.cuEventRecord(ev1, stream), "e1")
        chk_cu(cuda.cuEventSynchronize(ev1), "esync")
        t_fp16.append(elapsed_ms())
    fp16_med = float(np.median(t_fp16))
    fp16_raw_gbs = (2.0 * (bw_bytes // 2)) / (fp16_med * 1e-3) / 1e9
    fp16_elem_speedup = d2d_med / fp16_med

    # 2. PCIe H2D & D2H (32 MB pageable vs pinned)
    pcie_bytes = 32 * 1024 * 1024
    h_page = (ctypes.c_ubyte * pcie_bytes)()
    h_pin = ctypes.c_void_p()
    chk_cu(cuda.cuMemHostAlloc(ctypes.byref(h_pin), ctypes.c_size_t(pcie_bytes), 0), "cuMemHostAlloc")

    def meas_pcie(ptr, h2d: bool):
        fn = cuda.cuMemcpyHtoDAsync_v2 if h2d else cuda.cuMemcpyDtoHAsync_v2
        for _ in range(2):
            if h2d:
                chk_cu(fn(d_src, ptr, ctypes.c_size_t(pcie_bytes), stream), "pcie")
            else:
                chk_cu(fn(ptr, d_src, ctypes.c_size_t(pcie_bytes), stream), "pcie")
        chk_cu(cuda.cuStreamSynchronize(stream), "sync")
        ts = []
        for _ in range(7):
            chk_cu(cuda.cuEventRecord(ev0, stream), "e0")
            if h2d:
                chk_cu(fn(d_src, ptr, ctypes.c_size_t(pcie_bytes), stream), "pcie")
            else:
                chk_cu(fn(ptr, d_src, ctypes.c_size_t(pcie_bytes), stream), "pcie")
            chk_cu(cuda.cuEventRecord(ev1, stream), "e1")
            chk_cu(cuda.cuEventSynchronize(ev1), "esync")
            ts.append(elapsed_ms())
        return pcie_bytes / (float(np.median(ts)) * 1e-3) / 1e9

    pcie_h2d_page = meas_pcie(ctypes.cast(h_page, ctypes.c_void_p), True)
    pcie_d2h_page = meas_pcie(ctypes.cast(h_page, ctypes.c_void_p), False)
    pcie_h2d_pin = meas_pcie(h_pin, True)
    pcie_d2h_pin = meas_pcie(h_pin, False)
    chk_cu(cuda.cuMemFreeHost(h_pin), "freehost")
    chk_cu(cuda.cuMemFree_v2(d_src), "free src")
    chk_cu(cuda.cuMemFree_v2(d_dst), "free dst")

    # 3. Eager launch vs CUDA Graph (200 empty launches)
    d_tiny = ctypes.c_uint64()
    chk_cu(cuda.cuMemAlloc_v2(ctypes.byref(d_tiny), ctypes.c_size_t(256)), "alloc tiny")
    args_tiny = pack_args(d_tiny)
    NL = 200
    t_eager = []
    for _ in range(7):
        chk_cu(cuda.cuEventRecord(ev0, stream), "e0")
        for _ in range(NL):
            chk_cu(cuda.cuLaunchKernel(fn_empty, 1, 1, 1, 1, 1, 1, 0, stream, args_tiny, None), "empty")
        chk_cu(cuda.cuEventRecord(ev1, stream), "e1")
        chk_cu(cuda.cuEventSynchronize(ev1), "esync")
        t_eager.append(elapsed_ms())

    graph = ctypes.c_void_p()
    gexec = ctypes.c_void_p()
    chk_cu(cuda.cuStreamBeginCapture_v2(stream, 0), "beginCapture")
    for _ in range(NL):
        chk_cu(cuda.cuLaunchKernel(fn_empty, 1, 1, 1, 1, 1, 1, 0, stream, args_tiny, None), "empty_g")
    chk_cu(cuda.cuStreamEndCapture(stream, ctypes.byref(graph)), "endCapture")
    chk_cu(cuda.cuGraphInstantiateWithFlags(ctypes.byref(gexec), graph, ctypes.c_uint64(0)), "instantiate")
    chk_cu(cuda.cuGraphLaunch(gexec, stream), "glaunch_warm")
    chk_cu(cuda.cuStreamSynchronize(stream), "sync")
    t_graph = []
    for _ in range(7):
        chk_cu(cuda.cuEventRecord(ev0, stream), "e0")
        chk_cu(cuda.cuGraphLaunch(gexec, stream), "glaunch")
        chk_cu(cuda.cuEventRecord(ev1, stream), "e1")
        chk_cu(cuda.cuEventSynchronize(ev1), "esync")
        t_graph.append(elapsed_ms())
    eager_us = float(np.median(t_eager)) * 1000.0 / NL
    graph_us = float(np.median(t_graph)) * 1000.0 / NL
    chk_cu(cuda.cuGraphExecDestroy(gexec), "gexec_d")
    chk_cu(cuda.cuGraphDestroy(graph), "graph_d")
    chk_cu(cuda.cuMemFree_v2(d_tiny), "free tiny")

    # 4. cuBLAS SGEMM & custom sm_50 SGEMM
    cb_handle = ctypes.c_void_p()
    cb_ok = False
    cb_rc = cublas.cublasCreate_v2(ctypes.byref(cb_handle))
    if cb_rc == 0:
        cublas.cublasSetStream_v2(cb_handle, stream)
        cb_ok = True

    shapes = [
        ("gemm_1024", 1024, 1024, 1024),
        ("gemm_2048", 2048, 2048, 2048),
        ("ocr_1x1_conv", 4096, 512, 512),
        ("ocr_vocab_18710", 768, 18710, 384),
    ]
    gemm_res = {}
    alpha = ctypes.c_float(1.0)
    beta = ctypes.c_float(0.0)
    for tag, M, N, K in shapes:
        dA, dB, dC = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
        chk_cu(cuda.cuMemAlloc_v2(ctypes.byref(dA), ctypes.c_size_t(M * K * 4)), "dA")
        chk_cu(cuda.cuMemAlloc_v2(ctypes.byref(dB), ctypes.c_size_t(K * N * 4)), "dB")
        chk_cu(cuda.cuMemAlloc_v2(ctypes.byref(dC), ctypes.c_size_t(M * N * 4)), "dC")
        chk_cu(cuda.cuMemsetD8_v2(dA, 0x3D, ctypes.c_size_t(M * K * 4)), "mA")
        chk_cu(cuda.cuMemsetD8_v2(dB, 0x3D, ctypes.c_size_t(K * N * 4)), "mB")

        cb_ms, cb_gflops, cb_err = None, None, None
        if cb_ok:
            rc0 = cublas.cublasSgemm_v2(
                cb_handle, 0, 0, N, M, K,
                ctypes.byref(alpha), ctypes.c_void_p(dB.value), N,
                ctypes.c_void_p(dA.value), K, ctypes.byref(beta),
                ctypes.c_void_p(dC.value), N,
            )
            if rc0 == 0:
                for _ in range(2):
                    cublas.cublasSgemm_v2(
                        cb_handle, 0, 0, N, M, K,
                        ctypes.byref(alpha), ctypes.c_void_p(dB.value), N,
                        ctypes.c_void_p(dA.value), K, ctypes.byref(beta),
                        ctypes.c_void_p(dC.value), N,
                    )
                chk_cu(cuda.cuStreamSynchronize(stream), "sync")
                tc = []
                for _ in range(7):
                    chk_cu(cuda.cuEventRecord(ev0, stream), "e0")
                    cublas.cublasSgemm_v2(
                        cb_handle, 0, 0, N, M, K,
                        ctypes.byref(alpha), ctypes.c_void_p(dB.value), N,
                        ctypes.c_void_p(dA.value), K, ctypes.byref(beta),
                        ctypes.c_void_p(dC.value), N,
                    )
                    chk_cu(cuda.cuEventRecord(ev1, stream), "e1")
                    chk_cu(cuda.cuEventSynchronize(ev1), "esync")
                    tc.append(elapsed_ms())
                cb_ms = round(float(np.median(tc)), 3)
                cb_gflops = round((2.0 * M * N * K) / (cb_ms * 1e-3) / 1e9, 1)
            else:
                cb_err = rc0

        cM, cN, cK = ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K)
        args_sg = pack_args(dA, dB, dC, cM, cN, cK)
        gx, gy = (N + 63) // 64, (M + 63) // 64
        for _ in range(2):
            chk_cu(cuda.cuLaunchKernel(fn_sgemm, gx, gy, 1, 16, 16, 1, 0, stream, args_sg, None), "sg_warm")
        chk_cu(cuda.cuStreamSynchronize(stream), "sync")
        tk = []
        for _ in range(7):
            chk_cu(cuda.cuEventRecord(ev0, stream), "e0")
            chk_cu(cuda.cuLaunchKernel(fn_sgemm, gx, gy, 1, 16, 16, 1, 0, stream, args_sg, None), "sg")
            chk_cu(cuda.cuEventRecord(ev1, stream), "e1")
            chk_cu(cuda.cuEventSynchronize(ev1), "esync")
            tk.append(elapsed_ms())
        k_ms = round(float(np.median(tk)), 3)
        k_gflops = round((2.0 * M * N * K) / (k_ms * 1e-3) / 1e9, 1)

        gemm_res[tag] = {
            "M": M, "N": N, "K": K,
            "cublas_ms": cb_ms, "cublas_gflops": cb_gflops, "cublas_err": cb_err,
            "custom_sm50_ms": k_ms, "custom_sm50_gflops": k_gflops,
        }
        chk_cu(cuda.cuMemFree_v2(dA), "fA")
        chk_cu(cuda.cuMemFree_v2(dB), "fB")
        chk_cu(cuda.cuMemFree_v2(dC), "fC")

    if cb_ok:
        cublas.cublasDestroy_v2(cb_handle)

    # 5. Test if cuDNN 9.29 initializes on sm_50
    cudnn_status = "not_tested"
    try:
        cudnn = ctypes.CDLL(str(VENV_NVIDIA / "cudnn" / "bin" / "cudnn64_9.dll"))
        ch = ctypes.c_void_p()
        rc = cudnn.cudnnCreate(ctypes.byref(ch))
        cudnn_status = f"cudnnCreate_rc={rc}"
        if rc == 0:
            cudnn.cudnnDestroy(ch)
    except Exception as e:
        cudnn_status = f"err:{e}"

    chk_cu(cuda.cuEventDestroy_v2(ev0), "ed0")
    chk_cu(cuda.cuEventDestroy_v2(ev1), "ed1")
    chk_cu(cuda.cuStreamDestroy_v2(stream), "sd")
    chk_cu(cuda.cuModuleUnload(mod), "unld")
    chk_cu(cuda.cuCtxDestroy_v2(ctx), "ctxd")

    return {
        "device_name": name_buf.value.decode(),
        "compute_cap": f"{dev_attr(75)}.{dev_attr(76)}",
        "sm_count": dev_attr(16),
        "smem_per_sm_kb": dev_attr(81) // 1024,
        "regs_per_sm": dev_attr(82),
        "bus_width_bits": dev_attr(37),
        "d2d_fp32_gbs": round(d2d_gbs, 2),
        "d2d_fp16_raw_gbs": round(fp16_raw_gbs, 2),
        "fp16_storage_elem_speedup": round(fp16_elem_speedup, 2),
        "pcie_h2d_pageable_gbs": round(pcie_h2d_page, 2),
        "pcie_d2h_pageable_gbs": round(pcie_d2h_page, 2),
        "pcie_h2d_pinned_gbs": round(pcie_h2d_pin, 2),
        "pcie_d2h_pinned_gbs": round(pcie_d2h_pin, 2),
        "launch_eager_us": round(eager_us, 2),
        "launch_graph_us": round(graph_us, 2),
        "cudnn_probe": cudnn_status,
        "gemm": gemm_res,
    }


def probe_openvino_co_processors() -> dict:
    core = ov.Core()
    res = {}
    # OCR-typical 1x1 conv / MatMul shape: [4096, 512] x [512, 512]
    M, N, K = 4096, 512, 512
    a = np.random.randn(M, K).astype(np.float32)
    b = np.random.randn(K, N).astype(np.float32)
    pA = ov.opset13.parameter([M, K], np.float32)
    pB = ov.opset13.parameter([K, N], np.float32)
    mm = ov.opset13.matmul(pA, pB, False, False)
    model = ov.Model([mm], [pA, pB])

    for dev, hint in [("GPU.0", "f16"), ("CPU", "f32")]:
        cm = core.compile_model(model, dev, {"INFERENCE_PRECISION_HINT": hint})
        req = cm.create_infer_request()
        req.infer([a, b])
        ts = []
        for _ in range(7):
            t0 = time.perf_counter()
            req.infer([a, b])
            ts.append((time.perf_counter() - t0) * 1000.0)
        med = float(np.median(ts))
        gflops = (2.0 * M * N * K) / (med * 1e-3) / 1e9
        res[f"{dev}_{hint}"] = {"shape": [M, N, K], "median_ms": round(med, 2), "gflops": round(gflops, 1)}
    return res


def main() -> None:
    dgpu = probe_cuda_sm50()
    coproc = probe_openvino_co_processors()

    peak_dgpu = max(
        (v["cublas_gflops"] or 0.0 for v in dgpu["gemm"].values()),
        default=0.0,
    )
    peak_dgpu = max(peak_dgpu, max(v["custom_sm50_gflops"] for v in dgpu["gemm"].values()))

    hw_measured = {
        "raw_cuda_probe": dgpu,
        "raw_openvino_probe": coproc,
        "devices": {
            "gtx950m": {
                "peak_gflops": peak_dgpu,
                "mfu": 0.72,
                "vram_bw_gbs": dgpu["d2d_fp32_gbs"],
                "pcie_bw_gbs": dgpu["pcie_h2d_pinned_gbs"],
                "launch_us": dgpu["launch_eager_us"],
                "graph_launch_us": dgpu["launch_graph_us"],
            },
            "hd530": {
                "peak_gflops": coproc["GPU.0_f16"]["gflops"],
                "mfu": 0.75,
                "vram_bw_gbs": 24.0,
                "pcie_bw_gbs": 24.0,
                "launch_us": 20.0,
            },
            "i5_6300hq": {
                "peak_gflops": coproc["CPU_f32"]["gflops"],
                "mfu": 0.75,
                "vram_bw_gbs": 22.0,
                "pcie_bw_gbs": 22.0,
                "launch_us": 5.0,
            },
        },
        "scenarios": {
            "Tier_S": {
                "det": {"flops_g": 65.0, "weight_mb": 62.0, "act_rw_mb": 5600.0, "h2d_mb": 1.2, "d2h_mb": 1.5, "n_launches": 180},
                "rec": {"flops_g": 85.0, "weight_mb": 76.5, "act_rw_mb": 2600.0, "h2d_mb": 1.0, "d2h_mb": 28.0, "n_launches": 150},
                "postproc_py_ms": 12.0, "postproc_cpp_ms": 2.0, "cls_flops_g": 0.3,
            },
            "Tier_M": {
                "det": {"flops_g": 150.0, "weight_mb": 62.0, "act_rw_mb": 13500.0, "h2d_mb": 3.0, "d2h_mb": 3.5, "n_launches": 180},
                "rec": {"flops_g": 420.0, "weight_mb": 76.5, "act_rw_mb": 12800.0, "h2d_mb": 4.0, "d2h_mb": 115.0, "n_launches": 300},
                "postproc_py_ms": 25.0, "postproc_cpp_ms": 4.0, "cls_flops_g": 0.8,
            },
            "Tier_L": {
                "det": {"flops_g": 315.5, "weight_mb": 62.0, "act_rw_mb": 30300.0, "h2d_mb": 6.0, "d2h_mb": 7.5, "n_launches": 180},
                "rec": {"flops_g": 1450.0, "weight_mb": 76.5, "act_rw_mb": 42000.0, "h2d_mb": 12.0, "d2h_mb": 380.0, "n_launches": 750},
                "postproc_py_ms": 55.0, "postproc_cpp_ms": 9.0, "cls_flops_g": 2.5,
            },
        },
    }

    out_p = Path("configs/hw_measured.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(hw_measured, indent=2), encoding="utf-8")
    print("\n=== HARDWARE PROBE SUMMARY ===")
    print(json.dumps({"cuda_sm50": dgpu, "openvino_coproc": coproc}, indent=2))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
