# RapidOCR-950M

A native **VS 2022 C++20 + CUDA `sm_50`** inference engine and zero-patch auto-hook plugin that accelerates **RapidOCR** (`PP-OCRv6_det_medium` + `PP-OCRv5 cls_server` + `PP-OCRv6_rec_medium`) on legacy **NVIDIA Maxwell (`sm_50`)** laptops (specifically **GeForce GTX 950M, 2 GB 128-bit DDR3 @ 29.7 GB/s**).

- **39.24× speedup** over stock ONNX Runtime CPU (`41.52×` with bimodal dead-neuron folding)
- **4.75×–5.03× speedup** over OpenVINO CPU on the exact same flagship models
- **Zero-edit drop-in compatibility**: standard `from rapidocr import RapidOCR; ocr = RapidOCR()` automatically runs on GTX 950M via a stdlib-only `MetaPathFinder` auto-hook that **survives `pip install -U rapidocr`** without mutating `rapidocr`'s files on disk
- **41 hand-tuned Maxwell `sm_50` CUDA kernels** with **0 bytes stack frame / 0 register spills** (`ptxas -arch=sm_50 -O3 -v`)
- **Strict 2 GB VRAM safety**: static liveness-packed VRAM arena (hard cap `1,150 MiB`), LRU CUDA Graph eviction (`max=16`, hot-shape capture `hit_count >= 2`), and automatic extreme-aspect-ratio detection guard (`<= 1,480 MiB` peak VRAM across 100-page soak and diverse real-world invoices)

---

## Architecture

```mermaid
flowchart LR
    A["ONNX Models<br/>(PP-OCRv6 det/rec medium,<br/>PP-OCRv5 cls_server)"] --> B["graph_opt.py<br/>Lossless Fusion<br/>(Conv+BN+Bias, RepLK)"]
    B --> C["compiler.py + ir_optimize.py<br/>Offline IR & Compact Weights<br/>(.r950m.json + .r950m.bin)"]
    C --> D["VS 2022 C++20 Engine<br/>(rapidocr_cuda_sm50.dll)"]
    E["41 Maxwell sm_50 Kernels<br/>(kernels_sm50.cubin, 0 spills)"] --> D
    D --> F["Static Liveness Arena (<=1,150 MiB)<br/>LRU CUDA Graphs + cuBLAS 12 SGEMM<br/>Fused Online-Softmax 18,710-Vocab ArgMax"]
    F --> G["rapidocr_cuda_sm50<br/>Standalone Site-Packages Plugin<br/>(MetaPathFinder Auto-Hook)"]
    G --> H["Pristine Official RapidOCR<br/>RapidOCR() / rapidocr CLI"]
```

### Key Engineering Optimizations

1. **Zero Per-Op Python Overhead**: Entire Det / Cls / Rec forward pass executes in a single C ABI call (`r950m_run_fp32`), backed by pinned PCIe staging buffers (`11.17 GB/s` D2H vs `3.49 GB/s` pageable).
2. **Fused Online-Softmax 18,710-Vocab ArgMax (`vocab_chunk_online_softmax`)**: Eliminates the `57.5 MB` per-batch Rec logit tensor and D2H copy, transferring only `~6 KB` of `(argmax_idx, max_prob)` directly to RapidOCR's `infer_argmax()` interface.
3. **32 MiB Row-Tiled `im2col` + Topological Liveness Arena**: Prevents 2 GB WDDM VRAM overflow on high-resolution pages and extreme skinny strips (e.g., `82×1000` upscaled by `limit_type="min"`), holding peak VRAM strictly under `1,500 MiB`.
4. **Hot-Shape LRU CUDA Graphs**: Captures `cuGraphExec_t` only on repeated shapes (`hit_count >= 2`), evicts LRU graphs above 16 entries, and destroys all stale graphs atomically on arena growth.
5. **Zero-Patch `MetaPathFinder` Auto-Hook**: Ships as an independent `rapidocr_cuda_sm50` package + 1-line `.pth` file. Non-OCR Python processes incur zero `numpy`/`rapidocr`/CUDA imports. Official `site-packages/rapidocr/` remains 100% untouched, so `pip install -U rapidocr` never breaks GPU acceleration.

---

## Verified Benchmarks (GTX 950M `sm_50`, 12-Page Multi-Tier Corpus)

Hardware: NVIDIA GeForce GTX 950M (640 Maxwell cores @ `1,124 MHz`, 2,048 MiB DDR3 @ `29.71 GB/s`, `cuBLAS 12.9` `1,104 GFLOP/s`), Intel Core i5-6300HQ (4C/4T AVX2), Windows 10/11.

| Configuration | Regime | 12-Page Wall Time | Throughput | Speedup vs ORT-CPU | Speedup vs OV-CPU | CER Δ | Box Hmean | Peak VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline-ort-cpu` (ONNX Runtime CPU) | Baseline | `898,600.8 ms` | `0.013 pg/s` | `1.00×` | `0.12×` | `0.000%` | `1.000` | — |
| `baseline-ov-cpu` (OpenVINO CPU) | Baseline | `108,882.0 ms` | `0.110 pg/s` | `8.25×` | `1.00×` | `0.000%` | `1.000` | — |
| `native-950m-l0-final` (Exact `rec_align_w=1`) | L0 Exact | `24,084.3 ms` | `0.498 pg/s` | **`37.31×`** | **`4.52×`** | `0.000%` | `1.000` | `1,489 MiB` |
| `best-l0-config` (`native-950m-p2-graphs`, 32px align) | L0 Default | `22,898.9 ms` | `0.524 pg/s` | **`39.24×`** | **`4.75×`** | `0.048%` | `1.000` | `1,475 MiB` |
| `best-l1-config` (`native-950m-l1-final`, dead-neuron fold) | L1 Compact | `21,641.4 ms` | `0.554 pg/s` | **`41.52×`** | **`5.03×`** | `0.055%` | `1.000` | `1,469 MiB` |

- **100-Page Continuous Soak Test (`best-config.json`)**: **PASSED** — `196.96 s` (`0.508 pg/s`, `p50 = 922.65 ms`), Peak VRAM `1,476 MiB` (`18.5 MiB < 20 MiB` drift), flat `1,124 MHz` SM clock, Peak RAM `0.478 GiB`, `286/286` lines, `CER = 0.048%`.
- **Unit & Parity Suite (`pytest`)**: **5/5 PASSED** — Rec argmax parity `100.00%`, max prob diff `2.76e-05`, 4K `3000×4000` & blank & `16×16` & `82×1000` edge cases verified.

---

## Repository Structure

```text
rapidocr-950m/
├── native/
│   ├── cuda_sm50/
│   │   ├── kernels.cu              # 41 Maxwell sm_50 CUDA kernels (0 spills)
│   │   ├── engine.cpp              # VS 2022 C++20 static-arena + LRU CUDA Graph engine
│   │   └── build_native.py         # Builds kernels_sm50.cubin + rapidocr_cuda_sm50.dll
│   ├── cpp_postproc/postproc.cpp   # Experimental C++ DB post-processor
│   └── probe/hw_probe.cu           # Hardware Roofline microbenchmark probe
├── src/
│   ├── rapidocr_950m/              # Dev, offline compiler, graph optimizer, benchmarks & HTTP server
│   │   ├── paths.py                # Centralized env-configurable paths (zero hardcoded paths)
│   │   ├── graph_opt.py            # Lossless ONNX graph fusion (Conv+BN, RepLK)
│   │   ├── compiler.py             # Offline ONNX -> .r950m.{json,bin} compiler
│   │   ├── ir_optimize.py          # IR compaction & bimodal dead-neuron folding
│   │   ├── native_runner.py        # Low-level ctypes driver & end-to-end pipeline runner
│   │   ├── rapidocr_session.py     # Dev-mode RapidOCR InferSession adapter
│   │   ├── server.py               # Optional local warm HTTP server
│   │   └── ...                     # Calibration/research modules (asvd, hetero, ov_igpu)
│   └── rapidocr_cuda_sm50/         # Standalone zero-patch auto-hook production plugin (zero dev deps)
│       ├── __init__.py
│       ├── _autohook.py            # Stdlib-only MetaPathFinder auto-hook
│       ├── engine.py               # Self-contained assets/bin + assets/models driver
│       └── session.py              # CudaSm50InferSession with Det pixel guard & ORT fallback
├── scripts/
│   └── install_standalone.py       # Packages rapidocr_cuda_sm50 into any Python's site-packages
├── bench/                          # Synthetic 12-page dataset builder, golden generator, profiler
├── configs/                        # Canonical baseline/best configs + Roofline JSONs
│   └── experiments/                # Archived hill-climbing experiment configs
├── tests/                          # Parity, edge-case, and 100-page soak tests
├── docs/
│   ├── PLAN.md                     # Full optimization log and milestone audit
│   ├── THEORY.md                   # Roofline model and bottleneck analysis
│   └── ledger.jsonl                # Append-only experiment ledger
├── LICENSE                         # Apache License 2.0
└── NOTICE                          # Upstream licensing & attribution notices
```

---

## Environment Variables

All build caches, compiled models, and toolchain paths are resolved via `rapidocr_950m.paths` (no hardcoded machine paths):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `RAPIDOCR_950M_CACHE_DIR` | `./.cache` | Root cache directory (`builds/`, `models-opt/`, `dataset/`, `calib/`) |
| `RAPIDOCR_MODELS_DIR` | Auto-detected from `rapidocr` | Directory containing downloaded RapidOCR `.onnx` models |
| `RAPIDOCR_NVIDIA_DIR` | Auto-detected from `nvidia` pkg | Directory containing `cuda_nvcc`, `cuda_nvrtc`, `cuda_runtime`, `cublas` |
| `VS2022_VCVARS` | Auto-discovered via `vswhere` | Path to Visual Studio 2022 `vcvars64.bat` |
| `RAPIDOCR_950M_VARIANT` | `l0_compact` | Compiled model variant (`l0_compact` or `bimodal`) |
| `RAPIDOCR_CUDA_SM50_DISABLE` | Unset (`0`) | Set to `1` to disable the auto-hook and fall back to stock RapidOCR |

---

## Quick Start (Build, Compile & Standalone Install)

### 1. Prepare Dev Environment
```powershell
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

### 2. Build Native `sm_50` Cubin & VS 2022 C++20 DLL
```powershell
$env:RAPIDOCR_950M_CACHE_DIR = "$PWD\.cache"
.venv\Scripts\python.exe native\cuda_sm50\build_native.py
```

### 3. Download Upstream ONNX Models, Optimize & Compile
First fetch the official Apache-2.0 `PP-OCRv6_medium` + `PP-OCRv5 cls_server` ONNX models via RapidOCR (no model weights are committed to this repository), then run offline fusion and compilation:

```powershell
# Download upstream ONNX models into RapidOCR's local models cache
.venv\Scripts\python.exe -c "import numpy as np; from rapidocr import RapidOCR, ModelType, OCRVersion; RapidOCR(params={'Det.ocr_version': OCRVersion.PPOCRV6, 'Det.model_type': ModelType.MEDIUM, 'Cls.ocr_version': OCRVersion.PPOCRV5, 'Cls.model_type': ModelType.SERVER, 'Rec.ocr_version': OCRVersion.PPOCRV6, 'Rec.model_type': ModelType.MEDIUM})(np.full((64, 64, 3), 255, dtype=np.uint8))"

# Lossless ONNX graph fusion + offline IR compilation + dead-channel compaction
.venv\Scripts\python.exe -m rapidocr_950m.graph_opt
.venv\Scripts\python.exe -m rapidocr_950m.compiler
.venv\Scripts\python.exe -m rapidocr_950m.ir_optimize --mode exact     # L0 default (l0_compact)
.venv\Scripts\python.exe -m rapidocr_950m.ir_optimize --mode bimodal   # Optional L1 (bimodal)
```

### 4. Run Parity & Edge-Case Tests
```powershell
.venv\Scripts\python.exe -m pytest
```

### 5. Install Standalone Self-Contained Plugin into Any Target Python
Packages `rapidocr_cuda_sm50` + compiled assets + `rapidocr_cuda_sm50_autohook.pth` directly into the target Python's `site-packages` without touching `site-packages/rapidocr/`:

```powershell
.venv\Scripts\python.exe scripts\install_standalone.py --target-python python
```

Then in any Python script (zero code changes required; survives `pip install -U rapidocr`):
```python
from rapidocr import RapidOCR

ocr = RapidOCR()  # Automatically uses GTX 950M cuda_sm50 + PP-OCRv6_medium
result = ocr("document.png")
```

To temporarily bypass GPU acceleration and run stock CPU RapidOCR:
```powershell
$env:RAPIDOCR_CUDA_SM50_DISABLE = "1"
python your_script.py
```

---

## Documentation

- [Optimization Experiment Log (`docs/PLAN.md`)](docs/PLAN.md)
- [Hardware Roofline & Graph Audit (`docs/THEORY.md`)](docs/THEORY.md)
- [Experiment Ledger (`docs/ledger.jsonl`)](docs/ledger.jsonl)

---

## Third-Party Licenses & Acknowledgments

This repository contains **only original source code, configs, and documentation** — no upstream RapidOCR source code, PaddleOCR model weights, or NVIDIA binaries are vendored or redistributed here.

- **[RapidOCR](https://github.com/RapidAI/RapidOCR)** (`Apache-2.0`): Runtime OCR pipeline and `InferSession` interface.
- **[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)** (`Apache-2.0`): Upstream `PP-OCRv6_medium` and `PP-OCRv5` orientation models downloaded locally by RapidOCR. Per Apache-2.0 Section 4 and RapidOCR's `MODEL_LICENSES.md`, if you redistribute locally compiled `.r950m` artifacts derived from PaddleOCR weights, you must preserve the Apache-2.0 license, upstream copyright notices, and modification notices.
- **NVIDIA CUDA / cuBLAS 12** (Proprietary NVIDIA CUDA EULA): Not bundled in this repository; users install `nvidia-cublas-cu12` / CUDA wheels locally under NVIDIA's license terms.
- **[sybil-solutions/inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill)**: Inspired the Roofline-first ceiling model, serialized A/B verification gates, and `PLAN.md` + `ledger.jsonl` discipline.

---

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
