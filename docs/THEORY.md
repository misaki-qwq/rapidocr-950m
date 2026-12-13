# RapidOCR-950M Theoretical Ceilings & Measured Hardware Profile (`THEORY.md`)

Generated from direct hardware micro-benchmarks (`bench/hw_probe.py`) and ONNX computation graph audits (`src/rapidocr_950m/graph_inspect.py`, `src/rapidocr_950m/graph_opt.py`). No spec-sheet guesses.

---

## 1. Measured Hardware Inventory

| Device | Architecture & Memory | Measured Peak Compute | Measured Memory BW | PCIe / Host Transfer | Key Constraints |
|---|---|---:|---:|---:|---|
| **NVIDIA GeForce GTX 950M (`GPU.1`)** | Maxwell GM107, **`sm_50`**, 5 SMs (640 CUDA cores @ 1124 MHz), 64 KB SMEM/SM, 65,536 regs/SM, **2048 MiB 128-bit DDR3 @ 1001 MHz**, Driver 576.15 / CUDA 12.9 | **`1,104.1 GFLOP/s`** FP32 (`cuBLAS 12.9` on `[4096,512,512]`; `1,084.9` on `2048^3`; `996.9` on `[768,18710,384]`) | **`29.71 GB/s`** D2D FP32 `float4` (92.8% of 32 GB/s spec); **FP16 storage = `2.01x` elem speedup** (`29.82 GB/s` raw) | Pinned H2D **`10.69 GB/s`**, D2H **`11.17 GB/s`** (vs pageable `3.54/3.49 GB/s` = **3.1x**) | Hard VRAM cap **1,750 MiB**; eager launch `3.80 us` -> CUDA Graph **`1.64 us`**; NO Tensor Cores / NO `dp4a`; OpenVINO `GPU.1` = 8.3 GFLOP/s (banned); TensorRT >=8.6 dropped `sm_50`. |
| **Intel HD Graphics 530 (`GPU.0`)** | Skylake GT2, 23 EUs, **8.53 GB shared DDR4** | **`210.1 GFLOP/s`** FP16 (`1024^3`), **`168.5 GFLOP/s`** FP16 (`[4096,512,512]`) via OpenVINO `GPU.0` | ~24 GB/s shared DDR4 | Unified zero-copy / shared | Native FP16 supported; ideal co-processor for `Cls` & medium/short `Rec` buckets. |
| **Intel Core i5-6300HQ (`CPU`)** | Skylake 4C/4T AVX2+FMA3, 19.86 GB Flex DDR4-2133 | **`151.3 GFLOP/s`** FP32 (`[4096,512,512]`), `102.7 GFLOP/s` (`1024^3`) via OpenVINO CPU | ~22 GB/s (first 8 GB dual-channel) | Local RAM | Keep working set `<= 6.0 GiB`; handles C++ AVX2 `DBPostProcess`, crop, and tail INT8 `Rec`. |

---

## 2. Target Flagship Models & Lossless Graph Audit (`PP-OCRv6_medium` + `PP-OCRv5 cls_server`)

| Model | Original ONNX | Lossless Opt ONNX (`graph_opt.py`) | Parity (`max_abs_diff`) | Key Structural Findings |
|---|---|---|---:|---|
| `PP-OCRv6_det_medium.onnx` | 597 nodes, **122 Convs** (62.12 MB) | **228 nodes, 98 Convs** (61.59 MB) | **`1.79e-07`** | **MAJOR DISCOVERY:** 4 un-reparameterized 3-stage parallel linear `RepLK` blocks (`7x7+7x1+1x7`, `5x5+5x1+1x5`, `3x3+3x1+1x3`). Losslessly folded **24 high-res parallel convs**, 4 BNs, 115 bias Adds, 202 Identities! Remaining 98 convs: `57` are `1x1` (`cuBLAS SGEMM`), `21` depthwise (`3x3`/`9x9`), `12` fused `RepLK` (`7x7`/`5x5`/`3x3`), `8` small `3x3`/`2x2`. |
| `PP-OCRv6_rec_medium.onnx` | 507 nodes, 62 Convs (76.63 MB) | **302 nodes**, 62 Convs (76.61 MB) + `_argmax.onnx` | **`8.34e-07`** | **43 of 47 standard Convs are `1x1` (`cuBLAS SGEMM`)**, 15 depthwise (`3x3`/`1x7`), 13 `MatMul`, 14 decomposed `GELU` (`Erf`), tail `MatMul([B*T, 192] x [192, 18710]) + Bias + Softmax` -> fused online-softmax `FusedVocabArgMax` eliminates 57.5 MB D2H & 115 MB DDR3 traffic per batch! |
| `ch_PP-LCNet_x1_0_textline_ori_cls_server.onnx` | 143 nodes, 32 Convs (6.78 MB) | **105 nodes**, 32 Convs (6.70 MB) | **`3.28e-07`** | All 27 BNs folded offline; pure `Conv + HardSwish + GAP + Linear(1280->2)`. |

---

## 3. Roofline Ceilings (`scripts/ceiling.py` Output)

Computed using measured GTX 950M `1,104.1 GFLOP/s` (MFU=0.72 -> `795 GFLOP/s` eff), `29.7 GB/s` DDR3, `10.7 GB/s` pinned PCIe, HD 530 `168.5 GFLOP/s` FP16, and i5-6300HQ `151.3 GFLOP/s` FP32:

| Regime | Tier S Floor (ms) | Tier M Floor (ms) | Tier L Floor (ms) | Tier M Stream Ceiling (pg/s) | Bottleneck |
|---|---:|---:|---:|---:|---|
| **L0 Unfused FP32 (950M)** | 313.7 | 1,023.4 | 2,942.4 | 0.98 | `Det` = **DDR3 bandwidth**, `Rec` = compute |
| **L0 Fused + CUDA Graph + Tight Buckets (950M)** | 150.9 | 522.0 | 1,540.7 | 1.92 | **Compute-bound** (fusion breaks DDR3 wall!) |
| **L1 FP16 Storage + 3-Device Hetero** | **144.5** | **490.4** | **1,431.6** | **2.52** | Compute-bound across 3 devices (Winograd/W8A16/L2 push even further!) |

### Reference Speedup vs Pre-Measured `ORT-CPU-default` Baseline
- Pre-measured `M01_cn_en_doc12` (`1000x800`, 12 lines):
  - `ORT-CPU-default` Warm: **`30,146.3 ms`** (`0.033 pg/s`)
  - `OpenVINO-CPU` Warm: **`3,028.6 ms`** (`0.330 pg/s`, `9.95x`)
- 12-page full panel (`golden_fp32.json` via `OpenVINO-CPU`): `~116.1 s` total (`~1,150 s` projected for `ORT-CPU-default`), meaning a **~8–11 s** 12-page panel (`~1.1–1.5 pg/s` mixed S/M/L/Edge, or `~300 ms` on `M01`) represents **`100x+` over `ORT-CPU-default`** and **`10x+` over `OpenVINO-CPU`**!
