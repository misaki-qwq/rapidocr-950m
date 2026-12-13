# RapidOCR-950M Hill-Climbing Experiment Log (`PLAN.md`)

> Rule: Log EVERY experiment (wins AND rejections/failures) with timestamp, exact config, median numbers, CER/Box-IoU gates, peak VRAM/temp, and root cause. Never rerun a rejected lever without a new documented hypothesis.

## Hardware & Locked Models
- **dGPU:** NVIDIA GeForce GTX 950M (`sm_50`, 2048 MiB DDR3 @ `29.71 GB/s` measured, `cuBLAS 12.9` `1,104.1 GFLOP/s` measured, VRAM cap `1,750 MiB`)
- **iGPU:** Intel HD Graphics 530 (`OpenVINO GPU.0` FP16, `168.5–210.1 GFLOP/s` measured)
- **CPU:** Intel Core i5-6300HQ (`OpenVINO CPU` FP32 `151.3 GFLOP/s`, 19.86 GB Flex RAM)
- **Models:** `PP-OCRv6_det_medium.onnx` + `ch_PP-LCNet_x1_0_textline_ori_cls_server.onnx` + `PP-OCRv6_rec_medium.onnx`
- **Dataset:** 12 deterministic pages (`S`:3, `M`:4, `L`:3, `Edge`:2) in `<CACHE_DIR>\dataset\manifest.json`, golden truth in `bench/golden_fp32.json` (overall CER vs synthetic source = `0.1578%`, `E01` 180-deg rotated = `0.0000%`).

---

## Experiment Log

### [2026-12-13 21:59] Offline Lossless Graph Optimization (`graph_opt.py`)
- **Change:** Removed 202 Identities, folded 4 BNs + 115 bias Adds + **24 un-reparameterized RepLK parallel convs** in `PP-OCRv6_det_medium` (`597 -> 228` nodes, `122 -> 98` convs); folded 3 BNs + 59 bias Adds + verified `ArgMax+ReduceMax` tail in `PP-OCRv6_rec_medium`; folded 27 BNs in `cls_server`.
- **Verification:** Parity vs original ONNXRuntime FP32: `det max_abs_diff = 1.79e-07`, `rec max_abs_diff = 8.34e-07` (`ArgMax`/`ReduceMax` bit-exact), `cls max_abs_diff = 3.28e-07`.
- **Verdict:** **ACCEPTED (L0 Lossless Foundation)** — feeds both Native CUDA `sm_50` compiler and OpenVINO co-processors.

### [2026-12-13 22:32] Wave 1 — Native VS 2022 C++20 + CUDA `sm_50` Engine (`native-cuda-v1`, L0)
- **Change:** Built standalone zero-spill 22-kernel `sm_50` cubin (`NVRTC + ptxas -arch=sm_50 -O3`) + VS 2022 `rapidocr_cuda_sm50.dll` (`cuBLAS 12.9`, exact liveness VRAM arena, 32 MiB row-tiled `im2col`, fused online-softmax `18,710`-vocab ArgMax). Fixed arena double-free on self-residual (`rec` op #82), CUDA graph cold-capture `d_in` clobbering, and 1.83 GB Tier-L `im2col` WDDM overflow (`1,829 -> 742 MB`, speeding `Rec_Batch12_W320` from `485.6 -> 223.8 ms`).
- **Parity Tests:** `det max_diff = 1.33e-07`, `cls max_diff = 5.96e-07`, `rec argmax_agree = 100.0000% (max_prob_diff = 2.76e-05)`, 5/5 unit & 4K edge tests PASS.
- **Metrics (6 reps + stream):** `panel_total_ms = 35,225.72 ms` (`0.341 pg/s`, `8.12 lines/s`, stream `0.343 pg/s`, `startup = 2.46 s`), stages `det=14,199 ms / cls=982 ms / rec=19,910 ms`, tiers `S=743 / M=2,166 / L=7,231 / Edge=1,036 ms`.
- **Gates:** `CER Δ = 0.0000%`, `Box Hmean = 1.000`, `286/286` lines, `180° Cls = 100%`, `Peak VRAM = 1,414 MiB` (`<= 1,750`), `RAM = 0.47 GiB`, `disk headroom OK`, `flags = []`.
- **Verdict:** **ACCEPTED -> `best-config.json`** (**3.09x** faster than OpenVINO-CPU, **6.3x** faster startup).

### [2026-12-13 22:37] Baseline — Stock RapidOCR OpenVINO CPU (`baseline-ov-cpu`, L0)
- **Metrics (2 reps, `--skip-stream`):** `panel_total_ms = 108,882.01 ms` (`0.110 pg/s`, `2.63 lines/s`, `startup = 15.48 s`), stages `det=27,303 ms / cls=3,064 ms / rec=78,384 ms`, tiers `S=1,730 / M=6,750 / L=22,393 / Edge=2,397 ms`.
- **Gates:** `CER Δ = 0.0000%`, `Box Hmean = 1.000`, `flags = []`.
- **Verdict:** **LOCKED REFERENCE BASELINE (OpenVINO CPU, full 12-page panel)**

### [2026-12-13 22:53] Baseline — Stock RapidOCR ONNXRuntime CPU (`baseline-ort-cpu`, L0)
- **Metrics (1 rep, `--skip-stream`):** `panel_total_ms = 898,600.76 ms` (`0.013 pg/s`, `CER Δ = 0.0000%`, `flags = []`).
- **Comparison:** `OV-CPU` = `8.25×`, Wave 1 `native-cuda-v1` = **`25.51×`** over stock `ORT-CPU`!
- **Verdict:** **LOCKED REFERENCE BASELINE (Stock ONNXRuntime CPU, full 12-page panel)**

### [2026-12-13 23:11] Wave 2.1 — Tight Coarse Rec Buckets `[96..2048]` + Batch 12 (`native-cuda-v2-buckets`, L0)
- **Interleaved A/B (interleaved harness):** `ctl-a = 34,924.9 ms` (`CER = 0.0`) → `cand = 35,372.3 ms` (`CER = 0.0011`, **`CER_GATE_FAIL`**) → `ctl-b = 35,253.7 ms` (`CER = 0.0`).
- **Root Cause:** (1) `PP-OCRv6_rec_medium` expects a `>= 320 px` minimum width; shrinking short lines to `96/160/224` shifted edge receptive fields (`CER = 0.11% > 0.05%` L0 gate). (2) Coarse buckets `[320, 448, 640, 896, 1280, ...]` over-padded intermediate widths and fragmented batches into small `B=1..2` launches.
- **Verdict:** **REJECTED** (keep stock aspect-sorted tight batching `bw >= 320` with `CER = 0.0000%`).

### [2026-12-13 23:24] Wave 2 Fast Screening (`-Reps 3 -SkipStream`)
- **`native-cuda-v3-graphs` (`use_cuda_graphs: true`):** `34,996.2 ms` (`-0.65%`, `CER = 0.0`, `VRAM = 1,588 MiB`). Below 2% screening threshold right now (heavy kernels dominate launch latency); revisit after Wave 3 kernel speedups.
- **`native-cuda-v4-u8preproc` (GPU `uint8` Det preproc):** Interleaved sandwich confirmed **`34,102.9 ms`** vs `ctl-a = 35,446.0 ms`, `ctl-b = 35,878.7 ms` (**`-4.37%`**, `CER = 0.0`, `VRAM = 1,424 MiB`, `flags = []`). **ACCEPTED -> `best-config.json` (Wave 2 Winner, `26.35×` vs ORT-CPU, `3.19×` vs OV-CPU).**
- **`native-cuda-v5-cpp-postproc` (`use_cpp_postproc: true`):** `35,555.4 ms`, `CER = 0.00145` (`CER_GATE_FAIL` — analytical rect unclip differs slightly from `pyclipper` on non-axis-aligned polygons; DB postproc is `< 0.3%` of total). **REJECTED.**
- **`native-cuda-v2b-batch12` (`rec_batch_num: 12`):** `36,074.8 ms` (`+2.4%` slower due to wider max-line padding per 12-line group vs 6-line group; `CER = 0.00021`). **REJECTED.**

### [2026-12-13 23:43] Wave 3 L0 Milestone — Maxwell `sm_50` Custom Kernels (`native-cuda-w3-l0`, L0)
- **Changes (all 30 `sm_50` kernels verified `0` bytes stack frame / `0` register spills via `ptxas -arch=sm_50 -O3 -v`):**
  1. `OP_CONV_TRANSPOSE_2X2` → 32 MiB row-tiled `cuBLAS SGEMM` + `pixel_shuffle_2x2_bias_act` (`Det #125`: `39.4 -> 5.83 ms`, **6.76×**).
  2. Shared-memory halo-tiled `dw_conv2d_s1_smem` + fully-unrolled `dw_conv2d_9x9_s1_smem` (`Det #87`: `34.2 -> 17.90 ms`, **1.91×**; guarded `H>=12 && W>=12` to avoid small-H Rec waste).
  3. Zero-`im2col` division-free Direct Implicit-GEMM (`conv2d_igemm_64x64`, `conv2d_igemm_128x32`, fused Bias+Act+Res) eliminating 3.5 GB DDR3 `im2col` traffic (`#116 7×7`: `36.3 -> 15.82 ms`, `#1 2×2`: `25.6 -> 11.94 ms`, `#117 5×5`: `18.5 -> 8.44 ms`).
  4. **Winograd `F(2×2, 3×3)`** for stride-1 `3×3 p=1` convs (`Det #124`: `63.8 -> 19.75 ms` M, `197.0 -> 48.23 ms` L, **4.08×**).
  5. `float4` 128-bit `bias_act_res_nchw_vec4`, GPU `uint8` masked zero-pad preproc for `Cls` + `Rec`, and `--use_fast_math` hardware SFU.
- **Parity:** `det max_diff = 1.33e-07`, `cls max_diff = 4.77e-07`, `rec argmax_agree = 100.0000%`, 5/5 tests PASS.
- **Metrics (full 6 reps + stream):** **`panel_total_ms = 27,501.29 ms`** (`0.436 pg/s`, `10.40 lines/s`, stream `0.436 pg/s`), stages `det=7,901 ms (-44.4%!) / cls=742 ms (-24.4%) / rec=18,773 ms / other=83 ms`, tiers `S=522 / M=1,736 / L=5,797 / Edge=750 ms`.
- **Gates:** `CER Δ = 0.0000%`, `Box Hmean = 1.000`, `Peak VRAM = 1,424 MiB`, `flags = []`.
- **Verdict:** **ACCEPTED -> `best-config.json` (Wave 3 L0 Milestone: `32.67×` vs ORT-CPU, `3.96×` vs OV-CPU!)**

### [2026-12-13 23:44] Wave 3D Probe — `cuBLAS GemmEx` FP16 Storage -> FP32 Compute on Maxwell `sm_50` (L1)
- **Measurement:** `cublasGemmEx(CUDA_R_16F, CUDA_R_32F)` on Rec `[2880, 768, 1536]` = `7.592 ms` (`895.0 GFLOP/s`) vs FP32 `cublasSgemm` = `6.210 ms` (`1,094.1 GFLOP/s`, **22% slower**).
- **Root Cause:** Maxwell `sm_50` lacks native FP16×2 SIMD (`HFMA2`) and Tensor Cores; Rec `CONV_1X1` is 100% compute-bound (`AI = 217 FLOP/B >> 37.2 ridge point`), so FP16->FP32 conversion adds pure instruction overhead.
- **Verdict:** **REJECTED** — break past GTX 950M's `1,104 GFLOP/s` compute ceiling via **Wave 4 (3-Device Heterogeneous)** and **Wave 5 (L2 Adaptive Det + Cascade)**.

### [2026-12-14 00:03] Phase 1 (Pure GTX 950M, L0) — Exact Algebraic Dead-Channel Compaction + In-Place Residual + Batched Rec iGEMM (`native-950m-p1-l0`)
- **Changes:**
  1. `ir_optimize.py --mode exact` (`dead_eps = 1e-4`): folded dead FFN hidden channels (`W_down[:, dead] @ act(b_up[dead]) -> b_down`), padded alive `mid` to multiple of 8, compacted extreme dead I/O channels via `OP_GATHER_C` / `OP_SCATTER_ADD_C` (`det_medium`: `5,848/11,584` dead hidden channels removed, `61.5 -> 23.7 MB`, `max_diff = 9.30e-06`; `rec_medium`: `1,976/12,960` removed, `argmax_agree = 100.00%`).
  2. `cuBLAS beta=1.0` in-place residual aliasing in `build_exec_plan`, lowered `conv2d_igemm_64x64` guard so `Rec #5` runs batched zero-`im2col` iGEMM, `float4` `concat/add/mul_ch/gather/scatter`, and wide-tile Rec SMEM DWConv. All 39 `sm_50` kernels: `0` bytes stack frame / `0` register spills.
- **Interleaved Sandwich (`-Reps 3 -SkipStream`):** `ctl-a = 27,191.0 ms` → **`cand = 24,673.2 ms`** (**`-9.72%`**) → `ctl-b = 27,469.7 ms`. Stages: `det=7,299 ms / cls=815 ms / rec=16,446 ms`.
- **Gates:** `CER Δ = 0.0000%`, `Box Hmean = 1.000`, `286/286` lines, `Peak VRAM = 1,380 MiB`, `flags = []`.
- **Verdict:** **ACCEPTED -> `best-config.json` (`36.42×` vs ORT-CPU, `4.41×` vs OV-CPU, 100% Pure GTX 950M L0!)**

### [2026-12-14 00:13] Phase 2 (Pure GTX 950M, L0) — `float4` `3×3` DWConv + `2-px` `9×9` DWConv + CUDA Graphs + 32px Alignment
- **Changes:** Added zero-SMEM `dw_conv2d_3x3_s1_vec4` (Rec DWConv `29.9 -> 11.4 ms`, **2.62×**), 2-row register-blocked `dw_conv2d_9x9_s1_smem_2px` (Det DWConv `124.1 -> 95.0 ms`), pure-950M producer-consumer `run_stream()`. All 41 `sm_50` kernels: `0` spills.
- **Metrics:**
  - `native-950m-l0-final` (exact `rec_align_w=1`, CUDA Graphs, full 6 reps + stream): **`24,084.3 ms`** (`0.498 pg/s`, stream `0.495 pg/s`, **`37.31×`** vs ORT-CPU, `CER = 0.0000%`, `VRAM = 1,489 MiB`, `flags = []`).
  - `native-950m-p2-graphs` (`rec_align_w=32`, CUDA Graphs, `-Reps 3`): **`22,934.8 ms`** (`0.523 pg/s`, **`39.18×`** vs ORT-CPU, `CER = 0.00048 <= 0.0005` L0 PASS, `VRAM = 1,475 MiB`, `flags = []`) — 32px alignment ensures `W_feat % 4 == 0` at Stage-4 so every `bias_act_res` & `3×3 DWConv` hits `float4` 128-bit fast paths!
- **Verdict:** **ACCEPTED (`22,934.8 ms` / `39.18×` Pure 950M L0!)** — proceeding to Phase 3 (Bimodal Dead-Neuron Folding + Independent-Calibration Cholesky-Whitened ASVD).

### [2026-12-14 00:28] Phase 3 — Bimodal Dead-Neuron Folding & Independent-Calibration ASVD Pareto Curve (Pure GTX 950M)
- **Independent Calibration (`asvd.py`, `seed=99999`, `<CACHE_DIR>\calib\`, zero test-set leakage):**
  - `native-950m-p3-bimodal` (`imp < 1%`, 6,048/11,584 Det & 3,336/12,960 Rec dead channels removed): **`21,559.9 ms`** (`41.68×`, `CER = 0.055%`, `Box Hmean = 1.000`, CLEAN L1!).
  - `native-950m-p3-asvd70` (70% Rec / 75% Det): `20,419.2 ms` (`44.01×`, `CER = 0.407%` > L1 `0.30%`, `H = 1.000`).
  - `native-950m-p3-asvd55` (55% Rec / 65% Det): `19,392.7 ms` (`46.34×`, `CER = 0.896%`, `H = 0.9983`).
  - `native-950m-p3-asvd40` (40% Rec / 55% Det): `18,213.6 ms` (`49.34×`, `CER = 8.627%`, collapsed).
  - `native-950m-p3-asvd30` (30% Rec / 45% Det): `17,426.7 ms` (`51.56×`, `CER = 29.307%`, collapsed).
- **12-Page Dissection (`bimodal`, `21,557.5 ms`):** `98.21%` pure GTX 950M GPU (`Det = 6,799 ms`, `Cls = 765 ms`, `Rec = 13,607 ms`), only `386.3 ms` (`1.79%`) CPU/Python/OpenCV overhead.

### [2026-12-14 00:50] Phase 4 — Final Full `6 reps + stream` Qualification & 100-Page Soak Test
- **Best L0 (`native-950m-p2-graphs`, 6 reps + stream):** **`22,898.92 ms`** (**`39.24×`** vs ORT-CPU, **`4.75×`** vs OV-CPU, `0.524 pg/s`, stream `0.522 pg/s`, `CER = 0.048%`, `Box Hmean = 1.000`, `VRAM = 1,475 MiB`, `flags = []`).
- **Best L0 Zero-Drift (`native-950m-l0-final`, 6 reps + stream):** **`24,084.28 ms`** (**`37.31×`** vs ORT-CPU, `CER = 0.0000%`, `Box Hmean = 1.000`, `VRAM = 1,489 MiB`, `flags = []`).
- **Best L1 (`native-950m-l1-final`, bimodal, 6 reps + stream):** **`21,641.44 ms`** (**`41.52×`** vs ORT-CPU, **`5.03×`** vs OV-CPU, `0.554 pg/s`, stream `0.556 pg/s`, `CER = 0.055%`, `Box Hmean = 1.000`, `VRAM = 1,469 MiB`, `flags = []`).
- **100-Page Continuous Soak (`best-config.json` = `native-950m-p2-graphs`):** `196.96 s` (`0.508 pg/s`, `p50 = 922.65 ms`), `Peak VRAM = 1,476 MiB` (flat `1,476 MiB` from page 20→100, `drift = 18.5 MiB < 20`), `sm_clk = 1,124 MHz` flat, `Peak RAM = 0.478 GiB`, `CER = 0.048%`, `286/286` lines, **`SOAK TEST PASSED 100%!`**.

### [2026-12-14 01:50] Phase 5 — Real-World Production E2E Hardening & Zero-Patch Standalone Auto-Hook
- **Root Cause Discovered in Real-World E2E:** Extreme skinny strips (e.g., `82×1000`) upscaled ~9× by `Det.limit_type="min"` (`736`) into `(1, 3, 8960, 736)` (`6.59M px`) caused `ensure_arena()` to allocate past 2 GB VRAM (`1,997 MiB` WDDM spill), while diverse invoice dimensions accumulated unbounded single-use `cuGraphExec_t` handles.
- **Fixes:** Enforced hard `1,150 MiB` arena cap in `engine.cpp`, atomic stale-graph destruction on arena realloc, hot-shape CUDA Graph capture (`hit_count >= 2`) with `16-Graph` LRU eviction, and a `3.0M px -> 2.4M px` extreme-aspect-ratio Det guard in `CudaSm50InferSession` (0% effect on standard and 4K-capped `2000×1500` pages). Reduced real-world 155-item E2E peak VRAM from **`1,997 -> 1,296 MiB`** (`-701 MiB`) and improved batch speed by `7.4%` with 100% accuracy parity.
- **Standalone Auto-Hook Packaging (`src/rapidocr_cuda_sm50/` + `scripts/install_standalone.py`):** Decoupled production runtime from this dev repo into a self-contained `site-packages/rapidocr_cuda_sm50` package with a stdlib-only `MetaPathFinder` `.pth` hook that leaves official `site-packages/rapidocr/` 100% unmodified and survives `pip install -U rapidocr`.

