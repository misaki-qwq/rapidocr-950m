// Native VS 2022 C++20 + CUDA sm_50 Inference Engine for RapidOCR-950M.
// Compiles to rapidocr_cuda_sm50.dll with MSVC 2022 (/O2 /arch:AVX2 /fp:fast /openmp).
// Loads pre-compiled sm_50 .cubin (from NVRTC + ptxas -arch=sm_50 -O3 -v) + cuBLAS 12.9 + CUDA Driver API.
// Features:
//   - Zero Python per-op dispatch: single C call executes full Det / Cls / Rec network
//   - Exact topological liveness-planned static VRAM Arena (zero cudaMalloc during inference)
//   - Pinned host staging buffers for 11 GB/s PCIe H2D/D2H
//   - Per-shape CUDA Graph capture & replay (cuGraphLaunch)
//   - Tiled online-softmax FusedVocabArgMax for PP-OCRv6_rec_medium (57.5 MB -> 6 KB D2H!)

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <unordered_map>
#include <algorithm>

#include <cuda.h>

typedef void* cublasHandle_t;
typedef void* cudaStream_t;
typedef int cublasStatus_t;
typedef int cublasOperation_t;
static constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS = 0;
static constexpr cublasOperation_t CUBLAS_OP_N = 0;
static constexpr cublasOperation_t CUBLAS_OP_T = 1;

// Opcodes (must match compiler.py)
enum OpCode : int32_t {
    OP_CONV_1X1 = 1,
    OP_CONV_IM2COL = 2,
    OP_CONV_DEPTHWISE = 3,
    OP_CONV_TRANSPOSE_2X2 = 4,
    OP_LINEAR = 5,
    OP_VOCAB_ARGMAX_SOFTMAX = 6,
    OP_MHSA = 7,
    OP_LAYERNORM = 8,
    OP_MAXPOOL_2X2_SAME = 9,
    OP_AVGPOOL = 10,
    OP_GAP = 11,
    OP_RESIZE_NEAREST = 12,
    OP_CONCAT_C = 13,
    OP_ADD = 14,
    OP_MUL_CH = 15,
    OP_MUL_EW = 16,
    OP_ACT = 17,
    OP_SOFTMAX_LAST = 18,
    OP_NCHW_TO_BTC = 19,
    OP_BTC_ADD_NCHW_T = 20,
    OP_FLATTEN_2D = 21,
    OP_GATHER_C = 22,
    OP_SCATTER_ADD_C = 23
};

#pragma pack(push, 1)
struct COpDesc {
    int32_t op;
    int32_t n_in;
    int32_t in_tids[4];
    int32_t out_tid;
    int64_t w_off;
    int64_t b_off;
    int32_t i_params[12]; // cin, cout, kh, kw, sh, sw, ph, pw, group, act, has_res, extra
    float   f_params[4];  // eps / scale
};
#pragma pack(pop)

struct TensorShape {
    int ndim = 4;
    int d[4] = {0, 0, 0, 0};
    size_t numel() const {
        size_t n = 1;
        for (int i = 0; i < ndim; ++i) n *= (size_t)d[i];
        return n;
    }
    size_t nbytes() const { return numel() * sizeof(float); }
};

struct ShapeKey {
    int b, c, h, w;
    bool operator==(const ShapeKey& o) const { return b == o.b && c == o.c && h == o.h && w == o.w; }
};
struct ShapeKeyHash {
    size_t operator()(const ShapeKey& k) const {
        return ((size_t)k.b * 73856093u) ^ ((size_t)k.c * 19349663u) ^ ((size_t)k.h * 83492791u) ^ ((size_t)k.w * 2971215073u);
    }
};

struct ExecPlan {
    std::vector<TensorShape> shapes;
    std::vector<size_t> offsets;
    std::vector<bool> inplace_res_op;
    size_t arena_bytes = 0;
    size_t scratch_bytes = 0;
    size_t scratch_off = 0;
    CUgraph graph = nullptr;
    CUgraphExec graph_exec = nullptr;
    bool graph_captured = false;
    uint64_t graph_arena_gen = 0;
    int hit_count = 0;
    uint64_t last_used = 0;
};

// Dynamic cuBLAS loader (no cublas.lib needed on Windows!)
typedef cublasStatus_t (WINAPI *PFN_cublasCreate_v2)(cublasHandle_t*);
typedef cublasStatus_t (WINAPI *PFN_cublasDestroy_v2)(cublasHandle_t);
typedef cublasStatus_t (WINAPI *PFN_cublasSetStream_v2)(cublasHandle_t, cudaStream_t);
typedef cublasStatus_t (WINAPI *PFN_cublasSgemm_v2)(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const float*, const float*, int, const float*, int, const float*, float*, int);
typedef cublasStatus_t (WINAPI *PFN_cublasSgemmStridedBatched)(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const float*, const float*, int, long long, const float*, int, long long,
    const float*, float*, int, long long, int);

struct CuBlasAPI {
    HMODULE dll = nullptr;
    PFN_cublasCreate_v2 create = nullptr;
    PFN_cublasDestroy_v2 destroy = nullptr;
    PFN_cublasSetStream_v2 set_stream = nullptr;
    PFN_cublasSgemm_v2 sgemm = nullptr;
    PFN_cublasSgemmStridedBatched sgemm_batched = nullptr;
};

struct ModelHandle;

struct CudaContext {
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    CUstream stream = nullptr;
    CUmodule mod = nullptr;
    CuBlasAPI blas;
    cublasHandle_t cublas = nullptr;

    CUfunction fn_bias_act_res_nchw = nullptr;
    CUfunction fn_bias_act_res_nchw_vec4 = nullptr;
    CUfunction fn_bias_act_res_2d = nullptr;
    CUfunction fn_im2col_nchw = nullptr;
    CUfunction fn_igemm_64x64 = nullptr;
    CUfunction fn_igemm_128x32 = nullptr;
    CUfunction fn_wino_filter = nullptr;
    CUfunction fn_wino_input = nullptr;
    CUfunction fn_wino_output = nullptr;
    CUfunction fn_dw_conv = nullptr;
    CUfunction fn_dw_conv_s1_smem = nullptr;
    CUfunction fn_dw_conv_9x9_s1_smem = nullptr;
    CUfunction fn_dw_conv_9x9_s1_2px = nullptr;
    CUfunction fn_dw_conv_3x3_s1_vec4 = nullptr;
    CUfunction fn_dw_conv_32x8_smem = nullptr;
    CUfunction fn_dw_conv_32x4_smem = nullptr;
    CUfunction fn_dw_conv_1xk_smem = nullptr;
    CUfunction fn_conv_t2x2 = nullptr;
    CUfunction fn_pixel_shuffle_2x2 = nullptr;
    CUfunction fn_maxpool = nullptr;
    CUfunction fn_avgpool = nullptr;
    CUfunction fn_gap = nullptr;
    CUfunction fn_resize = nullptr;
    CUfunction fn_concat_c = nullptr;
    CUfunction fn_concat_c_vec4 = nullptr;
    CUfunction fn_add_ew = nullptr;
    CUfunction fn_add_ew_vec4 = nullptr;
    CUfunction fn_mul_ch = nullptr;
    CUfunction fn_mul_ch_vec4 = nullptr;
    CUfunction fn_gather_c = nullptr;
    CUfunction fn_gather_c_vec4 = nullptr;
    CUfunction fn_scatter_add_c = nullptr;
    CUfunction fn_scatter_add_c_vec4 = nullptr;
    CUfunction fn_mul_scalar = nullptr;
    CUfunction fn_act_ew = nullptr;
    CUfunction fn_layernorm = nullptr;
    CUfunction fn_qkv_split = nullptr;
    CUfunction fn_attn_merge = nullptr;
    CUfunction fn_softmax_rows = nullptr;
    CUfunction fn_nchw_to_btc = nullptr;
    CUfunction fn_btc_add_nchw_t = nullptr;
    CUfunction fn_vocab_chunk = nullptr;
    CUfunction fn_u8_to_nchw = nullptr;
    CUfunction fn_u8_to_nchw_masked = nullptr;

    // Shared persistent VRAM arena & pinned host buffer
    CUdeviceptr d_arena = 0;
    size_t d_arena_cap = 0;
    uint64_t arena_gen = 0;
    void* h_pinned = nullptr;
    size_t h_pinned_cap = 0;
    bool use_cuda_graphs = false;
    std::vector<ModelHandle*> models;
    uint64_t graph_clock = 0;
    int total_captured_graphs = 0;
};

struct ModelHandle {
    CudaContext* c = nullptr;
    int num_tensors = 0;
    int input_tid = 0;
    int output_tid = 0;
    int is_rec_argmax = 0;
    std::vector<COpDesc> ops;
    CUdeviceptr d_weights = 0;
    size_t weights_bytes = 0;
    std::unordered_map<ShapeKey, ExecPlan, ShapeKeyHash> plans;
};

static inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

static void destroy_all_graphs(CudaContext* c) {
    for (ModelHandle* m : c->models) {
        for (auto& kv : m->plans) {
            if (kv.second.graph_captured) {
                if (kv.second.graph_exec) cuGraphExecDestroy(kv.second.graph_exec);
                if (kv.second.graph) cuGraphDestroy(kv.second.graph);
                kv.second.graph_exec = nullptr;
                kv.second.graph = nullptr;
                kv.second.graph_captured = false;
            }
        }
    }
    c->total_captured_graphs = 0;
}

static void evict_lru_graph_if_needed(CudaContext* c, int max_graphs = 16) {
    while (c->total_captured_graphs >= max_graphs) {
        ExecPlan* victim = nullptr;
        uint64_t oldest = UINT64_MAX;
        for (ModelHandle* m : c->models) {
            for (auto& kv : m->plans) {
                if (kv.second.graph_captured && kv.second.last_used < oldest) {
                    oldest = kv.second.last_used;
                    victim = &kv.second;
                }
            }
        }
        if (!victim) {
            c->total_captured_graphs = 0;
            break;
        }
        if (victim->graph_exec) cuGraphExecDestroy(victim->graph_exec);
        if (victim->graph) cuGraphDestroy(victim->graph);
        victim->graph_exec = nullptr;
        victim->graph = nullptr;
        victim->graph_captured = false;
        c->total_captured_graphs--;
    }
}

static bool ensure_arena(CudaContext* c, size_t need_bytes) {
    if (need_bytes <= c->d_arena_cap) return true;
    constexpr size_t MAX_ARENA_BYTES = 1150ULL * 1024 * 1024;
    if (need_bytes > MAX_ARENA_BYTES) return false;
    size_t alloc_sz = std::min(MAX_ARENA_BYTES, align256(need_bytes + 16ULL * 1024 * 1024));
    if (c->d_arena) {
        cuStreamSynchronize(c->stream);
        destroy_all_graphs(c);
        cuMemFree(c->d_arena);
        c->d_arena = 0;
        c->d_arena_cap = 0;
    }
    if (cuMemAlloc(&c->d_arena, alloc_sz) != CUDA_SUCCESS) return false;
    c->d_arena_cap = alloc_sz;
    c->arena_gen++;
    return true;
}

static bool ensure_pinned(CudaContext* c, size_t need_bytes) {
    if (need_bytes <= c->h_pinned_cap) return true;
    size_t alloc_sz = align256(need_bytes + 4ULL * 1024 * 1024);
    if (c->h_pinned) {
        cuMemFreeHost(c->h_pinned);
        c->h_pinned = nullptr;
        c->h_pinned_cap = 0;
    }
    if (cuMemHostAlloc(&c->h_pinned, alloc_sz, 0) != CUDA_SUCCESS) return false;
    c->h_pinned_cap = alloc_sz;
    return true;
}

static bool build_exec_plan(ModelHandle* m, ShapeKey sk, ExecPlan& plan) {
    plan.shapes.assign(m->num_tensors, TensorShape{});
    plan.shapes[m->input_tid] = TensorShape{4, {sk.b, sk.c, sk.h, sk.w}};
    size_t max_scratch = 0;

    // 1. Exact shape inference
    for (const auto& op : m->ops) {
        const TensorShape& s0 = plan.shapes[op.in_tids[0]];
        TensorShape& so = plan.shapes[op.out_tid];
        switch (op.op) {
            case OP_CONV_1X1: {
                int cout = op.i_params[1];
                so = {4, {s0.d[0], cout, s0.d[2], s0.d[3]}};
                break;
            }
            case OP_CONV_IM2COL: {
                int cin = op.i_params[0], cout = op.i_params[1];
                int kh = op.i_params[2], kw = op.i_params[3];
                int sh = op.i_params[4], sw = op.i_params[5];
                int ph = op.i_params[6], pw = op.i_params[7];
                int same_upper = op.i_params[11];
                int ho = same_upper ? ((s0.d[2] + sh - 1) / sh) : ((s0.d[2] + 2 * ph - kh) / sh + 1);
                int wo = same_upper ? ((s0.d[3] + sw - 1) / sw) : ((s0.d[3] + 2 * pw - kw) / sw + 1);
                so = {4, {s0.d[0], cout, ho, wo}};
                int K = cin * kh * kw;
                const size_t IM2COL_MAX_FLOATS = (32ULL * 1024 * 1024) / sizeof(float);
                int max_tile_h = std::max(1, (int)(IM2COL_MAX_FLOATS / std::max<size_t>(1, (size_t)K * wo)));
                int tile_h = std::min(ho, max_tile_h);
                size_t col_bytes = align256((size_t)K * tile_h * wo * sizeof(float));
                if (kh == 3 && kw == 3 && sh == 1 && sw == 1 && ph == 1 && pw == 1 && !same_upper && cin >= 32 && cout >= 32 && ho >= 32 && wo >= 32) {
                    int th_tot = (ho + 1) / 2;
                    int tw = (wo + 1) / 2;
                    size_t u_bytes = align256((size_t)16 * cout * cin * sizeof(float));
                    const size_t WINO_BUDGET = 28ULL * 1024 * 1024;
                    size_t per_ty = (size_t)16 * (cin + cout) * tw * sizeof(float);
                    int tile_ty = std::min(th_tot, std::max(1, (int)(WINO_BUDGET / std::max<size_t>(1, per_ty))));
                    size_t v_bytes = align256((size_t)16 * cin * tile_ty * tw * sizeof(float));
                    size_t m_bytes = align256((size_t)16 * cout * tile_ty * tw * sizeof(float));
                    size_t wino_need = u_bytes + v_bytes + m_bytes;
                    if (wino_need > max_scratch) max_scratch = wino_need;
                }
                if (col_bytes > max_scratch) max_scratch = col_bytes;
                break;
            }
            case OP_CONV_DEPTHWISE: {
                int cout = op.i_params[1], kh = op.i_params[2], kw = op.i_params[3];
                int sh = op.i_params[4], sw = op.i_params[5], ph = op.i_params[6], pw = op.i_params[7];
                int ho = (s0.d[2] + 2 * ph - kh) / sh + 1;
                int wo = (s0.d[3] + 2 * pw - kw) / sw + 1;
                so = {4, {s0.d[0], cout, ho, wo}};
                break;
            }
            case OP_CONV_TRANSPOSE_2X2: {
                int cout = op.i_params[1];
                int H = s0.d[2], W = s0.d[3];
                so = {4, {s0.d[0], cout, H * 2, W * 2}};
                int cout4 = cout * 4;
                const size_t MAX_TMP_FLOATS = (32ULL * 1024 * 1024) / sizeof(float);
                int max_th = std::max(1, (int)(MAX_TMP_FLOATS / std::max<size_t>(1, (size_t)cout4 * W)));
                int tile_h = std::min(H, max_th);
                size_t need = align256((size_t)cout4 * tile_h * W * sizeof(float));
                if (need > max_scratch) max_scratch = need;
                break;
            }
            case OP_LINEAR: {
                int out_dim = op.i_params[1];
                so = s0;
                so.d[so.ndim - 1] = out_dim;
                break;
            }
            case OP_VOCAB_ARGMAX_SOFTMAX: {
                // Output stores [B, T, 2] floats (slot 0: int32 argmax reinterpreted, slot 1: float32 max_prob)
                int B = s0.d[0], T = s0.d[1];
                so = {3, {B, T, 2, 1}};
                int M = B * T;
                int chunk_n = 4096;
                // scratch: logits chunk [M, 4096] + run_max[M] + run_sum[M] + run_idx[M]
                size_t need = align256((size_t)M * chunk_n * sizeof(float)) + 3 * align256((size_t)M * sizeof(float));
                if (need > max_scratch) max_scratch = need;
                break;
            }
            case OP_MHSA: {
                int B = s0.d[0], T = s0.d[1];
                int H = op.i_params[0], Dh = op.i_params[1];
                so = {3, {B, T, H * Dh, 1}};
                size_t qkv_one = align256((size_t)B * H * T * Dh * sizeof(float));
                size_t attn_sz = align256((size_t)B * H * T * T * sizeof(float));
                size_t need = qkv_one * 4 + attn_sz * 2;
                if (need > max_scratch) max_scratch = need;
                break;
            }
            case OP_LAYERNORM:
            case OP_ADD:
            case OP_MUL_CH:
            case OP_MUL_EW:
            case OP_ACT:
            case OP_SOFTMAX_LAST:
            case OP_MAXPOOL_2X2_SAME:
                so = s0;
                break;
            case OP_AVGPOOL: {
                int kh = op.i_params[2], kw = op.i_params[3], sh = op.i_params[4], sw = op.i_params[5];
                int ho = (s0.d[2] - kh) / sh + 1;
                int wo = (s0.d[3] - kw) / sw + 1;
                so = {4, {s0.d[0], s0.d[1], ho, wo}};
                break;
            }
            case OP_GAP:
                so = {4, {s0.d[0], s0.d[1], 1, 1}};
                break;
            case OP_RESIZE_NEAREST: {
                int sh = op.i_params[4], sw = op.i_params[5];
                so = {4, {s0.d[0], s0.d[1], s0.d[2] * sh, s0.d[3] * sw}};
                break;
            }
            case OP_CONCAT_C: {
                int c_sum = 0;
                for (int k = 0; k < op.n_in; ++k) c_sum += plan.shapes[op.in_tids[k]].d[1];
                so = {4, {s0.d[0], c_sum, s0.d[2], s0.d[3]}};
                break;
            }
            case OP_NCHW_TO_BTC:
                so = {3, {s0.d[0], s0.d[3], s0.d[1], 1}};
                break;
            case OP_BTC_ADD_NCHW_T:
                so = s0;
                break;
            case OP_FLATTEN_2D:
                so = {2, {s0.d[0], (int)(s0.numel() / (size_t)s0.d[0]), 1, 1}};
                break;
            case OP_GATHER_C: {
                int cout = op.i_params[1];
                so = {4, {s0.d[0], cout, s0.d[2], s0.d[3]}};
                break;
            }
            case OP_SCATTER_ADD_C: {
                so = plan.shapes[op.in_tids[1]];
                break;
            }
            default:
                return false;
        }
    }

    // 2. Exact liveness-based greedy VRAM arena packing
    int n_ops = (int)m->ops.size();
    std::vector<int> first_use(m->num_tensors, -1);
    std::vector<int> last_use(m->num_tensors, -1);
    first_use[m->input_tid] = 0;
    last_use[m->input_tid] = 0;
    for (int i = 0; i < n_ops; ++i) {
        const auto& op = m->ops[i];
        if (first_use[op.out_tid] < 0) first_use[op.out_tid] = i;
        last_use[op.out_tid] = std::max(last_use[op.out_tid], i);
        for (int k = 0; k < op.n_in; ++k) {
            int t = op.in_tids[k];
            last_use[t] = std::max(last_use[t], i);
        }
    }
    last_use[m->output_tid] = n_ops; // keep output alive until end

    struct Block { size_t off, sz; };
    std::vector<Block> free_list;
    plan.offsets.assign(m->num_tensors, 0);
    std::vector<bool> allocated(m->num_tensors, false);
    size_t peak = 0;

    auto alloc_tid = [&](int t) {
        if (allocated[t]) return;
        size_t sz = align256(std::max<size_t>(plan.shapes[t].nbytes(), 256));
        // Best-fit search in free_list
        int best = -1;
        size_t best_sz = SIZE_MAX;
        for (int j = 0; j < (int)free_list.size(); ++j) {
            if (free_list[j].sz >= sz && free_list[j].sz < best_sz) {
                best = j;
                best_sz = free_list[j].sz;
            }
        }
        if (best >= 0) {
            plan.offsets[t] = free_list[best].off;
            if (free_list[best].sz > sz) {
                free_list[best].off += sz;
                free_list[best].sz -= sz;
            } else {
                free_list.erase(free_list.begin() + best);
            }
        } else {
            plan.offsets[t] = peak;
            peak += sz;
        }
        allocated[t] = true;
    };

    auto free_tid = [&](int t) {
        if (!allocated[t]) return;
        allocated[t] = false;
        size_t sz = align256(std::max<size_t>(plan.shapes[t].nbytes(), 256));
        free_list.push_back({plan.offsets[t], sz});
        // Coalesce adjacent free blocks
        std::sort(free_list.begin(), free_list.end(), [](const Block& a, const Block& b){ return a.off < b.off; });
        std::vector<Block> merged;
        for (auto& b : free_list) {
            if (!merged.empty() && merged.back().off + merged.back().sz == b.off) {
                merged.back().sz += b.sz;
            } else {
                merged.push_back(b);
            }
        }
        free_list.swap(merged);
    };

    plan.inplace_res_op.assign(n_ops, false);
    alloc_tid(m->input_tid);
    for (int i = 0; i < n_ops; ++i) {
        const auto& op = m->ops[i];
        bool aliased = false;
        if (op.op == OP_CONV_1X1 && op.i_params[9] == 0 && op.i_params[10] == 1 && op.n_in >= 2) {
            int r_tid = op.in_tids[1];
            if (r_tid != op.in_tids[0] && r_tid != m->input_tid && r_tid != m->output_tid &&
                last_use[r_tid] == i && allocated[r_tid] &&
                plan.shapes[r_tid].nbytes() == plan.shapes[op.out_tid].nbytes()) {
                plan.offsets[op.out_tid] = plan.offsets[r_tid];
                allocated[op.out_tid] = true;
                allocated[r_tid] = false;
                plan.inplace_res_op[i] = true;
                aliased = true;
            }
        }
        if (!aliased) {
            alloc_tid(op.out_tid);
        }
        for (int k = 0; k < op.n_in; ++k) {
            int t = op.in_tids[k];
            if (last_use[t] == i && t != m->output_tid) {
                free_tid(t);
            }
        }
    }

    plan.scratch_off = align256(peak);
    plan.scratch_bytes = align256(max_scratch);
    plan.arena_bytes = plan.scratch_off + plan.scratch_bytes;
    return true;
}

static bool dispatch_ops(ModelHandle* m, const ExecPlan& plan, float* op_times_ms = nullptr) {
    CudaContext* c = m->c;
    CUdeviceptr base = c->d_arena;
    CUdeviceptr wbase = m->d_weights;
    CUdeviceptr scratch = base + plan.scratch_off;
    const float alpha = 1.0f, beta = 0.0f;

    auto ptr_of = [&](int tid) -> CUdeviceptr { return base + plan.offsets[tid]; };
    auto w_of = [&](int64_t off) -> CUdeviceptr { return off >= 0 ? (wbase + (size_t)off) : 0; };

    CUevent ev0 = nullptr, ev1 = nullptr;
    if (op_times_ms) {
        cuEventCreate(&ev0, 0);
        cuEventCreate(&ev1, 0);
    }

    for (size_t op_i = 0; op_i < m->ops.size(); ++op_i) {
        const auto& op = m->ops[op_i];
        if (op_times_ms) cuEventRecord(ev0, c->stream);
        const TensorShape& s0 = plan.shapes[op.in_tids[0]];
        const TensorShape& so = plan.shapes[op.out_tid];
        CUdeviceptr d_in0 = ptr_of(op.in_tids[0]);
        CUdeviceptr d_out = ptr_of(op.out_tid);
        CUdeviceptr d_w = w_of(op.w_off);
        CUdeviceptr d_b = w_of(op.b_off);

        switch (op.op) {
            case OP_CONV_1X1: {
                int B = s0.d[0], Cin = op.i_params[0], Cout = op.i_params[1];
                int HW = s0.d[2] * s0.d[3];
                int act = op.i_params[9], has_res = op.i_params[10];
                int has_bias = (op.b_off >= 0) ? 1 : 0;
                bool inplace_res = plan.inplace_res_op[op_i];
                const float beta_use = inplace_res ? 1.0f : 0.0f;
                // Row-major: Y_b[Cout, HW] = W[Cout, Cin] * X_b[Cin, HW] (+ Y_b if inplace_res)
                if (B == 1) {
                    c->blas.sgemm(c->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        HW, Cout, Cin, &alpha,
                        (const float*)d_in0, HW,
                        (const float*)d_w, Cin,
                        &beta_use, (float*)d_out, HW);
                } else {
                    c->blas.sgemm_batched(c->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        HW, Cout, Cin, &alpha,
                        (const float*)d_in0, HW, (long long)Cin * HW,
                        (const float*)d_w, Cin, 0LL,
                        &beta_use, (float*)d_out, HW, (long long)Cout * HW, B);
                }
                int eff_has_res = inplace_res ? 0 : has_res;
                if (has_bias || act != 0 || eff_has_res) {
                    CUdeviceptr d_res = eff_has_res ? ptr_of(op.in_tids[1]) : 0;
                    if ((HW & 3) == 0) {
                        int HW4 = HW >> 2;
                        int total4 = B * Cout * HW4;
                        int grid = (total4 + 255) / 256;
                        void* args[] = {&d_out, &d_b, &d_res, &B, &Cout, &HW4, &act, &has_bias, &eff_has_res};
                        cuLaunchKernel(c->fn_bias_act_res_nchw_vec4, grid, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                    } else {
                        int total = B * Cout * HW;
                        int grid = (total + 255) / 256;
                        void* args[] = {&d_out, &d_b, &d_res, &B, &Cout, &HW, &act, &has_bias, &eff_has_res};
                        cuLaunchKernel(c->fn_bias_act_res_nchw, grid, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                    }
                }
                break;
            }
            case OP_CONV_IM2COL: {
                int B = s0.d[0], Cin = op.i_params[0], Cout = op.i_params[1];
                int Kh = op.i_params[2], Kw = op.i_params[3];
                int Sh = op.i_params[4], Sw = op.i_params[5];
                int Ph = op.i_params[6], Pw = op.i_params[7];
                int H = s0.d[2], W = s0.d[3], Ho = so.d[2], Wo = so.d[3];
                int HW_out = Ho * Wo;
                int K = Cin * Kh * Kw;
                int act = op.i_params[9], has_res = op.i_params[10];
                int has_bias = (op.b_off >= 0) ? 1 : 0;
                CUdeviceptr d_res = has_res ? ptr_of(op.in_tids[1]) : 0;

                // Fast Path 1: Winograd F(2x2, 3x3) for 3x3 stride-1 pad-1 (2.25x fewer FLOPs + cuBLAS 1000 GFLOP/s!)
                if (Kh == 3 && Kw == 3 && Sh == 1 && Sw == 1 && Ph == 1 && Pw == 1 && op.i_params[11] == 0 &&
                    Cin >= 32 && Cout >= 32 && Ho >= 32 && Wo >= 32 && Ho == H && Wo == W) {
                    int th_tot = (H + 1) / 2;
                    int tw = (W + 1) / 2;
                    size_t u_bytes = align256((size_t)16 * Cout * Cin * sizeof(float));
                    const size_t WINO_BUDGET = 28ULL * 1024 * 1024;
                    size_t per_ty = (size_t)16 * (Cin + Cout) * tw * sizeof(float);
                    int tile_ty = std::min(th_tot, std::max(1, (int)(WINO_BUDGET / std::max<size_t>(1, per_ty))));
                    CUdeviceptr dU = scratch;
                    CUdeviceptr dV = dU + u_bytes;
                    CUdeviceptr dM = dV + align256((size_t)16 * Cin * tile_ty * tw * sizeof(float));

                    int wf_tot = Cout * Cin;
                    void* fargs[] = {&d_w, &dU, &Cout, &Cin};
                    cuLaunchKernel(c->fn_wino_filter, (wf_tot + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, fargs, nullptr);

                    for (int b = 0; b < B; ++b) {
                        CUdeviceptr x_b = d_in0 + (size_t)b * Cin * H * W * sizeof(float);
                        CUdeviceptr y_b = d_out + (size_t)b * Cout * H * W * sizeof(float);
                        CUdeviceptr r_b = has_res ? (d_res + (size_t)b * Cout * H * W * sizeof(float)) : 0;
                        for (int ty0 = 0; ty0 < th_tot; ty0 += tile_ty) {
                            int tty = std::min(tile_ty, th_tot - ty0);
                            int P = tty * tw;
                            int vi_tot = Cin * P;
                            void* iargs[] = {&x_b, &dV, &Cin, &H, &W, &ty0, &tty, &tw};
                            cuLaunchKernel(c->fn_wino_input, (vi_tot + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, iargs, nullptr);

                            c->blas.sgemm_batched(c->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                P, Cout, Cin, &alpha,
                                (const float*)dV, P, (long long)Cin * P,
                                (const float*)dU, Cin, (long long)Cout * Cin,
                                &beta, (float*)dM, P, (long long)Cout * P, 16);

                            int vo_tot = Cout * P;
                            void* oargs[] = {&dM, &d_b, &r_b, &y_b, &Cout, &H, &W, &ty0, &tty, &tw, &act, &has_bias, &has_res};
                            cuLaunchKernel(c->fn_wino_output, (vo_tot + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, oargs, nullptr);
                        }
                    }
                    break;
                }

                // Fast Path 2: Zero-im2col Direct Implicit-GEMM on high-res or small-Cout layers!
                if (Cout <= 32 && HW_out >= 1024 && B <= 65535) {
                    int gx = (HW_out + 127) / 128;
                    int gy = (Cout + 31) / 32;
                    void* args[] = {&d_in0, &d_w, &d_b, &d_res, &d_out, &Cin, &Cout, &H, &W, &Ho, &Wo,
                                    &Kh, &Kw, &Sh, &Sw, &Ph, &Pw, &act, &has_bias, &has_res};
                    cuLaunchKernel(c->fn_igemm_128x32, gx, gy, B, 32, 8, 1, 0, c->stream, args, nullptr);
                    break;
                } else if (Cout <= 128 && HW_out >= 512 && (size_t)B * (size_t)HW_out >= 4096 && B <= 65535) {
                    int gx = (HW_out + 63) / 64;
                    int gy = (Cout + 63) / 64;
                    void* args[] = {&d_in0, &d_w, &d_b, &d_res, &d_out, &Cin, &Cout, &H, &W, &Ho, &Wo,
                                    &Kh, &Kw, &Sh, &Sw, &Ph, &Pw, &act, &has_bias, &has_res};
                    cuLaunchKernel(c->fn_igemm_64x64, gx, gy, B, 16, 16, 1, 0, c->stream, args, nullptr);
                    break;
                }

                const size_t IM2COL_MAX_FLOATS = (32ULL * 1024 * 1024) / sizeof(float);
                int max_tile_h = std::max(1, (int)(IM2COL_MAX_FLOATS / std::max<size_t>(1, (size_t)K * Wo)));
                int tile_h = std::min(Ho, max_tile_h);
                for (int b = 0; b < B; ++b) {
                    CUdeviceptr x_b = d_in0 + (size_t)b * Cin * H * W * sizeof(float);
                    CUdeviceptr y_b = d_out + (size_t)b * Cout * HW_out * sizeof(float);
                    for (int h0 = 0; h0 < Ho; h0 += tile_h) {
                        int th = std::min(tile_h, Ho - h0);
                        int tile_hw = th * Wo;
                        int total_col = K * tile_hw;
                        int grid_c = (total_col + 255) / 256;
                        void* cargs[] = {&x_b, &scratch, &Cin, &H, &W, &Kh, &Kw, &Sh, &Sw, &Ph, &Pw, &Ho, &Wo, &h0, &th};
                        cuLaunchKernel(c->fn_im2col_nchw, grid_c, 1, 1, 256, 1, 1, 0, c->stream, cargs, nullptr);
                        c->blas.sgemm(c->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            tile_hw, Cout, K, &alpha,
                            (const float*)scratch, tile_hw,
                            (const float*)d_w, K,
                            &beta, (float*)y_b + (size_t)h0 * Wo, HW_out);
                    }
                }
                if (has_bias || act != 0 || has_res) {
                    CUdeviceptr d_res = has_res ? ptr_of(op.in_tids[1]) : 0;
                    if ((HW_out & 3) == 0) {
                        int HW4 = HW_out >> 2;
                        int total4 = B * Cout * HW4;
                        int grid = (total4 + 255) / 256;
                        void* args[] = {&d_out, &d_b, &d_res, &B, &Cout, &HW4, &act, &has_bias, &has_res};
                        cuLaunchKernel(c->fn_bias_act_res_nchw_vec4, grid, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                    } else {
                        int total = B * Cout * HW_out;
                        int grid = (total + 255) / 256;
                        void* args[] = {&d_out, &d_b, &d_res, &B, &Cout, &HW_out, &act, &has_bias, &has_res};
                        cuLaunchKernel(c->fn_bias_act_res_nchw, grid, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                    }
                }
                break;
            }
            case OP_CONV_DEPTHWISE: {
                int B = s0.d[0], C = s0.d[1], H = s0.d[2], W = s0.d[3], Ho = so.d[2], Wo = so.d[3];
                int Kh = op.i_params[2], Kw = op.i_params[3], Sh = op.i_params[4], Sw = op.i_params[5];
                int Ph = op.i_params[6], Pw = op.i_params[7], act = op.i_params[9], has_res = op.i_params[10];
                int has_bias = (op.b_off >= 0) ? 1 : 0;
                CUdeviceptr d_res = has_res ? ptr_of(op.in_tids[1]) : 0;
                if (Sh == 1 && Sw == 1 && Kh == 3 && Kw == 3 && Ph == 1 && Pw == 1 && Ho == H && Wo == W && (W & 3) == 0) {
                    int total4 = B * C * H * (W >> 2);
                    void* args[] = {&d_in0, &d_w, &d_b, &d_res, &d_out, &B, &C, &H, &W, &act, &has_bias, &has_res};
                    cuLaunchKernel(c->fn_dw_conv_3x3_s1_vec4, (total4 + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                } else if (Sh == 1 && Sw == 1 && Kh == 1 && Kw <= 15 && Ho == H && Wo == W && B * C <= 65535) {
                    int gx = (W + 127) / 128;
                    void* args[] = {&d_in0, &d_w, &d_b, &d_res, &d_out, &C, &H, &W, &Kw, &Pw, &act, &has_bias, &has_res};
                    cuLaunchKernel(c->fn_dw_conv_1xk_smem, gx, H, B * C, 128, 1, 1, 0, c->stream, args, nullptr);
                } else if (Sh == 1 && Sw == 1 && Kh == 9 && Kw == 9 && Ph == 4 && Pw == 4 && Ho == H && Wo == W && H >= 12 && W >= 12 && B * C <= 65535) {
                    int gx = (W + 15) / 16;
                    int gy = (H + 31) / 32;
                    void* args[] = {&d_in0, &d_w, &d_b, &d_res, &d_out, &C, &H, &W, &act, &has_bias, &has_res};
                    cuLaunchKernel(c->fn_dw_conv_9x9_s1_2px, gx, gy, B * C, 16, 16, 1, 0, c->stream, args, nullptr);
                } else if (Sh == 1 && Sw == 1 && Kh >= 3 && Kw >= 3 && Kh <= 7 && Kw <= 7 && Ph <= 3 && Pw <= 3 && Ho == H && Wo == W && H <= 4 && W >= 16 && B * C <= 65535) {
                    int gx = (W + 31) / 32;
                    int gy = (H + 3) / 4;
                    void* args[] = {&d_in0, &d_w, &d_b, &d_res, &d_out, &C, &H, &W, &Kh, &Kw, &Ph, &Pw, &act, &has_bias, &has_res};
                    cuLaunchKernel(c->fn_dw_conv_32x4_smem, gx, gy, B * C, 32, 4, 1, 0, c->stream, args, nullptr);
                } else if (Sh == 1 && Sw == 1 && Kh >= 3 && Kw >= 3 && Kh <= 7 && Kw <= 7 && Ph <= 3 && Pw <= 3 && Ho == H && Wo == W && H >= 5 && H <= 11 && W >= 16 && B * C <= 65535) {
                    int gx = (W + 31) / 32;
                    int gy = (H + 7) / 8;
                    void* args[] = {&d_in0, &d_w, &d_b, &d_res, &d_out, &C, &H, &W, &Kh, &Kw, &Ph, &Pw, &act, &has_bias, &has_res};
                    cuLaunchKernel(c->fn_dw_conv_32x8_smem, gx, gy, B * C, 32, 8, 1, 0, c->stream, args, nullptr);
                } else if (Sh == 1 && Sw == 1 && Kh >= 3 && Kw >= 3 && Kh <= 9 && Kw <= 9 && Ph <= 4 && Pw <= 4 && Ho == H && Wo == W && H >= 12 && W >= 12 && B * C <= 65535) {
                    int gx = (W + 15) / 16;
                    int gy = (H + 15) / 16;
                    void* args[] = {&d_in0, &d_w, &d_b, &d_res, &d_out, &C, &H, &W, &Kh, &Kw, &Ph, &Pw, &act, &has_bias, &has_res};
                    cuLaunchKernel(c->fn_dw_conv_s1_smem, gx, gy, B * C, 16, 16, 1, 0, c->stream, args, nullptr);
                } else {
                    int total = B * C * Ho * Wo;
                    int grid = (total + 255) / 256;
                    void* args[] = {&d_in0, &d_w, &d_b, &d_res, &d_out, &B, &C, &H, &W, &Ho, &Wo,
                                    &Kh, &Kw, &Sh, &Sw, &Ph, &Pw, &act, &has_bias, &has_res};
                    cuLaunchKernel(c->fn_dw_conv, grid, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                }
                break;
            }
            case OP_CONV_TRANSPOSE_2X2: {
                int B = s0.d[0], Cin = op.i_params[0], Cout = op.i_params[1];
                int H = s0.d[2], W = s0.d[3], act = op.i_params[9];
                int has_bias = (op.b_off >= 0) ? 1 : 0;
                int HW = H * W;
                int Cout4 = Cout * 4;
                const size_t MAX_TMP_FLOATS = (32ULL * 1024 * 1024) / sizeof(float);
                int max_th = std::max(1, (int)(MAX_TMP_FLOATS / std::max<size_t>(1, (size_t)Cout4 * W)));
                int tile_h = std::min(H, max_th);
                for (int b = 0; b < B; ++b) {
                    CUdeviceptr x_b = d_in0 + (size_t)b * Cin * HW * sizeof(float);
                    CUdeviceptr y_b = d_out + (size_t)b * Cout * (H * 2) * (W * 2) * sizeof(float);
                    for (int h0 = 0; h0 < H; h0 += tile_h) {
                        int th = std::min(tile_h, H - h0);
                        int tile_hw = th * W;
                        c->blas.sgemm(c->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                            tile_hw, Cout4, Cin, &alpha,
                            (const float*)x_b + (size_t)h0 * W, HW,
                            (const float*)d_w, Cout4,
                            &beta, (float*)scratch, tile_hw);
                        int total = Cout * (th * 2) * (W * 2);
                        int grid = (total + 255) / 256;
                        void* pargs[] = {&scratch, &d_b, &y_b, &Cout, &H, &W, &h0, &th, &act, &has_bias};
                        cuLaunchKernel(c->fn_pixel_shuffle_2x2, grid, 1, 1, 256, 1, 1, 0, c->stream, pargs, nullptr);
                    }
                }
                break;
            }
            case OP_LINEAR: {
                int K = op.i_params[0], N = op.i_params[1];
                int M = (int)(s0.numel() / (size_t)K);
                int act = op.i_params[9], has_res = op.i_params[10];
                int has_bias = (op.b_off >= 0) ? 1 : 0;
                // Row-major C[M, N] = A[M, K] * B[K, N] -> Col-major C^T[N, M] = B^T[N, K] * A^T[K, M]
                c->blas.sgemm(c->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    N, M, K, &alpha,
                    (const float*)d_w, N,
                    (const float*)d_in0, K,
                    &beta, (float*)d_out, N);
                if (has_bias || act != 0 || has_res) {
                    CUdeviceptr d_res = has_res ? ptr_of(op.in_tids[1]) : 0;
                    int total = M * N;
                    int grid = (total + 255) / 256;
                    void* args[] = {&d_out, &d_b, &d_res, &M, &N, &act, &has_bias, &has_res};
                    cuLaunchKernel(c->fn_bias_act_res_2d, grid, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                }
                break;
            }
            case OP_VOCAB_ARGMAX_SOFTMAX: {
                int K = op.i_params[0], V = op.i_params[1];
                int M = s0.d[0] * s0.d[1];
                const int CHUNK = 4096;
                CUdeviceptr d_logits = scratch;
                CUdeviceptr d_rmax = scratch + align256((size_t)M * CHUNK * sizeof(float));
                CUdeviceptr d_rsum = d_rmax + align256((size_t)M * sizeof(float));
                CUdeviceptr d_ridx = d_rsum + align256((size_t)M * sizeof(float));

                for (int off = 0; off < V; off += CHUNK) {
                    int cn = std::min(CHUNK, V - off);
                    // W is [K, V] row-major, so column slice starting at `off` has leading dim V!
                    const float* w_col = (const float*)d_w + off;
                    c->blas.sgemm(c->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        cn, M, K, &alpha,
                        w_col, V,
                        (const float*)d_in0, K,
                        &beta, (float*)d_logits, cn);
                    int is_first = (off == 0) ? 1 : 0;
                    int is_last = (off + cn >= V) ? 1 : 0;
                    void* args[] = {&d_logits, &d_b, &d_rmax, &d_rsum, &d_ridx, &M, &cn, &off, &is_first, &is_last};
                    cuLaunchKernel(c->fn_vocab_chunk, M, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                }
                // Pack [M] int32 idx then [M] float32 prob directly into d_out
                cuMemcpyDtoDAsync(d_out, d_ridx, (size_t)M * sizeof(int32_t), c->stream);
                cuMemcpyDtoDAsync(d_out + (size_t)M * sizeof(int32_t), d_rsum, (size_t)M * sizeof(float), c->stream);
                break;
            }
            case OP_MHSA: {
                int B = s0.d[0], T = s0.d[1];
                int H = op.i_params[0], Dh = op.i_params[1];
                float q_scale = op.f_params[0];
                int BH = B * H;
                size_t qkv_one = align256((size_t)BH * T * Dh * sizeof(float));
                size_t attn_sz = align256((size_t)BH * T * T * sizeof(float));
                CUdeviceptr dQ = scratch;
                CUdeviceptr dK = dQ + qkv_one;
                CUdeviceptr dV = dK + qkv_one;
                CUdeviceptr dO = dV + qkv_one;
                CUdeviceptr dS = dO + qkv_one;
                CUdeviceptr dP = dS + attn_sz;

                int total = BH * T * Dh;
                int grid = (total + 255) / 256;
                void* sargs[] = {&d_in0, &dQ, &dK, &dV, &B, &T, &H, &Dh, &q_scale};
                cuLaunchKernel(c->fn_qkv_split, grid, 1, 1, 256, 1, 1, 0, c->stream, sargs, nullptr);

                // S[BH, T, T] = Q[BH, T, Dh] * K^T[BH, Dh, T]
                // Col-major: S^T[T, T] = K[Dh, T]^T * Q^T[Dh, T] -> opA=T (K is [T,Dh] row = [Dh,T] col), opB=N
                c->blas.sgemm_batched(c->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    T, T, Dh, &alpha,
                    (const float*)dK, Dh, (long long)T * Dh,
                    (const float*)dQ, Dh, (long long)T * Dh,
                    &beta, (float*)dS, T, (long long)T * T, BH);

                int rows = BH * T;
                void* smargs[] = {&dS, &dP, &rows, &T};
                cuLaunchKernel(c->fn_softmax_rows, rows, 1, 1, 256, 1, 1, 0, c->stream, smargs, nullptr);

                // O[BH, T, Dh] = P[BH, T, T] * V[BH, T, Dh]
                c->blas.sgemm_batched(c->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    Dh, T, T, &alpha,
                    (const float*)dV, Dh, (long long)T * Dh,
                    (const float*)dP, T, (long long)T * T,
                    &beta, (float*)dO, Dh, (long long)T * Dh, BH);

                void* margs[] = {&dO, &d_out, &B, &T, &H, &Dh};
                cuLaunchKernel(c->fn_attn_merge, grid, 1, 1, 256, 1, 1, 0, c->stream, margs, nullptr);
                break;
            }
            case OP_LAYERNORM: {
                int D = op.i_params[0];
                float eps = op.f_params[0];
                int M = (int)(s0.numel() / (size_t)D);
                void* args[] = {&d_in0, &d_w, &d_b, &d_out, &M, &D, &eps};
                cuLaunchKernel(c->fn_layernorm, M, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                break;
            }
            case OP_MAXPOOL_2X2_SAME: {
                int B = s0.d[0], C = s0.d[1], H = s0.d[2], W = s0.d[3];
                int total = B * C * H * W;
                void* args[] = {&d_in0, &d_out, &B, &C, &H, &W};
                cuLaunchKernel(c->fn_maxpool, (total + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                break;
            }
            case OP_AVGPOOL: {
                int B = s0.d[0], C = s0.d[1], H = s0.d[2], W = s0.d[3], Ho = so.d[2], Wo = so.d[3];
                int Kh = op.i_params[2], Kw = op.i_params[3], Sh = op.i_params[4], Sw = op.i_params[5];
                int total = B * C * Ho * Wo;
                void* args[] = {&d_in0, &d_out, &B, &C, &H, &W, &Ho, &Wo, &Kh, &Kw, &Sh, &Sw};
                cuLaunchKernel(c->fn_avgpool, (total + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                break;
            }
            case OP_GAP: {
                int BC = s0.d[0] * s0.d[1], HW = s0.d[2] * s0.d[3];
                void* args[] = {&d_in0, &d_out, &BC, &HW};
                cuLaunchKernel(c->fn_gap, BC, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                break;
            }
            case OP_RESIZE_NEAREST: {
                int B = s0.d[0], C = s0.d[1], H = s0.d[2], W = s0.d[3];
                int sh = op.i_params[4], sw = op.i_params[5];
                int total = B * C * (H * sh) * (W * sw);
                void* args[] = {&d_in0, &d_out, &B, &C, &H, &W, &sh, &sw};
                cuLaunchKernel(c->fn_resize, (total + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                break;
            }
            case OP_CONCAT_C: {
                int B = so.d[0], C_dst = so.d[1], HW = so.d[2] * so.d[3];
                int c_off = 0;
                for (int k = 0; k < op.n_in; ++k) {
                    int t = op.in_tids[k];
                    int C_src = plan.shapes[t].d[1];
                    CUdeviceptr d_src = ptr_of(t);
                    if ((HW & 3) == 0) {
                        int HW4 = HW >> 2;
                        int total4 = B * C_src * HW4;
                        void* args[] = {&d_src, &d_out, &B, &C_src, &C_dst, &c_off, &HW4};
                        cuLaunchKernel(c->fn_concat_c_vec4, (total4 + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                    } else {
                        int total = B * C_src * HW;
                        void* args[] = {&d_src, &d_out, &B, &C_src, &C_dst, &c_off, &HW};
                        cuLaunchKernel(c->fn_concat_c, (total + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                    }
                    c_off += C_src;
                }
                break;
            }
            case OP_ADD: {
                CUdeviceptr d_in1 = ptr_of(op.in_tids[1]);
                int total = (int)so.numel();
                if ((total & 3) == 0) {
                    int total4 = total >> 2;
                    void* args[] = {&d_in0, &d_in1, &d_out, &total4};
                    cuLaunchKernel(c->fn_add_ew_vec4, (total4 + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                } else {
                    void* args[] = {&d_in0, &d_in1, &d_out, &total};
                    cuLaunchKernel(c->fn_add_ew, (total + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                }
                break;
            }
            case OP_MUL_CH: {
                CUdeviceptr d_in1 = ptr_of(op.in_tids[1]);
                const TensorShape& s1 = plan.shapes[op.in_tids[1]];
                CUdeviceptr dx = (s0.numel() >= s1.numel()) ? d_in0 : d_in1;
                CUdeviceptr dg = (s0.numel() >= s1.numel()) ? d_in1 : d_in0;
                const TensorShape& sx = (s0.numel() >= s1.numel()) ? s0 : s1;
                int B = sx.d[0], C = sx.d[1], HW = sx.d[2] * sx.d[3];
                if ((HW & 3) == 0) {
                    int HW4 = HW >> 2;
                    int total4 = B * C * HW4;
                    void* args[] = {&dx, &dg, &d_out, &B, &C, &HW4};
                    cuLaunchKernel(c->fn_mul_ch_vec4, (total4 + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                } else {
                    int total = B * C * HW;
                    void* args[] = {&dx, &dg, &d_out, &B, &C, &HW};
                    cuLaunchKernel(c->fn_mul_ch, (total + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                }
                break;
            }
            case OP_MUL_EW: {
                int total = (int)so.numel();
                float scale = op.f_params[0];
                void* args[] = {&d_in0, &d_out, &total, &scale};
                cuLaunchKernel(c->fn_mul_scalar, (total + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                break;
            }
            case OP_ACT: {
                int total = (int)so.numel();
                int act = op.i_params[9];
                void* args[] = {&d_in0, &d_out, &total, &act};
                cuLaunchKernel(c->fn_act_ew, (total + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                break;
            }
            case OP_SOFTMAX_LAST: {
                int N = s0.d[s0.ndim - 1];
                int M = (int)(s0.numel() / (size_t)N);
                void* args[] = {&d_in0, &d_out, &M, &N};
                cuLaunchKernel(c->fn_softmax_rows, M, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                break;
            }
            case OP_NCHW_TO_BTC: {
                int B = s0.d[0], C = s0.d[1], T = s0.d[3];
                int total = B * C * T;
                void* args[] = {&d_in0, &d_out, &B, &C, &T};
                cuLaunchKernel(c->fn_nchw_to_btc, (total + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                break;
            }
            case OP_BTC_ADD_NCHW_T: {
                CUdeviceptr d_nchw = ptr_of(op.in_tids[1]);
                int B = s0.d[0], T = s0.d[1], C = s0.d[2];
                int total = B * C * T;
                void* args[] = {&d_in0, &d_nchw, &d_out, &B, &C, &T};
                cuLaunchKernel(c->fn_btc_add_nchw_t, (total + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                break;
            }
            case OP_FLATTEN_2D: {
                cuMemcpyDtoDAsync(d_out, d_in0, so.nbytes(), c->stream);
                break;
            }
            case OP_GATHER_C: {
                int B = s0.d[0], Cin = op.i_params[0], Cout = op.i_params[1], HW = s0.d[2] * s0.d[3];
                if ((HW & 3) == 0) {
                    int HW4 = HW >> 2;
                    int total4 = B * Cout * HW4;
                    void* args[] = {&d_in0, &d_w, &d_out, &B, &Cin, &Cout, &HW4};
                    cuLaunchKernel(c->fn_gather_c_vec4, (total4 + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                } else {
                    int total = B * Cout * HW;
                    void* args[] = {&d_in0, &d_w, &d_out, &B, &Cin, &Cout, &HW};
                    cuLaunchKernel(c->fn_gather_c, (total + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                }
                break;
            }
            case OP_SCATTER_ADD_C: {
                CUdeviceptr d_res = ptr_of(op.in_tids[1]);
                int B = so.d[0], C_comp = op.i_params[0], Cout = op.i_params[1], HW = so.d[2] * so.d[3];
                int has_bias = (op.b_off >= 0) ? 1 : 0;
                if ((HW & 3) == 0) {
                    int HW4 = HW >> 2;
                    int total4 = B * Cout * HW4;
                    void* args[] = {&d_in0, &d_res, &d_b, &d_w, &d_out, &B, &C_comp, &Cout, &HW4, &has_bias};
                    cuLaunchKernel(c->fn_scatter_add_c_vec4, (total4 + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                } else {
                    int total = B * Cout * HW;
                    void* args[] = {&d_in0, &d_res, &d_b, &d_w, &d_out, &B, &C_comp, &Cout, &HW, &has_bias};
                    cuLaunchKernel(c->fn_scatter_add_c, (total + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, args, nullptr);
                }
                break;
            }
            default:
                if (op_times_ms) { cuEventDestroy(ev0); cuEventDestroy(ev1); }
                return false;
        }
        if (op_times_ms) {
            cuEventRecord(ev1, c->stream);
            cuEventSynchronize(ev1);
            float ms = 0.0f;
            cuEventElapsedTime(&ms, ev0, ev1);
            op_times_ms[op_i] = ms;
        }
    }
    if (op_times_ms) {
        cuEventDestroy(ev0);
        cuEventDestroy(ev1);
    }
    return true;
}

extern "C" {

__declspec(dllexport) void* r950m_init(const char* cubin_path, const char* cublas_dll_path, int use_cuda_graphs) {
    if (cuInit(0) != CUDA_SUCCESS) return nullptr;
    auto* c = new CudaContext();
    c->use_cuda_graphs = (use_cuda_graphs != 0);
    if (cuDeviceGet(&c->dev, 0) != CUDA_SUCCESS) { delete c; return nullptr; }
    if (cuCtxCreate(&c->ctx, 0, c->dev) != CUDA_SUCCESS) { delete c; return nullptr; }
    if (cuStreamCreate(&c->stream, 0) != CUDA_SUCCESS) { delete c; return nullptr; }

    // Load cubin
    FILE* f = fopen(cubin_path, "rb");
    if (!f) { delete c; return nullptr; }
    fseek(f, 0, SEEK_END);
    size_t sz = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> buf(sz);
    fread(buf.data(), 1, sz, f);
    fclose(f);
    if (cuModuleLoadData(&c->mod, buf.data()) != CUDA_SUCCESS) { delete c; return nullptr; }

    auto load_fn = [&](const char* name, CUfunction& fn) -> bool {
        return cuModuleGetFunction(&fn, c->mod, name) == CUDA_SUCCESS;
    };
    bool ok = true;
    ok &= load_fn("bias_act_res_nchw", c->fn_bias_act_res_nchw);
    ok &= load_fn("bias_act_res_nchw_vec4", c->fn_bias_act_res_nchw_vec4);
    ok &= load_fn("bias_act_res_2d", c->fn_bias_act_res_2d);
    ok &= load_fn("im2col_nchw", c->fn_im2col_nchw);
    ok &= load_fn("conv2d_igemm_64x64", c->fn_igemm_64x64);
    ok &= load_fn("conv2d_igemm_128x32", c->fn_igemm_128x32);
    ok &= load_fn("winograd_filter_2x2_3x3", c->fn_wino_filter);
    ok &= load_fn("winograd_input_2x2_3x3", c->fn_wino_input);
    ok &= load_fn("winograd_output_2x2_3x3", c->fn_wino_output);
    ok &= load_fn("depthwise_conv2d_fused", c->fn_dw_conv);
    ok &= load_fn("dw_conv2d_s1_smem", c->fn_dw_conv_s1_smem);
    ok &= load_fn("dw_conv2d_9x9_s1_smem", c->fn_dw_conv_9x9_s1_smem);
    ok &= load_fn("dw_conv2d_9x9_s1_smem_2px", c->fn_dw_conv_9x9_s1_2px);
    ok &= load_fn("dw_conv2d_3x3_s1_vec4", c->fn_dw_conv_3x3_s1_vec4);
    ok &= load_fn("dw_conv2d_s1_32x8_smem", c->fn_dw_conv_32x8_smem);
    ok &= load_fn("dw_conv2d_s1_32x4_smem", c->fn_dw_conv_32x4_smem);
    ok &= load_fn("dw_conv2d_1xK_smem", c->fn_dw_conv_1xk_smem);
    ok &= load_fn("conv_transpose_2x2_s2", c->fn_conv_t2x2);
    ok &= load_fn("pixel_shuffle_2x2_bias_act", c->fn_pixel_shuffle_2x2);
    ok &= load_fn("maxpool_2x2_same", c->fn_maxpool);
    ok &= load_fn("avgpool_nchw", c->fn_avgpool);
    ok &= load_fn("gap_nchw", c->fn_gap);
    ok &= load_fn("resize_nearest_int", c->fn_resize);
    ok &= load_fn("concat_c_copy", c->fn_concat_c);
    ok &= load_fn("concat_c_copy_vec4", c->fn_concat_c_vec4);
    ok &= load_fn("add_ew", c->fn_add_ew);
    ok &= load_fn("add_ew_vec4", c->fn_add_ew_vec4);
    ok &= load_fn("mul_ch_broadcast", c->fn_mul_ch);
    ok &= load_fn("mul_ch_broadcast_vec4", c->fn_mul_ch_vec4);
    ok &= load_fn("gather_c_nchw", c->fn_gather_c);
    ok &= load_fn("gather_c_nchw_vec4", c->fn_gather_c_vec4);
    ok &= load_fn("scatter_add_c_nchw", c->fn_scatter_add_c);
    ok &= load_fn("scatter_add_c_nchw_vec4", c->fn_scatter_add_c_vec4);
    ok &= load_fn("mul_scalar", c->fn_mul_scalar);
    ok &= load_fn("act_ew", c->fn_act_ew);
    ok &= load_fn("layernorm_last", c->fn_layernorm);
    ok &= load_fn("qkv_split_scale", c->fn_qkv_split);
    ok &= load_fn("attn_merge_heads", c->fn_attn_merge);
    ok &= load_fn("softmax_rows", c->fn_softmax_rows);
    ok &= load_fn("nchw_to_btc", c->fn_nchw_to_btc);
    ok &= load_fn("btc_add_nchw_t", c->fn_btc_add_nchw_t);
    ok &= load_fn("vocab_chunk_online_softmax", c->fn_vocab_chunk);
    ok &= load_fn("uint8_hwc_to_nchw_norm", c->fn_u8_to_nchw);
    ok &= load_fn("uint8_hwc_to_nchw_norm_masked", c->fn_u8_to_nchw_masked);
    if (!ok) { delete c; return nullptr; }

    c->blas.dll = LoadLibraryA(cublas_dll_path);
    if (!c->blas.dll) { delete c; return nullptr; }
    c->blas.create = (PFN_cublasCreate_v2)GetProcAddress(c->blas.dll, "cublasCreate_v2");
    c->blas.destroy = (PFN_cublasDestroy_v2)GetProcAddress(c->blas.dll, "cublasDestroy_v2");
    c->blas.set_stream = (PFN_cublasSetStream_v2)GetProcAddress(c->blas.dll, "cublasSetStream_v2");
    c->blas.sgemm = (PFN_cublasSgemm_v2)GetProcAddress(c->blas.dll, "cublasSgemm_v2");
    c->blas.sgemm_batched = (PFN_cublasSgemmStridedBatched)GetProcAddress(c->blas.dll, "cublasSgemmStridedBatched");
    if (!c->blas.create || !c->blas.sgemm || !c->blas.sgemm_batched) { delete c; return nullptr; }
    if (c->blas.create(&c->cublas) != CUBLAS_STATUS_SUCCESS) { delete c; return nullptr; }
    c->blas.set_stream(c->cublas, (cudaStream_t)c->stream);

    ensure_arena(c, 256ULL * 1024 * 1024);
    ensure_pinned(c, 32ULL * 1024 * 1024);
    return c;
}

__declspec(dllexport) void r950m_set_graphs(void* ctx_ptr, int enable) {
    if (!ctx_ptr) return;
    ((CudaContext*)ctx_ptr)->use_cuda_graphs = (enable != 0);
}

__declspec(dllexport) void* r950m_load_model(
    void* ctx_ptr,
    const char* weights_bin_path,
    const COpDesc* ops_arr,
    int n_ops,
    int num_tensors,
    int input_tid,
    int output_tid,
    int is_rec_argmax
) {
    auto* c = (CudaContext*)ctx_ptr;
    cuCtxSetCurrent(c->ctx);
    FILE* f = fopen(weights_bin_path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    size_t sz = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> wbuf(sz);
    fread(wbuf.data(), 1, sz, f);
    fclose(f);

    auto* m = new ModelHandle();
    m->c = c;
    m->num_tensors = num_tensors;
    m->input_tid = input_tid;
    m->output_tid = output_tid;
    m->is_rec_argmax = is_rec_argmax;
    m->ops.assign(ops_arr, ops_arr + n_ops);
    m->weights_bytes = sz;
    if (cuMemAlloc(&m->d_weights, sz) != CUDA_SUCCESS) { delete m; return nullptr; }
    if (cuMemcpyHtoD(m->d_weights, wbuf.data(), sz) != CUDA_SUCCESS) { cuMemFree(m->d_weights); delete m; return nullptr; }
    c->models.push_back(m);
    return m;
}

static int execute_and_readback(
    CudaContext* c,
    ModelHandle* m,
    ExecPlan& plan,
    CUdeviceptr d_out,
    void* host_out,
    size_t out_bytes
) {
    plan.hit_count++;
    plan.last_used = ++c->graph_clock;

    if (c->use_cuda_graphs) {
        if (plan.graph_captured && plan.graph_arena_gen != c->arena_gen) {
            if (plan.graph_exec) cuGraphExecDestroy(plan.graph_exec);
            if (plan.graph) cuGraphDestroy(plan.graph);
            plan.graph_exec = nullptr;
            plan.graph = nullptr;
            plan.graph_captured = false;
            if (c->total_captured_graphs > 0) c->total_captured_graphs--;
        }
        if (plan.graph_captured) {
            cuGraphLaunch(plan.graph_exec, c->stream);
            cuMemcpyDtoHAsync(c->h_pinned, d_out, out_bytes, c->stream);
            if (cuStreamSynchronize(c->stream) != CUDA_SUCCESS) return -5;
            memcpy(host_out, c->h_pinned, out_bytes);
        } else {
            if (!dispatch_ops(m, plan)) return -4;
            cuMemcpyDtoHAsync(c->h_pinned, d_out, out_bytes, c->stream);
            if (cuStreamSynchronize(c->stream) != CUDA_SUCCESS) return -5;
            memcpy(host_out, c->h_pinned, out_bytes);
            if (plan.hit_count >= 2) {
                evict_lru_graph_if_needed(c, 16);
                if (cuStreamBeginCapture(c->stream, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS) {
                    dispatch_ops(m, plan);
                    if (cuStreamEndCapture(c->stream, &plan.graph) == CUDA_SUCCESS) {
                        if (cuGraphInstantiateWithFlags(&plan.graph_exec, plan.graph, 0) == CUDA_SUCCESS) {
                            plan.graph_captured = true;
                            plan.graph_arena_gen = c->arena_gen;
                            c->total_captured_graphs++;
                        } else {
                            cuGraphDestroy(plan.graph);
                            plan.graph = nullptr;
                        }
                    }
                }
            }
        }
    } else {
        if (!dispatch_ops(m, plan)) return -4;
        cuMemcpyDtoHAsync(c->h_pinned, d_out, out_bytes, c->stream);
        if (cuStreamSynchronize(c->stream) != CUDA_SUCCESS) return -5;
        memcpy(host_out, c->h_pinned, out_bytes);
    }
    return 0;
}

__declspec(dllexport) int r950m_run_fp32(
    void* model_ptr,
    const float* host_in,
    int B, int C, int H, int W,
    float* host_out,
    int* out_shape_4
) {
    auto* m = (ModelHandle*)model_ptr;
    CudaContext* c = m->c;
    cuCtxSetCurrent(c->ctx);

    ShapeKey sk{B, C, H, W};
    auto it = m->plans.find(sk);
    if (it == m->plans.end()) {
        ExecPlan p;
        if (!build_exec_plan(m, sk, p)) return -1;
        it = m->plans.emplace(sk, std::move(p)).first;
    }
    ExecPlan& plan = it->second;

    size_t in_bytes = (size_t)B * C * H * W * sizeof(float);
    size_t out_bytes = plan.shapes[m->output_tid].nbytes();
    if (!ensure_arena(c, plan.arena_bytes)) return -2;
    if (!ensure_pinned(c, std::max(in_bytes, out_bytes))) return -3;

    // Copy input via pinned buffer
    memcpy(c->h_pinned, host_in, in_bytes);
    CUdeviceptr d_in = c->d_arena + plan.offsets[m->input_tid];
    CUdeviceptr d_out = c->d_arena + plan.offsets[m->output_tid];
    cuMemcpyHtoDAsync(d_in, c->h_pinned, in_bytes, c->stream);

    int rc = execute_and_readback(c, m, plan, d_out, host_out, out_bytes);
    if (rc != 0) return rc;

    const auto& os = plan.shapes[m->output_tid];
    for (int k = 0; k < 4; ++k) out_shape_4[k] = (k < os.ndim) ? os.d[k] : 1;
    return 0;
}

__declspec(dllexport) int r950m_run_u8_bgr(
    void* model_ptr,
    const unsigned char* host_u8,
    int B, int H, int W,
    float* host_out,
    int* out_shape_4
) {
    auto* m = (ModelHandle*)model_ptr;
    CudaContext* c = m->c;
    cuCtxSetCurrent(c->ctx);

    ShapeKey sk{B, 3, H, W};
    auto it = m->plans.find(sk);
    if (it == m->plans.end()) {
        ExecPlan p;
        if (!build_exec_plan(m, sk, p)) return -1;
        it = m->plans.emplace(sk, std::move(p)).first;
    }
    ExecPlan& plan = it->second;

    size_t u8_bytes = (size_t)B * H * W * 3;
    size_t out_bytes = plan.shapes[m->output_tid].nbytes();
    size_t need_arena = align256(plan.arena_bytes) + align256(u8_bytes);
    if (!ensure_arena(c, need_arena)) return -2;
    if (!ensure_pinned(c, std::max(u8_bytes, out_bytes))) return -3;

    memcpy(c->h_pinned, host_u8, u8_bytes);
    CUdeviceptr d_u8 = c->d_arena + align256(plan.arena_bytes);
    CUdeviceptr d_in = c->d_arena + plan.offsets[m->input_tid];
    CUdeviceptr d_out = c->d_arena + plan.offsets[m->output_tid];
    cuMemcpyHtoDAsync(d_u8, c->h_pinned, u8_bytes, c->stream);

    int total = B * 3 * H * W;
    void* uargs[] = {&d_u8, &d_in, &B, &H, &W};
    cuLaunchKernel(c->fn_u8_to_nchw, (total + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, uargs, nullptr);

    int rc = execute_and_readback(c, m, plan, d_out, host_out, out_bytes);
    if (rc != 0) return rc;

    const auto& os = plan.shapes[m->output_tid];
    for (int k = 0; k < 4; ++k) out_shape_4[k] = (k < os.ndim) ? os.d[k] : 1;
    return 0;
}

__declspec(dllexport) int r950m_run_u8_bgr_masked(
    void* model_ptr,
    const unsigned char* host_u8,
    const int* host_rws,
    int B, int H, int W,
    float* host_out,
    int* out_shape_4
) {
    auto* m = (ModelHandle*)model_ptr;
    CudaContext* c = m->c;
    cuCtxSetCurrent(c->ctx);

    ShapeKey sk{B, 3, H, W};
    auto it = m->plans.find(sk);
    if (it == m->plans.end()) {
        ExecPlan p;
        if (!build_exec_plan(m, sk, p)) return -1;
        it = m->plans.emplace(sk, std::move(p)).first;
    }
    ExecPlan& plan = it->second;

    size_t u8_bytes = (size_t)B * H * W * 3;
    size_t rws_bytes = (size_t)B * sizeof(int);
    size_t out_bytes = plan.shapes[m->output_tid].nbytes();
    size_t need_arena = align256(plan.arena_bytes) + align256(u8_bytes) + align256(rws_bytes);
    if (!ensure_arena(c, need_arena)) return -2;
    size_t staging_in = align256(u8_bytes) + align256(rws_bytes);
    if (!ensure_pinned(c, std::max(staging_in, out_bytes))) return -3;

    memcpy(c->h_pinned, host_u8, u8_bytes);
    memcpy((char*)c->h_pinned + align256(u8_bytes), host_rws, rws_bytes);
    CUdeviceptr d_u8 = c->d_arena + align256(plan.arena_bytes);
    CUdeviceptr d_rws = d_u8 + align256(u8_bytes);
    CUdeviceptr d_in = c->d_arena + plan.offsets[m->input_tid];
    CUdeviceptr d_out = c->d_arena + plan.offsets[m->output_tid];
    cuMemcpyHtoDAsync(d_u8, c->h_pinned, u8_bytes, c->stream);
    cuMemcpyHtoDAsync(d_rws, (char*)c->h_pinned + align256(u8_bytes), rws_bytes, c->stream);

    int total = B * 3 * H * W;
    void* uargs[] = {&d_u8, &d_rws, &d_in, &B, &H, &W};
    cuLaunchKernel(c->fn_u8_to_nchw_masked, (total + 255) / 256, 1, 1, 256, 1, 1, 0, c->stream, uargs, nullptr);

    int rc = execute_and_readback(c, m, plan, d_out, host_out, out_bytes);
    if (rc != 0) return rc;

    const auto& os = plan.shapes[m->output_tid];
    for (int k = 0; k < 4; ++k) out_shape_4[k] = (k < os.ndim) ? os.d[k] : 1;
    return 0;
}

__declspec(dllexport) int r950m_profile_fp32(
    void* model_ptr,
    const float* host_in,
    int B, int C, int H, int W,
    float* op_times_ms_out,
    size_t* arena_bytes_out
) {
    auto* m = (ModelHandle*)model_ptr;
    CudaContext* c = m->c;
    cuCtxSetCurrent(c->ctx);
    ShapeKey sk{B, C, H, W};
    auto it = m->plans.find(sk);
    if (it == m->plans.end()) {
        ExecPlan p;
        if (!build_exec_plan(m, sk, p)) return -1;
        it = m->plans.emplace(sk, std::move(p)).first;
    }
    ExecPlan& plan = it->second;
    if (arena_bytes_out) *arena_bytes_out = plan.arena_bytes;
    size_t in_bytes = (size_t)B * C * H * W * sizeof(float);
    if (!ensure_arena(c, plan.arena_bytes)) return -2;
    if (!ensure_pinned(c, in_bytes)) return -3;
    memcpy(c->h_pinned, host_in, in_bytes);
    cuMemcpyHtoDAsync(c->d_arena + plan.offsets[m->input_tid], c->h_pinned, in_bytes, c->stream);
    // Warmup once
    if (!dispatch_ops(m, plan, nullptr)) return -4;
    cuStreamSynchronize(c->stream);
    if (!dispatch_ops(m, plan, op_times_ms_out)) return -4;
    return 0;
}

__declspec(dllexport) void r950m_free_model(void* model_ptr) {
    if (!model_ptr) return;
    auto* m = (ModelHandle*)model_ptr;
    cuCtxSetCurrent(m->c->ctx);
    for (auto& kv : m->plans) {
        if (kv.second.graph_captured && m->c->total_captured_graphs > 0) {
            m->c->total_captured_graphs--;
        }
        if (kv.second.graph_exec) cuGraphExecDestroy(kv.second.graph_exec);
        if (kv.second.graph) cuGraphDestroy(kv.second.graph);
    }
    auto& mods = m->c->models;
    mods.erase(std::remove(mods.begin(), mods.end(), m), mods.end());
    if (m->d_weights) cuMemFree(m->d_weights);
    delete m;
}

__declspec(dllexport) void r950m_destroy(void* ctx_ptr) {
    if (!ctx_ptr) return;
    auto* c = (CudaContext*)ctx_ptr;
    cuCtxSetCurrent(c->ctx);
    if (c->cublas) c->blas.destroy(c->cublas);
    if (c->d_arena) cuMemFree(c->d_arena);
    if (c->h_pinned) cuMemFreeHost(c->h_pinned);
    if (c->mod) cuModuleUnload(c->mod);
    if (c->stream) cuStreamDestroy(c->stream);
    if (c->ctx) cuCtxDestroy(c->ctx);
    if (c->blas.dll) FreeLibrary(c->blas.dll);
    delete c;
}

}
