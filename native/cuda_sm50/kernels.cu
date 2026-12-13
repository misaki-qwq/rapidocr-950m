// Maxwell sm_50 CUDA kernel library for RapidOCR-950M (PP-OCRv6_det_medium, PP-OCRv6_rec_medium, PP-OCRv5 cls_server).
// Compiled via NVRTC (--gpu-architecture=compute_50) + ptxas (-arch=sm_50 -O3 -v) to native Maxwell SASS cubin.

extern "C" {

// Activation codes:
// 0=NONE, 1=RELU, 2=GELU, 3=SILU, 4=HARDSWISH, 5=SIGMOID, 6=HARDSIGMOID
__device__ __forceinline__ float apply_act(float v, int act) {
    if (act == 0) return v;
    if (act == 1) return v > 0.0f ? v : 0.0f;
    if (act == 2) return 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    if (act == 3) return v / (1.0f + expf(-v));
    if (act == 4) {
        float hs = fminf(fmaxf(v * 0.16666667f + 0.5f, 0.0f), 1.0f);
        return v * hs;
    }
    if (act == 5) return 1.0f / (1.0f + expf(-v));
    if (act == 6) return fminf(fmaxf(v * 0.16666667f + 0.5f, 0.0f), 1.0f);
    return v;
}

// 1. Fused Bias + Act + Residual for NCHW [B, C, HW]
__global__ void bias_act_res_nchw(
    float* __restrict__ y,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    int B, int C, int HW, int act, int has_bias, int has_res
) {
    int total = B * C * HW;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = (idx / HW) % C;
    float v = y[idx];
    if (has_bias) v += __ldg(&bias[c]);
    v = apply_act(v, act);
    if (has_res) v += __ldg(&res[idx]);
    y[idx] = v;
}

// 1b. Vectorized float4 Bias + Act + Residual for NCHW [B, C, HW] when HW % 4 == 0
__global__ void bias_act_res_nchw_vec4(
    float4* __restrict__ y,
    const float* __restrict__ bias,
    const float4* __restrict__ res,
    int B, int C, int HW4, int act, int has_bias, int has_res
) {
    int total = B * C * HW4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = (idx / HW4) % C;
    float4 v = y[idx];
    if (has_bias) {
        float b = __ldg(&bias[c]);
        v.x += b; v.y += b; v.z += b; v.w += b;
    }
    v.x = apply_act(v.x, act);
    v.y = apply_act(v.y, act);
    v.z = apply_act(v.z, act);
    v.w = apply_act(v.w, act);
    if (has_res) {
        float4 r = __ldg(&res[idx]);
        v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
    }
    y[idx] = v;
}

// 2. Fused Bias + Act + Residual for 2D [M, N]
__global__ void bias_act_res_2d(
    float* __restrict__ y,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    int M, int N, int act, int has_bias, int has_res
) {
    int total = M * N;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int col = idx % N;
    float v = y[idx];
    if (has_bias) v += __ldg(&bias[col]);
    v = apply_act(v, act);
    if (has_res) v += __ldg(&res[idx]);
    y[idx] = v;
}

// 3. Row-tiled im2col for general NCHW convolution -> col[Cin*Kh*Kw, tile_h*Wo] for single batch item b
__global__ void im2col_nchw(
    const float* __restrict__ x_b,
    float* __restrict__ col,
    int Cin, int H, int W, int Kh, int Kw, int Sh, int Sw, int Ph, int Pw, int Ho, int Wo,
    int h_start, int tile_h
) {
    int HW_tile = tile_h * Wo;
    int total = Cin * Kh * Kw * HW_tile;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int out_pos = idx % HW_tile;
    int k_idx = idx / HW_tile;
    int wo = out_pos % Wo;
    int ho = h_start + (out_pos / Wo);
    int kw = k_idx % Kw;
    int tmp = k_idx / Kw;
    int kh = tmp % Kh;
    int c = tmp / Kh;
    int hi = ho * Sh - Ph + kh;
    int wi = wo * Sw - Pw + kw;
    float v = (hi >= 0 && hi < H && wi >= 0 && wi < W) ? __ldg(&x_b[(c * H + hi) * W + wi]) : 0.0f;
    col[idx] = v;
}

// 3b. Maxwell sm_50 Direct Implicit-GEMM Conv2d (BM=64 pixels, BN=64 channels, BK=8, 4x4 reg tile)
// Zero im2col DDR3 traffic + fused Bias + Act + Residual epilogue!
__global__ void conv2d_igemm_64x64(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ y,
    int Cin, int Cout, int H, int W, int Ho, int Wo,
    int Kh, int Kw, int Sh, int Sw, int Ph, int Pw,
    int act, int has_bias, int has_res
) {
    __shared__ int s_hbase[64];
    __shared__ int s_wbase[64];
    __shared__ float As[8][65];
    __shared__ float Bs[8][65];

    int b = blockIdx.z;
    int m0 = blockIdx.x * 64;
    int n0 = blockIdx.y * 64;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int HW = H * W;
    int HW_out = Ho * Wo;
    int K = Cin * Kh * Kw;

    if (tid < 64) {
        int p = m0 + tid;
        if (p < HW_out) {
            int ho = p / Wo;
            int wo = p - ho * Wo;
            s_hbase[tid] = ho * Sh - Ph;
            s_wbase[tid] = wo * Sw - Pw;
        } else {
            s_hbase[tid] = -99999;
            s_wbase[tid] = -99999;
        }
    }
    __syncthreads();

    const float* x_b = x + (size_t)b * Cin * HW;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    int a_m = tid & 63;
    int a_k0 = tid >> 6; // 0..3
    int b_k = tid & 7;
    int b_n0 = tid >> 3; // 0..31

    int d_kw = 8 % Kw;
    int d_kh = (8 / Kw) % Kh;
    int d_ci = 8 / (Kh * Kw);
    int kw_u[2], kh_u[2], ci_u[2];
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        int k_init = a_k0 + (u << 2);
        kw_u[u] = k_init % Kw;
        int tmp = k_init / Kw;
        kh_u[u] = tmp % Kh;
        ci_u[u] = tmp / Kh;
    }

    for (int k0 = 0; k0 < K; k0 += 8) {
        // Load As[8][64] (2 elements per thread, zero integer division in loop!)
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            int kk = a_k0 + (u << 2);
            int k = k0 + kk;
            float val = 0.0f;
            if (k < K && m0 + a_m < HW_out) {
                int hi = s_hbase[a_m] + kh_u[u];
                int wi = s_wbase[a_m] + kw_u[u];
                if (hi >= 0 && hi < H && wi >= 0 && wi < W) {
                    val = __ldg(&x_b[((size_t)ci_u[u] * H + hi) * W + wi]);
                }
            }
            As[kk][a_m] = val;
            kw_u[u] += d_kw;
            if (kw_u[u] >= Kw) { kw_u[u] -= Kw; kh_u[u]++; }
            kh_u[u] += d_kh;
            if (kh_u[u] >= Kh) { kh_u[u] -= Kh; ci_u[u]++; }
            ci_u[u] += d_ci;
        }
        // Load Bs[8][64] coalesced along K (2 elements per thread)
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            int n_loc = b_n0 + (u << 5);
            int n = n0 + n_loc;
            int k = k0 + b_k;
            Bs[b_k][n_loc] = (n < Cout && k < K) ? __ldg(&w[(size_t)n * K + k]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            float a0 = As[kk][tx];
            float a1 = As[kk][tx + 16];
            float a2 = As[kk][tx + 32];
            float a3 = As[kk][tx + 48];
            float b0 = Bs[kk][ty];
            float b1 = Bs[kk][ty + 16];
            float b2 = Bs[kk][ty + 32];
            float b3 = Bs[kk][ty + 48];
            acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a1, b0, acc[0][1]); acc[0][2] = fmaf(a2, b0, acc[0][2]); acc[0][3] = fmaf(a3, b0, acc[0][3]);
            acc[1][0] = fmaf(a0, b1, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]); acc[1][2] = fmaf(a2, b1, acc[1][2]); acc[1][3] = fmaf(a3, b1, acc[1][3]);
            acc[2][0] = fmaf(a0, b2, acc[2][0]); acc[2][1] = fmaf(a1, b2, acc[2][1]); acc[2][2] = fmaf(a2, b2, acc[2][2]); acc[2][3] = fmaf(a3, b2, acc[2][3]);
            acc[3][0] = fmaf(a0, b3, acc[3][0]); acc[3][1] = fmaf(a1, b3, acc[3][1]); acc[3][2] = fmaf(a2, b3, acc[3][2]); acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int in_ = 0; in_ < 4; ++in_) {
        int n = n0 + ty + (in_ << 4);
        if (n >= Cout) continue;
        float bv = has_bias ? __ldg(&bias[n]) : 0.0f;
        size_t row_off = ((size_t)b * Cout + n) * HW_out;
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            int m = m0 + tx + (im << 4);
            if (m >= HW_out) continue;
            float v = apply_act(acc[in_][im] + bv, act);
            if (has_res) v += __ldg(&res[row_off + m]);
            y[row_off + m] = v;
        }
    }
}

// 3c. Maxwell sm_50 Direct Implicit-GEMM Conv2d for Cout <= 32 (BM=128 pixels, BN=32 channels, BK=8, block 32x8)
__global__ void conv2d_igemm_128x32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ y,
    int Cin, int Cout, int H, int W, int Ho, int Wo,
    int Kh, int Kw, int Sh, int Sw, int Ph, int Pw,
    int act, int has_bias, int has_res
) {
    __shared__ int s_hbase[128];
    __shared__ int s_wbase[128];
    __shared__ float As[8][129];
    __shared__ float Bs[8][33];

    int b = blockIdx.z;
    int m0 = blockIdx.x * 128;
    int n0 = blockIdx.y * 32;
    int tx = threadIdx.x; // 0..31
    int ty = threadIdx.y; // 0..7
    int tid = ty * 32 + tx;
    int HW = H * W;
    int HW_out = Ho * Wo;
    int K = Cin * Kh * Kw;

    if (tid < 128) {
        int p = m0 + tid;
        if (p < HW_out) {
            int ho = p / Wo;
            int wo = p - ho * Wo;
            s_hbase[tid] = ho * Sh - Ph;
            s_wbase[tid] = wo * Sw - Pw;
        } else {
            s_hbase[tid] = -99999;
            s_wbase[tid] = -99999;
        }
    }
    __syncthreads();

    const float* x_b = x + (size_t)b * Cin * HW;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    int a_m = tid & 127;
    int a_k0 = tid >> 7; // 0..1
    int b_k = tid & 7;
    int b_n = tid >> 3; // 0..31

    int d_kw = 8 % Kw;
    int d_kh = (8 / Kw) % Kh;
    int d_ci = 8 / (Kh * Kw);
    int kw_u[4], kh_u[4], ci_u[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int k_init = a_k0 + (u << 1);
        kw_u[u] = k_init % Kw;
        int tmp = k_init / Kw;
        kh_u[u] = tmp % Kh;
        ci_u[u] = tmp / Kh;
    }

    for (int k0 = 0; k0 < K; k0 += 8) {
        // Load As[8][128] (4 elements per thread, zero integer division in loop!)
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int kk = a_k0 + (u << 1);
            int k = k0 + kk;
            float val = 0.0f;
            if (k < K && m0 + a_m < HW_out) {
                int hi = s_hbase[a_m] + kh_u[u];
                int wi = s_wbase[a_m] + kw_u[u];
                if (hi >= 0 && hi < H && wi >= 0 && wi < W) {
                    val = __ldg(&x_b[((size_t)ci_u[u] * H + hi) * W + wi]);
                }
            }
            As[kk][a_m] = val;
            kw_u[u] += d_kw;
            if (kw_u[u] >= Kw) { kw_u[u] -= Kw; kh_u[u]++; }
            kh_u[u] += d_kh;
            if (kh_u[u] >= Kh) { kh_u[u] -= Kh; ci_u[u]++; }
            ci_u[u] += d_ci;
        }
        // Load Bs[8][32] (1 element per thread, coalesced along K)
        {
            int n = n0 + b_n;
            int k = k0 + b_k;
            Bs[b_k][b_n] = (n < Cout && k < K) ? __ldg(&w[(size_t)n * K + k]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            float a0 = As[kk][tx];
            float a1 = As[kk][tx + 32];
            float a2 = As[kk][tx + 64];
            float a3 = As[kk][tx + 96];
            float b0 = Bs[kk][ty];
            float b1 = Bs[kk][ty + 8];
            float b2 = Bs[kk][ty + 16];
            float b3 = Bs[kk][ty + 24];
            acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a1, b0, acc[0][1]); acc[0][2] = fmaf(a2, b0, acc[0][2]); acc[0][3] = fmaf(a3, b0, acc[0][3]);
            acc[1][0] = fmaf(a0, b1, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]); acc[1][2] = fmaf(a2, b1, acc[1][2]); acc[1][3] = fmaf(a3, b1, acc[1][3]);
            acc[2][0] = fmaf(a0, b2, acc[2][0]); acc[2][1] = fmaf(a1, b2, acc[2][1]); acc[2][2] = fmaf(a2, b2, acc[2][2]); acc[2][3] = fmaf(a3, b2, acc[2][3]);
            acc[3][0] = fmaf(a0, b3, acc[3][0]); acc[3][1] = fmaf(a1, b3, acc[3][1]); acc[3][2] = fmaf(a2, b3, acc[3][2]); acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int in_ = 0; in_ < 4; ++in_) {
        int n = n0 + ty + (in_ << 3);
        if (n >= Cout) continue;
        float bv = has_bias ? __ldg(&bias[n]) : 0.0f;
        size_t row_off = ((size_t)b * Cout + n) * HW_out;
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            int m = m0 + tx + (im << 5);
            if (m >= HW_out) continue;
            float v = apply_act(acc[in_][im] + bv, act);
            if (has_res) v += __ldg(&res[row_off + m]);
            y[row_off + m] = v;
        }
    }
}

// 3d. Winograd F(2x2, 3x3) Filter Transform: W[Cout, Cin, 3, 3] -> U[16, Cout, Cin]
__global__ void winograd_filter_2x2_3x3(const float* __restrict__ w, float* __restrict__ U, int Cout, int Cin) {
    int total = Cout * Cin;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int ci = idx % Cin;
    int co = idx / Cin;
    const float* g = w + (size_t)idx * 9;
    float g00 = g[0], g01 = g[1], g02 = g[2];
    float g10 = g[3], g11 = g[4], g12 = g[5];
    float g20 = g[6], g21 = g[7], g22 = g[8];

    float t[4][3];
    t[0][0] = g00; t[0][1] = g01; t[0][2] = g02;
    t[1][0] = 0.5f * (g00 + g10 + g20); t[1][1] = 0.5f * (g01 + g11 + g21); t[1][2] = 0.5f * (g02 + g12 + g22);
    t[2][0] = 0.5f * (g00 - g10 + g20); t[2][1] = 0.5f * (g01 - g11 + g21); t[2][2] = 0.5f * (g02 - g12 + g22);
    t[3][0] = g20; t[3][1] = g21; t[3][2] = g22;

    size_t stride = (size_t)Cout * Cin;
    size_t base = (size_t)co * Cin + ci;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        U[(i * 4 + 0) * stride + base] = t[i][0];
        U[(i * 4 + 1) * stride + base] = 0.5f * (t[i][0] + t[i][1] + t[i][2]);
        U[(i * 4 + 2) * stride + base] = 0.5f * (t[i][0] - t[i][1] + t[i][2]);
        U[(i * 4 + 3) * stride + base] = t[i][2];
    }
}

// 3e. Winograd F(2x2, 3x3) Input Transform: X_b[Cin, H, W] rows [ty0..ty0+tile_ty) -> V[16, Cin, P_tile]
__global__ void winograd_input_2x2_3x3(
    const float* __restrict__ x_b,
    float* __restrict__ V,
    int Cin, int H, int W, int ty0, int tile_ty, int tw
) {
    int P = tile_ty * tw;
    int total = Cin * P;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int p = idx % P;
    int ci = idx / P;
    int lty = p / tw;
    int tx = p - lty * tw;
    int h0 = (ty0 + lty) * 2 - 1;
    int w0 = tx * 2 - 1;
    const float* xc = x_b + (size_t)ci * H * W;

    float d[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int hi = h0 + r;
        bool rok = (hi >= 0 && hi < H);
        const float* xr = xc + (size_t)hi * W;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int wi = w0 + c;
            d[r][c] = (rok && wi >= 0 && wi < W) ? __ldg(&xr[wi]) : 0.0f;
        }
    }

    float t[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        t[0][j] = d[0][j] - d[2][j];
        t[1][j] = d[1][j] + d[2][j];
        t[2][j] = d[2][j] - d[1][j];
        t[3][j] = d[1][j] - d[3][j];
    }

    size_t stride = (size_t)Cin * P;
    size_t base = (size_t)ci * P + p;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        V[(i * 4 + 0) * stride + base] = t[i][0] - t[i][2];
        V[(i * 4 + 1) * stride + base] = t[i][1] + t[i][2];
        V[(i * 4 + 2) * stride + base] = t[i][2] - t[i][1];
        V[(i * 4 + 3) * stride + base] = t[i][1] - t[i][3];
    }
}

// 3f. Winograd F(2x2, 3x3) Output Transform + Fused Bias + Act + Residual: M[16, Cout, P_tile] -> Y_b[Cout, H, W]
__global__ void winograd_output_2x2_3x3(
    const float* __restrict__ M,
    const float* __restrict__ bias,
    const float* __restrict__ res_b,
    float* __restrict__ y_b,
    int Cout, int H, int W, int ty0, int tile_ty, int tw,
    int act, int has_bias, int has_res
) {
    int P = tile_ty * tw;
    int total = Cout * P;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int p = idx % P;
    int co = idx / P;
    int lty = p / tw;
    int tx = p - lty * tw;
    int ho = (ty0 + lty) * 2;
    int wo = tx * 2;

    size_t stride = (size_t)Cout * P;
    size_t base = (size_t)co * P + p;
    float m[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            m[i][j] = __ldg(&M[(i * 4 + j) * stride + base]);

    float t[2][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        t[0][j] = m[0][j] + m[1][j] + m[2][j];
        t[1][j] = m[1][j] - m[2][j] - m[3][j];
    }

    float yv[2][2];
    yv[0][0] = t[0][0] + t[0][1] + t[0][2];
    yv[0][1] = t[0][1] - t[0][2] - t[0][3];
    yv[1][0] = t[1][0] + t[1][1] + t[1][2];
    yv[1][1] = t[1][1] - t[1][2] - t[1][3];

    float bv = has_bias ? __ldg(&bias[co]) : 0.0f;
    size_t ch_off = (size_t)co * H * W;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int hi = ho + r;
        if (hi < H) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                int wi = wo + c;
                if (wi < W) {
                    size_t oi = ch_off + (size_t)hi * W + wi;
                    float v = apply_act(yv[r][c] + bv, act);
                    if (has_res) v += __ldg(&res_b[oi]);
                    y_b[oi] = v;
                }
            }
        }
    }
}

// 4. Depthwise Conv2d + fused Bias + Act + Residual (supports 3x3, 5x5, 1x7, 9x9, any stride/pad)
__global__ void depthwise_conv2d_fused(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ y,
    int B, int C, int H, int W, int Ho, int Wo,
    int Kh, int Kw, int Sh, int Sw, int Ph, int Pw,
    int act, int has_bias, int has_res
) {
    int total = B * C * Ho * Wo;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int wo = idx % Wo;
    int t1 = idx / Wo;
    int ho = t1 % Ho;
    int t2 = t1 / Ho;
    int c = t2 % C;
    int b = t2 / C;

    const float* x_bc = x + (b * C + c) * H * W;
    const float* w_c = w + c * Kh * Kw;
    float acc = has_bias ? __ldg(&bias[c]) : 0.0f;
    int h_base = ho * Sh - Ph;
    int w_base = wo * Sw - Pw;

    for (int kh = 0; kh < Kh; ++kh) {
        int hi = h_base + kh;
        if (hi < 0 || hi >= H) continue;
        const float* x_row = x_bc + hi * W;
        const float* w_row = w_c + kh * Kw;
        for (int kw = 0; kw < Kw; ++kw) {
            int wi = w_base + kw;
            if (wi >= 0 && wi < W) {
                acc = fmaf(__ldg(&x_row[wi]), __ldg(&w_row[kw]), acc);
            }
        }
    }
    acc = apply_act(acc, act);
    if (has_res) acc += __ldg(&res[idx]);
    y[idx] = acc;
}

// 4b. Shared-Memory Halo-Tiled Depthwise Conv2d (stride=1, 3<=Kh,Kw<=9, Ph<=4, Pw<=4)
// Loads 24x24 input tile + Kh*Kw weights into SMEM once per 16x16 output block -> 0 global reads in inner loop!
__global__ void dw_conv2d_s1_smem(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ y,
    int C, int H, int W, int Kh, int Kw, int Ph, int Pw,
    int act, int has_bias, int has_res
) {
    __shared__ float smem[24 * 24];
    __shared__ float sw[81];

    int bc = blockIdx.z;
    int c = bc % C;
    int tid = threadIdx.y * 16 + threadIdx.x;
    int kw_tot = Kh * Kw;
    if (tid < kw_tot) {
        sw[tid] = __ldg(&w[c * kw_tot + tid]);
    }

    int tile_w = 16 + Kw - 1;
    int tile_h = 16 + Kh - 1;
    int tile_sz = tile_h * tile_w;
    int ox0 = blockIdx.x * 16 - Pw;
    int oy0 = blockIdx.y * 16 - Ph;
    const float* x_bc = x + (size_t)bc * H * W;

    for (int p = tid; p < tile_sz; p += 256) {
        int ly = p / tile_w;
        int lx = p - ly * tile_w;
        int iy = oy0 + ly;
        int ix = ox0 + lx;
        smem[p] = (iy >= 0 && iy < H && ix >= 0 && ix < W) ? __ldg(&x_bc[iy * W + ix]) : 0.0f;
    }
    __syncthreads();

    int wo = blockIdx.x * 16 + threadIdx.x;
    int ho = blockIdx.y * 16 + threadIdx.y;
    if (wo < W && ho < H) {
        float acc = has_bias ? __ldg(&bias[c]) : 0.0f;
        const float* sp = smem + threadIdx.y * tile_w + threadIdx.x;
        int wi = 0;
        for (int kh = 0; kh < Kh; ++kh) {
            const float* srow = sp + kh * tile_w;
            for (int kw = 0; kw < Kw; ++kw) {
                acc = fmaf(srow[kw], sw[wi++], acc);
            }
        }
        size_t out_idx = ((size_t)bc * H + ho) * W + wo;
        acc = apply_act(acc, act);
        if (has_res) acc += __ldg(&res[out_idx]);
        y[out_idx] = acc;
    }
}

// 4d. Specialized Fully-Unrolled 9x9 Stride-1 Shared-Memory Depthwise Conv2d (tile_w=24 compile-time const)
__global__ void dw_conv2d_9x9_s1_smem(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ y,
    int C, int H, int W,
    int act, int has_bias, int has_res
) {
    __shared__ float smem[24 * 24];
    __shared__ float sw[81];

    int bc = blockIdx.z;
    int c = bc % C;
    int tid = threadIdx.y * 16 + threadIdx.x;
    if (tid < 81) sw[tid] = __ldg(&w[c * 81 + tid]);

    int ox0 = blockIdx.x * 16 - 4;
    int oy0 = blockIdx.y * 16 - 4;
    const float* x_bc = x + (size_t)bc * H * W;

    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        int p = tid + u * 256;
        if (p < 576) {
            int ly = p / 24;
            int lx = p - ly * 24;
            int iy = oy0 + ly;
            int ix = ox0 + lx;
            smem[p] = (iy >= 0 && iy < H && ix >= 0 && ix < W) ? __ldg(&x_bc[iy * W + ix]) : 0.0f;
        }
    }
    __syncthreads();

    int wo = blockIdx.x * 16 + threadIdx.x;
    int ho = blockIdx.y * 16 + threadIdx.y;
    if (wo < W && ho < H) {
        float acc = has_bias ? __ldg(&bias[c]) : 0.0f;
        const float* sp = smem + threadIdx.y * 24 + threadIdx.x;
        #pragma unroll
        for (int kh = 0; kh < 9; ++kh) {
            const float* srow = sp + kh * 24;
            const float* wrow = sw + kh * 9;
            acc = fmaf(srow[0], wrow[0], acc);
            acc = fmaf(srow[1], wrow[1], acc);
            acc = fmaf(srow[2], wrow[2], acc);
            acc = fmaf(srow[3], wrow[3], acc);
            acc = fmaf(srow[4], wrow[4], acc);
            acc = fmaf(srow[5], wrow[5], acc);
            acc = fmaf(srow[6], wrow[6], acc);
            acc = fmaf(srow[7], wrow[7], acc);
            acc = fmaf(srow[8], wrow[8], acc);
        }
        size_t out_idx = ((size_t)bc * H + ho) * W + wo;
        acc = apply_act(acc, act);
        if (has_res) acc += __ldg(&res[out_idx]);
        y[out_idx] = acc;
    }
}

// 4d2. Wide-tile Shared-Memory Depthwise Conv2d for flat Rec tensors (H<=11, W>=16, block 32x8, Kh,Kw<=7)
__global__ void dw_conv2d_s1_32x8_smem(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ y,
    int C, int H, int W, int Kh, int Kw, int Ph, int Pw,
    int act, int has_bias, int has_res
) {
    __shared__ float smem[14 * 38];
    __shared__ float sw[49];

    int bc = blockIdx.z;
    int c = bc % C;
    int tid = threadIdx.y * 32 + threadIdx.x;
    int kw_tot = Kh * Kw;
    if (tid < kw_tot) sw[tid] = __ldg(&w[c * kw_tot + tid]);

    int tile_w = 32 + Kw - 1;
    int tile_h = 8 + Kh - 1;
    int tile_sz = tile_h * tile_w;
    int ox0 = blockIdx.x * 32 - Pw;
    int oy0 = blockIdx.y * 8 - Ph;
    const float* x_bc = x + (size_t)bc * H * W;

    for (int p = tid; p < tile_sz; p += 256) {
        int ly = p / tile_w;
        int lx = p - ly * tile_w;
        int iy = oy0 + ly;
        int ix = ox0 + lx;
        smem[p] = (iy >= 0 && iy < H && ix >= 0 && ix < W) ? __ldg(&x_bc[iy * W + ix]) : 0.0f;
    }
    __syncthreads();

    int wo = blockIdx.x * 32 + threadIdx.x;
    int ho = blockIdx.y * 8 + threadIdx.y;
    if (wo < W && ho < H) {
        float acc = has_bias ? __ldg(&bias[c]) : 0.0f;
        const float* sp = smem + threadIdx.y * tile_w + threadIdx.x;
        int wi = 0;
        for (int kh = 0; kh < Kh; ++kh) {
            const float* srow = sp + kh * tile_w;
            for (int kw = 0; kw < Kw; ++kw) {
                acc = fmaf(srow[kw], sw[wi++], acc);
            }
        }
        size_t out_idx = ((size_t)bc * H + ho) * W + wo;
        acc = apply_act(acc, act);
        if (has_res) acc += __ldg(&res[out_idx]);
        y[out_idx] = acc;
    }
}

// 4d3. Ultra-flat Shared-Memory Depthwise Conv2d for Rec Stage-4 tensors (H<=4, W>=16, block 32x4, Kh,Kw<=7)
__global__ void dw_conv2d_s1_32x4_smem(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ y,
    int C, int H, int W, int Kh, int Kw, int Ph, int Pw,
    int act, int has_bias, int has_res
) {
    __shared__ float smem[10 * 38];
    __shared__ float sw[49];

    int bc = blockIdx.z;
    int c = bc % C;
    int tid = threadIdx.y * 32 + threadIdx.x;
    int kw_tot = Kh * Kw;
    if (tid < kw_tot) sw[tid] = __ldg(&w[c * kw_tot + tid]);

    int tile_w = 32 + Kw - 1;
    int tile_h = 4 + Kh - 1;
    int tile_sz = tile_h * tile_w;
    int ox0 = blockIdx.x * 32 - Pw;
    int oy0 = blockIdx.y * 4 - Ph;
    const float* x_bc = x + (size_t)bc * H * W;

    for (int p = tid; p < tile_sz; p += 128) {
        int ly = p / tile_w;
        int lx = p - ly * tile_w;
        int iy = oy0 + ly;
        int ix = ox0 + lx;
        smem[p] = (iy >= 0 && iy < H && ix >= 0 && ix < W) ? __ldg(&x_bc[iy * W + ix]) : 0.0f;
    }
    __syncthreads();

    int wo = blockIdx.x * 32 + threadIdx.x;
    int ho = blockIdx.y * 4 + threadIdx.y;
    if (wo < W && ho < H) {
        float acc = has_bias ? __ldg(&bias[c]) : 0.0f;
        const float* sp = smem + threadIdx.y * tile_w + threadIdx.x;
        int wi = 0;
        for (int kh = 0; kh < Kh; ++kh) {
            const float* srow = sp + kh * tile_w;
            for (int kw = 0; kw < Kw; ++kw) {
                acc = fmaf(srow[kw], sw[wi++], acc);
            }
        }
        size_t out_idx = ((size_t)bc * H + ho) * W + wo;
        acc = apply_act(acc, act);
        if (has_res) acc += __ldg(&res[out_idx]);
        y[out_idx] = acc;
    }
}

// 4e. Vectorized float4 Register-Unrolled 3x3 Stride-1 Pad-1 Depthwise Conv2d (ZERO SMEM, ZERO barriers!)
// Processes 4 horizontal pixels per thread with 128-bit LDG/STG -> saturates 29.7 GB/s DDR3 on Rec & Det!
__global__ void dw_conv2d_3x3_s1_vec4(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ y,
    int B, int C, int H, int W, int act, int has_bias, int has_res
) {
    int W4 = W >> 2;
    int total = B * C * H * W4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int w4 = idx % W4;
    int t1 = idx / W4;
    int ho = t1 % H;
    int bc = t1 / H;
    int c = bc % C;
    int x0 = w4 << 2;

    const float* wc = w + c * 9;
    float k00 = __ldg(&wc[0]), k01 = __ldg(&wc[1]), k02 = __ldg(&wc[2]);
    float k10 = __ldg(&wc[3]), k11 = __ldg(&wc[4]), k12 = __ldg(&wc[5]);
    float k20 = __ldg(&wc[6]), k21 = __ldg(&wc[7]), k22 = __ldg(&wc[8]);

    float bv = has_bias ? __ldg(&bias[c]) : 0.0f;
    float a0 = bv, a1 = bv, a2 = bv, a3 = bv;
    const float* x_bc = x + (size_t)bc * H * W;

    if (ho > 0) {
        const float* r = x_bc + (size_t)(ho - 1) * W;
        float4 m = __ldg(((const float4*)r) + w4);
        float l = (x0 > 0) ? __ldg(&r[x0 - 1]) : 0.0f;
        float rt = (x0 + 4 < W) ? __ldg(&r[x0 + 4]) : 0.0f;
        a0 = fmaf(l, k00, fmaf(m.x, k01, fmaf(m.y, k02, a0)));
        a1 = fmaf(m.x, k00, fmaf(m.y, k01, fmaf(m.z, k02, a1)));
        a2 = fmaf(m.y, k00, fmaf(m.z, k01, fmaf(m.w, k02, a2)));
        a3 = fmaf(m.z, k00, fmaf(m.w, k01, fmaf(rt, k02, a3)));
    }
    {
        const float* r = x_bc + (size_t)ho * W;
        float4 m = __ldg(((const float4*)r) + w4);
        float l = (x0 > 0) ? __ldg(&r[x0 - 1]) : 0.0f;
        float rt = (x0 + 4 < W) ? __ldg(&r[x0 + 4]) : 0.0f;
        a0 = fmaf(l, k10, fmaf(m.x, k11, fmaf(m.y, k12, a0)));
        a1 = fmaf(m.x, k10, fmaf(m.y, k11, fmaf(m.z, k12, a1)));
        a2 = fmaf(m.y, k10, fmaf(m.z, k11, fmaf(m.w, k12, a2)));
        a3 = fmaf(m.z, k10, fmaf(m.w, k11, fmaf(rt, k12, a3)));
    }
    if (ho + 1 < H) {
        const float* r = x_bc + (size_t)(ho + 1) * W;
        float4 m = __ldg(((const float4*)r) + w4);
        float l = (x0 > 0) ? __ldg(&r[x0 - 1]) : 0.0f;
        float rt = (x0 + 4 < W) ? __ldg(&r[x0 + 4]) : 0.0f;
        a0 = fmaf(l, k20, fmaf(m.x, k21, fmaf(m.y, k22, a0)));
        a1 = fmaf(m.x, k20, fmaf(m.y, k21, fmaf(m.z, k22, a1)));
        a2 = fmaf(m.y, k20, fmaf(m.z, k21, fmaf(m.w, k22, a2)));
        a3 = fmaf(m.z, k20, fmaf(m.w, k21, fmaf(rt, k22, a3)));
    }

    a0 = apply_act(a0, act);
    a1 = apply_act(a1, act);
    a2 = apply_act(a2, act);
    a3 = apply_act(a3, act);
    if (has_res) {
        float4 rv = __ldg(((const float4*)res) + idx);
        a0 += rv.x; a1 += rv.y; a2 += rv.z; a3 += rv.w;
    }
    ((float4*)y)[idx] = make_float4(a0, a1, a2, a3);
}

// 4f. 2-row-per-thread Register-Blocked 9x9 Stride-1 SMEM Depthwise Conv2d (16x32 output tile, cuts halo loads 44%)
__global__ void dw_conv2d_9x9_s1_smem_2px(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ y,
    int C, int H, int W,
    int act, int has_bias, int has_res
) {
    __shared__ float smem[40 * 24];
    __shared__ float sw[81];

    int bc = blockIdx.z;
    int c = bc % C;
    int tid = threadIdx.y * 16 + threadIdx.x;
    if (tid < 81) sw[tid] = __ldg(&w[c * 81 + tid]);

    int ox0 = blockIdx.x * 16 - 4;
    int oy0 = blockIdx.y * 32 - 4;
    const float* x_bc = x + (size_t)bc * H * W;

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int p = tid + u * 256;
        if (p < 960) {
            int ly = p / 24;
            int lx = p - ly * 24;
            int iy = oy0 + ly;
            int ix = ox0 + lx;
            smem[p] = (iy >= 0 && iy < H && ix >= 0 && ix < W) ? __ldg(&x_bc[iy * W + ix]) : 0.0f;
        }
    }
    __syncthreads();

    int wo = blockIdx.x * 16 + threadIdx.x;
    int ho0 = blockIdx.y * 32 + threadIdx.y;
    int ho1 = ho0 + 16;
    if (wo < W) {
        float bv = has_bias ? __ldg(&bias[c]) : 0.0f;
        float acc0 = bv, acc1 = bv;
        const float* sp0 = smem + threadIdx.y * 24 + threadIdx.x;
        const float* sp1 = smem + (threadIdx.y + 16) * 24 + threadIdx.x;
        #pragma unroll
        for (int kh = 0; kh < 9; ++kh) {
            const float* s0 = sp0 + kh * 24;
            const float* s1 = sp1 + kh * 24;
            const float* wrow = sw + kh * 9;
            #pragma unroll
            for (int kw = 0; kw < 9; ++kw) {
                float wv = wrow[kw];
                acc0 = fmaf(s0[kw], wv, acc0);
                acc1 = fmaf(s1[kw], wv, acc1);
            }
        }
        if (ho0 < H) {
            size_t oi = ((size_t)bc * H + ho0) * W + wo;
            acc0 = apply_act(acc0, act);
            if (has_res) acc0 += __ldg(&res[oi]);
            y[oi] = acc0;
        }
        if (ho1 < H) {
            size_t oi = ((size_t)bc * H + ho1) * W + wo;
            acc1 = apply_act(acc1, act);
            if (has_res) acc1 += __ldg(&res[oi]);
            y[oi] = acc1;
        }
    }
}

// 4c. 1D Shared-Memory Tiled Depthwise Conv2d (Kh=1, stride=1, Kw<=9, e.g. Rec 1x7)
__global__ void dw_conv2d_1xK_smem(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ y,
    int C, int H, int W, int Kw, int Pw,
    int act, int has_bias, int has_res
) {
    __shared__ float smem[128 + 16];
    __shared__ float sw[16];

    int bc = blockIdx.z;
    int c = bc % C;
    int ho = blockIdx.y;
    int tid = threadIdx.x;
    if (tid < Kw) sw[tid] = __ldg(&w[c * Kw + tid]);

    int tile_w = 128 + Kw - 1;
    int ox0 = blockIdx.x * 128 - Pw;
    const float* x_row = x + ((size_t)bc * H + ho) * W;
    for (int p = tid; p < tile_w; p += 128) {
        int ix = ox0 + p;
        smem[p] = (ix >= 0 && ix < W) ? __ldg(&x_row[ix]) : 0.0f;
    }
    __syncthreads();

    int wo = blockIdx.x * 128 + tid;
    if (wo < W) {
        float acc = has_bias ? __ldg(&bias[c]) : 0.0f;
        for (int kw = 0; kw < Kw; ++kw) {
            acc = fmaf(smem[tid + kw], sw[kw], acc);
        }
        size_t out_idx = ((size_t)bc * H + ho) * W + wo;
        acc = apply_act(acc, act);
        if (has_res) acc += __ldg(&res[out_idx]);
        y[out_idx] = acc;
    }
}

// 5b. PixelShuffle 2x2 + Bias + Act from cuBLAS SGEMM output tmp[Cout*4, tile_h*W] -> y_b[Cout, Ho, Wo]
__global__ void pixel_shuffle_2x2_bias_act(
    const float* __restrict__ tmp,
    const float* __restrict__ bias,
    float* __restrict__ y_b,
    int Cout, int H, int W, int h_start, int tile_h, int act, int has_bias
) {
    int Ho = H * 2, Wo = W * 2;
    int tile_ho = tile_h * 2;
    int tile_hw = tile_h * W;
    int total = Cout * tile_ho * Wo;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int wo = idx % Wo;
    int t1 = idx / Wo;
    int ho_local = t1 % tile_ho;
    int co = t1 / tile_ho;

    int lh = ho_local >> 1;
    int ry = ho_local & 1;
    int w = wo >> 1;
    int rx = wo & 1;
    int c4 = (co * 2 + ry) * 2 + rx;

    float v = __ldg(&tmp[(size_t)c4 * tile_hw + (size_t)lh * W + w]);
    if (has_bias) v += __ldg(&bias[co]);
    y_b[((size_t)co * Ho + (h_start * 2 + ho_local)) * Wo + wo] = apply_act(v, act);
}

// 5. ConvTranspose 2x2 stride 2 pad 0 (W layout [Cin, Cout, 2, 2]) + Bias + Act
__global__ void conv_transpose_2x2_s2(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int B, int Cin, int Cout, int H, int W, int act, int has_bias
) {
    int Ho = H * 2, Wo = W * 2;
    int total = B * Cout * Ho * Wo;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int wo = idx % Wo;
    int t1 = idx / Wo;
    int ho = t1 % Ho;
    int t2 = t1 / Ho;
    int co = t2 % Cout;
    int b = t2 / Cout;

    int hi = ho >> 1, wi = wo >> 1;
    int kh = ho & 1, kw = wo & 1;
    int k_off = kh * 2 + kw;

    float acc = has_bias ? __ldg(&bias[co]) : 0.0f;
    for (int ci = 0; ci < Cin; ++ci) {
        float xv = __ldg(&x[((b * Cin + ci) * H + hi) * W + wi]);
        float wv = __ldg(&w[(ci * Cout + co) * 4 + k_off]);
        acc = fmaf(xv, wv, acc);
    }
    y[idx] = apply_act(acc, act);
}

// 6. MaxPool 2x2 stride 1 SAME_UPPER (pads bottom/right by 1 if needed)
__global__ void maxpool_2x2_same(const float* __restrict__ x, float* __restrict__ y, int B, int C, int H, int W) {
    int total = B * C * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int w = idx % W;
    int t1 = idx / W;
    int h = t1 % H;
    int bc = t1 / H;
    const float* x_bc = x + bc * H * W;
    float m = __ldg(&x_bc[h * W + w]);
    if (w + 1 < W) m = fmaxf(m, __ldg(&x_bc[h * W + w + 1]));
    if (h + 1 < H) {
        m = fmaxf(m, __ldg(&x_bc[(h + 1) * W + w]));
        if (w + 1 < W) m = fmaxf(m, __ldg(&x_bc[(h + 1) * W + w + 1]));
    }
    y[idx] = m;
}

// 7. AveragePool (general Kh, Kw, Sh, Sw, pad 0)
__global__ void avgpool_nchw(
    const float* __restrict__ x, float* __restrict__ y,
    int B, int C, int H, int W, int Ho, int Wo, int Kh, int Kw, int Sh, int Sw
) {
    int total = B * C * Ho * Wo;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int wo = idx % Wo;
    int t1 = idx / Wo;
    int ho = t1 % Ho;
    int bc = t1 / Ho;
    const float* x_bc = x + bc * H * W;
    float s = 0.0f;
    int cnt = 0;
    for (int kh = 0; kh < Kh; ++kh) {
        int hi = ho * Sh + kh;
        if (hi < H) {
            for (int kw = 0; kw < Kw; ++kw) {
                int wi = wo * Sw + kw;
                if (wi < W) { s += __ldg(&x_bc[hi * W + wi]); cnt++; }
            }
        }
    }
    y[idx] = cnt > 0 ? (s / (float)cnt) : 0.0f;
}

// 8. Global Average Pool (one block per (b, c))
__global__ void gap_nchw(const float* __restrict__ x, float* __restrict__ y, int BC, int HW) {
    int bc = blockIdx.x;
    if (bc >= BC) return;
    const float* ptr = x + bc * HW;
    float s = 0.0f;
    for (int i = threadIdx.x; i < HW; i += blockDim.x) s += __ldg(&ptr[i]);
    __shared__ float smem[256];
    smem[threadIdx.x] = s;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) y[bc] = smem[0] / (float)HW;
}

// 9. Nearest-neighbor integer upsample (scale_h, scale_w)
__global__ void resize_nearest_int(
    const float* __restrict__ x, float* __restrict__ y,
    int B, int C, int H, int W, int sh, int sw
) {
    int Ho = H * sh, Wo = W * sw;
    int total = B * C * Ho * Wo;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int wo = idx % Wo;
    int t1 = idx / Wo;
    int ho = t1 % Ho;
    int bc = t1 / Ho;
    y[idx] = __ldg(&x[(bc * H + (ho / sh)) * W + (wo / sw)]);
}

// 10. Copy slice into channel-concatenated NCHW destination
__global__ void concat_c_copy(
    const float* __restrict__ src, float* __restrict__ dst,
    int B, int C_src, int C_dst, int c_offset, int HW
) {
    int total = B * C_src * HW;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int hw = idx % HW;
    int t = idx / HW;
    int c = t % C_src;
    int b = t / C_src;
    dst[((b * C_dst + (c_offset + c)) * HW) + hw] = __ldg(&src[idx]);
}

// 11. Elementwise Add / Mul / SE Channel-Broadcast Mul
__global__ void add_ew(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = __ldg(&a[i]) + __ldg(&b[i]);
}

__global__ void mul_ch_broadcast(const float* __restrict__ x, const float* __restrict__ g, float* __restrict__ y, int B, int C, int HW) {
    int total = B * C * HW;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int bc = i / HW;
    y[i] = __ldg(&x[i]) * __ldg(&g[bc]);
}

__global__ void mul_scalar(const float* __restrict__ x, float* __restrict__ y, int total, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = __ldg(&x[i]) * scale;
}

__global__ void act_ew(const float* __restrict__ x, float* __restrict__ y, int total, int act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = apply_act(__ldg(&x[i]), act);
}

// 12. Fused LayerNorm over last dim D (one block of 256 threads per row, handles D <= 1024)
__global__ void layernorm_last(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y,
    int M, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;
    const float* xr = x + row * D;
    float* yr = y + row * D;
    __shared__ float smem[256];
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += __ldg(&xr[i]);
    smem[threadIdx.x] = s;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) smem[threadIdx.x] += smem[threadIdx.x + st];
        __syncthreads();
    }
    float mean = smem[0] / (float)D;
    __syncthreads();
    float v = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = __ldg(&xr[i]) - mean;
        v += d * d;
    }
    smem[threadIdx.x] = v;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) smem[threadIdx.x] += smem[threadIdx.x + st];
        __syncthreads();
    }
    float inv_std = rsqrtf(smem[0] / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = (__ldg(&xr[i]) - mean) * inv_std * __ldg(&gamma[i]) + __ldg(&beta[i]);
    }
}

// 13. MHSA helpers: split QKV [B, T, 3, H, Dh] -> Q, K, V each [B*H, T, Dh], scaling Q by q_scale
__global__ void qkv_split_scale(
    const float* __restrict__ qkv,
    float* __restrict__ Q, float* __restrict__ K, float* __restrict__ V,
    int B, int T, int H, int Dh, float q_scale
) {
    int total = B * H * T * Dh;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d = idx % Dh;
    int t1 = idx / Dh;
    int t = t1 % T;
    int t2 = t1 / T;
    int h = t2 % H;
    int b = t2 / H;
    int base = ((b * T + t) * 3) * (H * Dh) + h * Dh + d;
    int stride_qkv = H * Dh;
    Q[idx] = __ldg(&qkv[base]) * q_scale;
    K[idx] = __ldg(&qkv[base + stride_qkv]);
    V[idx] = __ldg(&qkv[base + 2 * stride_qkv]);
}

// Merge attention output [B*H, T, Dh] -> [B, T, H*Dh]
__global__ void attn_merge_heads(const float* __restrict__ src, float* __restrict__ dst, int B, int T, int H, int Dh) {
    int total = B * H * T * Dh;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d = idx % Dh;
    int t1 = idx / Dh;
    int t = t1 % T;
    int t2 = t1 / T;
    int h = t2 % H;
    int b = t2 / H;
    dst[(b * T + t) * (H * Dh) + h * Dh + d] = __ldg(&src[idx]);
}

// Row-wise Softmax over last dim N (one block per row)
__global__ void softmax_rows(const float* __restrict__ x, float* __restrict__ y, int M, int N) {
    int row = blockIdx.x;
    if (row >= M) return;
    const float* xr = x + row * N;
    float* yr = y + row * N;
    __shared__ float smem[256];
    float mx = -1e38f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) mx = fmaxf(mx, __ldg(&xr[i]));
    smem[threadIdx.x] = mx;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + st]);
        __syncthreads();
    }
    float row_max = smem[0];
    __syncthreads();
    float s = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) s += expf(__ldg(&xr[i]) - row_max);
    smem[threadIdx.x] = s;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) smem[threadIdx.x] += smem[threadIdx.x + st];
        __syncthreads();
    }
    float inv_sum = 1.0f / smem[0];
    for (int i = threadIdx.x; i < N; i += blockDim.x) yr[i] = expf(__ldg(&xr[i]) - row_max) * inv_sum;
}

// 14. NCHW [B, C, 1, T] -> BTC [B, T, C]
__global__ void nchw_to_btc(const float* __restrict__ src, float* __restrict__ dst, int B, int C, int T) {
    int total = B * C * T;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % C;
    int t1 = idx / C;
    int t = t1 % T;
    int b = t1 / T;
    dst[idx] = __ldg(&src[(b * C + c) * T + t]);
}

// BTC [B, T, C] + NCHW [B, C, 1, T]^T -> BTC [B, T, C]
__global__ void btc_add_nchw_t(const float* __restrict__ btc, const float* __restrict__ nchw, float* __restrict__ dst, int B, int C, int T) {
    int total = B * C * T;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % C;
    int t1 = idx / C;
    int t = t1 % T;
    int b = t1 / T;
    dst[idx] = __ldg(&btc[idx]) + __ldg(&nchw[(b * C + c) * T + t]);
}

// 15. Online-Softmax + ArgMax reduction over a vocab chunk [M, chunk_N] (one block of 256 threads per row)
// Updates running (run_max[row], run_sum[row], run_idx[row]); if is_last, writes final max_prob = 1.0f / run_sum.
__global__ void vocab_chunk_online_softmax(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    float* __restrict__ run_max,
    float* __restrict__ run_sum,
    int* __restrict__ run_idx,
    int M, int chunk_N, int col_offset, int is_first, int is_last
) {
    int row = blockIdx.x;
    if (row >= M) return;
    const float* lr = logits + row * chunk_N;
    __shared__ float s_val[256];
    __shared__ int s_idx[256];

    float lmax = -1e38f;
    int lidx = col_offset;
    for (int j = threadIdx.x; j < chunk_N; j += blockDim.x) {
        float v = __ldg(&lr[j]) + __ldg(&bias[col_offset + j]);
        if (v > lmax) { lmax = v; lidx = col_offset + j; }
    }
    s_val[threadIdx.x] = lmax;
    s_idx[threadIdx.x] = lidx;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            if (s_val[threadIdx.x + st] > s_val[threadIdx.x]) {
                s_val[threadIdx.x] = s_val[threadIdx.x + st];
                s_idx[threadIdx.x] = s_idx[threadIdx.x + st];
            }
        }
        __syncthreads();
    }
    float c_max = s_val[0];
    int c_idx = s_idx[0];
    __syncthreads();

    float lsum = 0.0f;
    for (int j = threadIdx.x; j < chunk_N; j += blockDim.x) {
        float v = __ldg(&lr[j]) + __ldg(&bias[col_offset + j]);
        lsum += expf(v - c_max);
    }
    s_val[threadIdx.x] = lsum;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) s_val[threadIdx.x] += s_val[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float c_sum = s_val[0];
        if (is_first) {
            run_max[row] = c_max;
            run_sum[row] = c_sum;
            run_idx[row] = c_idx;
        } else {
            float prev_max = run_max[row];
            float prev_sum = run_sum[row];
            float new_max = fmaxf(prev_max, c_max);
            float new_sum = prev_sum * expf(prev_max - new_max) + c_sum * expf(c_max - new_max);
            if (c_max > prev_max) run_idx[row] = c_idx;
            run_max[row] = new_max;
            run_sum[row] = new_sum;
        }
        if (is_last) {
            // Final max probability = exp(run_max - run_max) / run_sum = 1.0f / run_sum
            run_sum[row] = 1.0f / run_sum[row];
        }
    }
}

// 16. GPU uint8 BGR HWC -> FP32 NCHW normalized ((v/255 - 0.5)/0.5 = v*(2/255) - 1)
__global__ void uint8_hwc_to_nchw_norm(const unsigned char* __restrict__ src, float* __restrict__ dst, int B, int H, int W) {
    int HW = H * W;
    int total = B * 3 * HW;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int hw = idx % HW;
    int t = idx / HW;
    int c = t % 3;
    int b = t / 3;
    unsigned char px = __ldg(&src[(b * HW + hw) * 3 + c]);
    dst[idx] = (float)px * 0.00784313725490196f - 1.0f;
}

// 16b. GPU uint8 BGR BHWC -> FP32 NCHW normalized with exact 0.0f right-padding for w >= rws[b]
__global__ void uint8_hwc_to_nchw_norm_masked(
    const unsigned char* __restrict__ src,
    const int* __restrict__ rws,
    float* __restrict__ dst,
    int B, int H, int W
) {
    int HW = H * W;
    int total = B * 3 * HW;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int hw = idx % HW;
    int w = hw % W;
    int t = idx / HW;
    int c = t % 3;
    int b = t / 3;
    if (w < rws[b]) {
        unsigned char px = __ldg(&src[((size_t)b * HW + hw) * 3 + c]);
        dst[idx] = (float)px * 0.00784313725490196f - 1.0f;
    } else {
        dst[idx] = 0.0f;
    }
}

// 17. Channel Gather for dead-channel input compaction: [B, Cin, HW] -> [B, Cout, HW]
__global__ void gather_c_nchw(
    const float* __restrict__ src,
    const int* __restrict__ idx_map,
    float* __restrict__ dst,
    int B, int Cin, int Cout, int HW
) {
    int total = B * Cout * HW;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int hw = idx % HW;
    int t = idx / HW;
    int co = t % Cout;
    int b = t / Cout;
    int ci = __ldg(&idx_map[co]);
    dst[idx] = (ci >= 0) ? __ldg(&src[((size_t)b * Cin + ci) * HW + hw]) : 0.0f;
}

__global__ void gather_c_nchw_vec4(
    const float4* __restrict__ src,
    const int* __restrict__ idx_map,
    float4* __restrict__ dst,
    int B, int Cin, int Cout, int HW4
) {
    int total = B * Cout * HW4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int hw4 = idx % HW4;
    int t = idx / HW4;
    int co = t % Cout;
    int b = t / Cout;
    int ci = __ldg(&idx_map[co]);
    dst[idx] = (ci >= 0) ? __ldg(&src[((size_t)b * Cin + ci) * HW4 + hw4]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// 18. Channel Scatter-Add for dead-channel output compaction: Y = res + bias + (compact[rev[c]] if rev[c]>=0 else 0)
__global__ void scatter_add_c_nchw(
    const float* __restrict__ compact,
    const float* __restrict__ res,
    const float* __restrict__ bias,
    const int* __restrict__ rev_map,
    float* __restrict__ y,
    int B, int C_comp, int Cout, int HW, int has_bias
) {
    int total = B * Cout * HW;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int hw = idx % HW;
    int t = idx / HW;
    int co = t % Cout;
    int b = t / Cout;
    int k = __ldg(&rev_map[co]);
    float v = __ldg(&res[idx]);
    if (has_bias) v += __ldg(&bias[co]);
    if (k >= 0) v += __ldg(&compact[((size_t)b * C_comp + k) * HW + hw]);
    y[idx] = v;
}

__global__ void scatter_add_c_nchw_vec4(
    const float4* __restrict__ compact,
    const float4* __restrict__ res,
    const float* __restrict__ bias,
    const int* __restrict__ rev_map,
    float4* __restrict__ y,
    int B, int C_comp, int Cout, int HW4, int has_bias
) {
    int total = B * Cout * HW4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int hw4 = idx % HW4;
    int t = idx / HW4;
    int co = t % Cout;
    int b = t / Cout;
    int k = __ldg(&rev_map[co]);
    float4 v = __ldg(&res[idx]);
    if (has_bias) {
        float bv = __ldg(&bias[co]);
        v.x += bv; v.y += bv; v.z += bv; v.w += bv;
    }
    if (k >= 0) {
        float4 cv = __ldg(&compact[((size_t)b * C_comp + k) * HW4 + hw4]);
        v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
    }
    y[idx] = v;
}

// 19. Vectorized float4 concat_c_copy, add_ew, mul_ch_broadcast
__global__ void concat_c_copy_vec4(
    const float4* __restrict__ src, float4* __restrict__ dst,
    int B, int C_src, int C_dst, int c_off, int HW4
) {
    int total = B * C_src * HW4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int hw4 = idx % HW4;
    int t = idx / HW4;
    int c = t % C_src;
    int b = t / C_src;
    dst[((size_t)b * C_dst + (c_off + c)) * HW4 + hw4] = __ldg(&src[idx]);
}

__global__ void add_ew_vec4(const float4* __restrict__ a, const float4* __restrict__ b, float4* __restrict__ y, int total4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    float4 va = __ldg(&a[idx]);
    float4 vb = __ldg(&b[idx]);
    y[idx] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
}

__global__ void mul_ch_broadcast_vec4(const float4* __restrict__ x, const float* __restrict__ g, float4* __restrict__ y, int B, int C, int HW4) {
    int total = B * C * HW4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int bc = idx / HW4;
    float gv = __ldg(&g[bc]);
    float4 vx = __ldg(&x[idx]);
    y[idx] = make_float4(vx.x * gv, vx.y * gv, vx.z * gv, vx.w * gv);
}

}
