// Native CUDA sm_50 hardware micro-benchmark for NVIDIA GeForce GTX 950M (GM107, 2GB 128-bit DDR3).
// Measures real D2D VRAM bandwidth (FP32 float4 & FP16 uint4), PCIe H2D/D2H (pageable vs pinned),
// cuBLAS SGEMM GFLOP/s, custom Maxwell sm_50 register-blocked SGEMM GFLOP/s, and eager vs CUDA Graph launch overhead.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <windows.h>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

#define CHECK_CUBLAS(call) do { \
    cublasStatus_t st = (call); \
    if (st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)st, __FILE__, __LINE__); \
        exit(2); \
    } \
} while (0)

__global__ void copy_float4_kernel(const float4* __restrict__ src, float4* __restrict__ dst, size_t n4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n4; i += stride) {
        dst[i] = __ldg(&src[i]);
    }
}

__global__ void fp16_to_fp32_scale_fp16_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n8, float scale) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n8; i += stride) {
        uint4 v = __ldg(&src[i]);
        uint4 out;
        __half2* ih = reinterpret_cast<__half2*>(&v);
        __half2* oh = reinterpret_cast<__half2*>(&out);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __half22float2(ih[k]);
            f.x = f.x * scale + 0.01f;
            f.y = f.y * scale + 0.01f;
            oh[k] = __float22half2_rn(f);
        }
        dst[i] = out;
    }
}

__global__ void empty_kernel(float* p) {
    if (threadIdx.x == 0 && blockIdx.x == 0) p[0] += 1.0f;
}

// Maxwell sm_50 64x64x8 register-blocked SGEMM (16x16 threads -> 4x4 micro-tile per thread)
// C[M, N] = A[M, K] * B[K, N] (row-major)
template<int BM=64, int BN=64, int BK=8>
__global__ void sm50_sgemm_64x64(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[2][BK][BM + 1];
    __shared__ float Bs[2][BK][BN + 1];

    int tx = threadIdx.x; // 0..15
    int ty = threadIdx.y; // 0..15
    int tid = ty * 16 + tx; // 0..255
    int bx = blockIdx.x * BN;
    int by = blockIdx.y * BM;

    float acc[4][4] = {{0.f}};

    auto load_tile = [&](int k0, int buf) {
        // 256 threads load BM*BK = 512 floats (2 per thread) for A, and BK*BN = 512 floats (2 per thread) for B
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 256;
            int a_r = idx / BK;
            int a_c = idx % BK;
            int gm = by + a_r;
            int gk = k0 + a_c;
            As[buf][a_c][a_r] = (gm < M && gk < K) ? __ldg(&A[gm * K + gk]) : 0.f;

            int b_r = idx / BN;
            int b_c = idx % BN;
            int gkb = k0 + b_r;
            int gn = bx + b_c;
            Bs[buf][b_r][b_c] = (gkb < K && gn < N) ? __ldg(&B[gkb * N + gn]) : 0.f;
        }
    };

    int num_tiles = (K + BK - 1) / BK;
    int cur = 0;
    if (num_tiles > 0) load_tile(0, cur);
    __syncthreads();

    for (int t = 0; t < num_tiles; ++t) {
        int nxt = cur ^ 1;
        if (t + 1 < num_tiles) load_tile((t + 1) * BK, nxt);
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a_reg[4], b_reg[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a_reg[i] = As[cur][kk][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b_reg[j] = Bs[cur][kk][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
                }
            }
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

static float median_ms(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    int drv_ver = 0, rt_ver = 0;
    CHECK_CUDA(cudaDriverGetVersion(&drv_ver));
    CHECK_CUDA(cudaRuntimeGetVersion(&rt_ver));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    // 1. D2D VRAM bandwidth (64 MB buffer read + 64 MB write = 128 MB per run)
    const size_t bw_bytes = 64ULL * 1024 * 1024;
    void *d_src = nullptr, *d_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, bw_bytes));
    CHECK_CUDA(cudaMalloc(&d_dst, bw_bytes));
    CHECK_CUDA(cudaMemset(d_src, 0x3f, bw_bytes));

    size_t n4 = bw_bytes / sizeof(float4);
    for (int i = 0; i < 3; ++i) copy_float4_kernel<<<320, 256, 0, stream>>>((const float4*)d_src, (float4*)d_dst, n4);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::vector<float> t_d2d;
    for (int i = 0; i < 9; ++i) {
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        copy_float4_kernel<<<320, 256, 0, stream>>>((const float4*)d_src, (float4*)d_dst, n4);
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        t_d2d.push_back(ms);
    }
    double d2d_gbs = (2.0 * bw_bytes) / (median_ms(t_d2d) * 1e-3) / 1e9;

    // 1b. FP16-storage effective throughput (same element count as 64MB FP32 -> 32MB FP16 R+W)
    size_t n8 = (bw_bytes / 2) / sizeof(uint4); // 16M half elements = 32 MB
    for (int i = 0; i < 3; ++i) fp16_to_fp32_scale_fp16_kernel<<<320, 256, 0, stream>>>((const uint4*)d_src, (uint4*)d_dst, n8, 1.01f);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::vector<float> t_fp16;
    for (int i = 0; i < 9; ++i) {
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        fp16_to_fp32_scale_fp16_kernel<<<320, 256, 0, stream>>>((const uint4*)d_src, (uint4*)d_dst, n8, 1.01f);
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        t_fp16.push_back(ms);
    }
    double fp16_raw_gbs = (2.0 * (bw_bytes / 2)) / (median_ms(t_fp16) * 1e-3) / 1e9;
    double fp16_speedup = median_ms(t_d2d) / median_ms(t_fp16);

    // 2. PCIe H2D & D2H (32 MB, pageable vs pinned)
    const size_t pcie_bytes = 32ULL * 1024 * 1024;
    void* h_page = malloc(pcie_bytes);
    void* h_pin = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h_pin, pcie_bytes, cudaHostAllocDefault));
    memset(h_page, 1, pcie_bytes);
    memset(h_pin, 1, pcie_bytes);

    auto meas_pcie = [&](void* host, bool h2d) -> double {
        cudaMemcpyKind kind = h2d ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
        for (int i = 0; i < 2; ++i) CHECK_CUDA(cudaMemcpyAsync(h2d ? d_src : host, h2d ? host : d_src, pcie_bytes, kind, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> ts;
        for (int i = 0; i < 7; ++i) {
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            CHECK_CUDA(cudaMemcpyAsync(h2d ? d_src : host, h2d ? host : d_src, pcie_bytes, kind, stream));
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            ts.push_back(ms);
        }
        return (double)pcie_bytes / (median_ms(ts) * 1e-3) / 1e9;
    };
    double pcie_h2d_page = meas_pcie(h_page, true);
    double pcie_d2h_page = meas_pcie(h_page, false);
    double pcie_h2d_pin  = meas_pcie(h_pin, true);
    double pcie_d2h_pin  = meas_pcie(h_pin, false);

    free(h_page);
    CHECK_CUDA(cudaFreeHost(h_pin));
    CHECK_CUDA(cudaFree(d_src));
    CHECK_CUDA(cudaFree(d_dst));

    // 3. Eager kernel launch overhead vs CUDA Graph (200 tiny launches)
    float* d_tiny = nullptr;
    CHECK_CUDA(cudaMalloc(&d_tiny, 256));
    CHECK_CUDA(cudaMemset(d_tiny, 0, 256));
    const int NL = 200;
    std::vector<float> t_eager, t_graph;
    for (int r = 0; r < 7; ++r) {
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        for (int i = 0; i < NL; ++i) empty_kernel<<<1, 1, 0, stream>>>(d_tiny);
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        t_eager.push_back(ms);
    }
    cudaGraph_t graph;
    cudaGraphExec_t gexec;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < NL; ++i) empty_kernel<<<1, 1, 0, stream>>>(d_tiny);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphLaunch(gexec, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    for (int r = 0; r < 7; ++r) {
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        CHECK_CUDA(cudaGraphLaunch(gexec, stream));
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        t_graph.push_back(ms);
    }
    double eager_us = median_ms(t_eager) * 1000.0 / NL;
    double graph_us = median_ms(t_graph) * 1000.0 / NL;
    CHECK_CUDA(cudaGraphExecDestroy(gexec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaFree(d_tiny));

    // 4. cuBLAS SGEMM & custom Maxwell sm_50 SGEMM on OCR-relevant shapes
    cublasHandle_t cublas;
    CHECK_CUBLAS(cublasCreate(&cublas));
    CHECK_CUBLAS(cublasSetStream(cublas, stream));

    struct Shape { const char* tag; int M, N, K; };
    Shape shapes[] = {
        {"gemm_1024", 1024, 1024, 1024},
        {"gemm_2048", 2048, 2048, 2048},
        {"ocr_1x1_conv", 4096, 512, 512},
        {"ocr_vocab_18710", 768, 18710, 384},
    };

    printf("{\n");
    printf("  \"device_name\": \"%s\",\n", prop.name);
    printf("  \"compute_capability\": \"%d.%d\",\n", prop.major, prop.minor);
    printf("  \"sm_count\": %d,\n", prop.multiProcessorCount);
    printf("  \"vram_mib\": %llu,\n", (unsigned long long)(prop.totalGlobalMem / (1024ULL * 1024ULL)));
    printf("  \"smem_per_sm_kb\": %llu,\n", (unsigned long long)(prop.sharedMemPerMultiprocessor / 1024ULL));
    printf("  \"regs_per_sm\": %d,\n", prop.regsPerMultiprocessor);
    printf("  \"bus_width_bits\": %d,\n", prop.memoryBusWidth);
    printf("  \"driver_version\": %d,\n", drv_ver);
    printf("  \"runtime_version\": %d,\n", rt_ver);
    printf("  \"d2d_fp32_gbs\": %.3f,\n", d2d_gbs);
    printf("  \"d2d_fp16_raw_gbs\": %.3f,\n", fp16_raw_gbs);
    printf("  \"fp16_storage_elem_speedup\": %.3f,\n", fp16_speedup);
    printf("  \"pcie_h2d_pageable_gbs\": %.3f,\n", pcie_h2d_page);
    printf("  \"pcie_d2h_pageable_gbs\": %.3f,\n", pcie_d2h_page);
    printf("  \"pcie_h2d_pinned_gbs\": %.3f,\n", pcie_h2d_pin);
    printf("  \"pcie_d2h_pinned_gbs\": %.3f,\n", pcie_d2h_pin);
    printf("  \"launch_eager_us\": %.3f,\n", eager_us);
    printf("  \"launch_graph_us\": %.3f,\n", graph_us);
    printf("  \"gemm\": {\n");

    for (int s = 0; s < 4; ++s) {
        int M = shapes[s].M, N = shapes[s].N, K = shapes[s].K;
        float *dA, *dB, *dC;
        CHECK_CUDA(cudaMalloc(&dA, (size_t)M * K * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dB, (size_t)K * N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dC, (size_t)M * N * sizeof(float)));
        CHECK_CUDA(cudaMemset(dA, 0x3d, (size_t)M * K * sizeof(float)));
        CHECK_CUDA(cudaMemset(dB, 0x3d, (size_t)K * N * sizeof(float)));

        float alpha = 1.0f, beta = 0.0f;
        // Row-major C(M,N) = A(M,K)*B(K,N) => Col-major C^T(N,M) = B^T(N,K)*A^T(K,M)
        for (int i = 0; i < 3; ++i)
            CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dB, N, dA, K, &beta, dC, N));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> tc;
        for (int i = 0; i < 7; ++i) {
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dB, N, dA, K, &beta, dC, N));
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            tc.push_back(ms);
        }
        double cublas_ms = median_ms(tc);
        double cublas_gflops = (2.0 * (double)M * N * K) / (cublas_ms * 1e-3) / 1e9;

        dim3 block(16, 16);
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        for (int i = 0; i < 2; ++i) sm50_sgemm_64x64<<<grid, block, 0, stream>>>(dA, dB, dC, M, N, K);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> tk;
        for (int i = 0; i < 7; ++i) {
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            sm50_sgemm_64x64<<<grid, block, 0, stream>>>(dA, dB, dC, M, N, K);
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            tk.push_back(ms);
        }
        double custom_ms = median_ms(tk);
        double custom_gflops = (2.0 * (double)M * N * K) / (custom_ms * 1e-3) / 1e9;

        printf("    \"%s\": {\"M\": %d, \"N\": %d, \"K\": %d, \"cublas_ms\": %.3f, \"cublas_gflops\": %.1f, \"custom_sm50_ms\": %.3f, \"custom_sm50_gflops\": %.1f}%s\n",
               shapes[s].tag, M, N, K, cublas_ms, cublas_gflops, custom_ms, custom_gflops, (s < 3 ? "," : ""));

        CHECK_CUDA(cudaFree(dA));
        CHECK_CUDA(cudaFree(dB));
        CHECK_CUDA(cudaFree(dC));
    }
    printf("  }\n}\n");

    CHECK_CUBLAS(cublasDestroy(cublas));
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaStreamDestroy(stream));
    return 0;
}
