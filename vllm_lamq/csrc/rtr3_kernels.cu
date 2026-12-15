#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

template <typename scalar_t>
__device__ __forceinline__ void unpack_8(uint4 raw, float (&xv)[8]);

template <>
__device__ __forceinline__ void unpack_8<__nv_bfloat16>(uint4 raw, float (&xv)[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    float2 f2 = __bfloat1622float2(p[2]);
    float2 f3 = __bfloat1622float2(p[3]);
    xv[0] = f0.x; xv[1] = f0.y; xv[2] = f1.x; xv[3] = f1.y;
    xv[4] = f2.x; xv[5] = f2.y; xv[6] = f3.x; xv[7] = f3.y;
}

template <>
__device__ __forceinline__ void unpack_8<__half>(uint4 raw, float (&xv)[8]) {
    const __half2* p = reinterpret_cast<const __half2*>(&raw);
    float2 f0 = __half22float2(p[0]);
    float2 f1 = __half22float2(p[1]);
    float2 f2 = __half22float2(p[2]);
    float2 f3 = __half22float2(p[3]);
    xv[0] = f0.x; xv[1] = f0.y; xv[2] = f1.x; xv[3] = f1.y;
    xv[4] = f2.x; xv[5] = f2.y; xv[6] = f3.x; xv[7] = f3.y;
}

template <typename scalar_t>
__device__ __forceinline__ uint4 pack_8(const float (&w)[8]);

template <>
__device__ __forceinline__ uint4 pack_8<__nv_bfloat16>(const float (&w)[8]) {
    uint4 raw;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&raw);
    p[0] = __floats2bfloat162_rn(w[0], w[1]);
    p[1] = __floats2bfloat162_rn(w[2], w[3]);
    p[2] = __floats2bfloat162_rn(w[4], w[5]);
    p[3] = __floats2bfloat162_rn(w[6], w[7]);
    return raw;
}

template <>
__device__ __forceinline__ uint4 pack_8<__half>(const float (&w)[8]) {
    uint4 raw;
    __half2* p = reinterpret_cast<__half2*>(&raw);
    p[0] = __floats2half2_rn(w[0], w[1]);
    p[1] = __floats2half2_rn(w[2], w[3]);
    p[2] = __floats2half2_rn(w[4], w[5]);
    p[3] = __floats2half2_rn(w[6], w[7]);
    return raw;
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t rtr3_from_f32(float x);

template <>
__device__ __forceinline__ __nv_bfloat16 rtr3_from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16_rn(x);
}

template <>
__device__ __forceinline__ __half rtr3_from_f32<__half>(float x) {
    return __float2half_rn(x);
}

// 1) v3 满载占用率 SMEM-LUT GEMV 内核（32-bit SHF.R + 软件流水预取 + 可选 CTA 内 Split-K）
template <typename scalar_t, int BM, int WARPS, int WP, int MIN_CTAS>
__global__ void __launch_bounds__(WARPS * 32, MIN_CTAS) rtr3_gemv_v3_kernel(
    const scalar_t* __restrict__ X,
    const uint32_t* __restrict__ CODES,
    const __half* __restrict__ SCALES,
    const __half* __restrict__ LUT,
    scalar_t* __restrict__ OUT,
    int M, int N, int K, int WPR
) {
    constexpr int NTHREADS = WARPS * 32;
    constexpr int ROWS_PER_CTA = WARPS / WP;
    constexpr int RED_SZ = (WP > 1) ? (2 * ROWS_PER_CTA * WP * BM) : 1;

    __shared__ __align__(16) float s_lut[4096];
    __shared__ float s_red[RED_SZ];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int local_row = warp_id / WP;
    const int k_part = warp_id % WP;

    const __half2* g_h2 = reinterpret_cast<const __half2*>(LUT);
    float2* s_f2 = reinterpret_cast<float2*>(s_lut);
    constexpr int LUT_ITERS = 2048 / NTHREADS;
    #pragma unroll
    for (int i = 0; i < LUT_ITERS; ++i) {
        const int idx = tid + i * NTHREADS;
        s_f2[idx] = __half22float2(__ldg(g_h2 + idx));
    }
    __syncthreads();

    const int m_base = blockIdx.y * BM;
    const int m_cnt = (m_base + BM <= M) ? BM : (M - m_base);
    if (m_cnt <= 0) return;

    const int rel = (31 - lane) * 24;
    const int wi = rel >> 5;
    const int off = rel & 31;
    const int num_tiles = K >> 8;
    const int tail_cols = K - (num_tiles << 8);
    const int row_stride = gridDim.x * ROWS_PER_CTA;
    int buf = 0;

    for (int row_base = blockIdx.x * ROWS_PER_CTA; row_base < N; row_base += row_stride) {
        const int row = row_base + local_row;
        float acc0[BM];
        float acc1_m0 = 0.0f;
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc0[m] = 0.0f;

        if (row < N) {
            const uint32_t* row_codes = CODES + static_cast<int64_t>(row) * WPR;

            if (k_part < num_tiles) {
                int t = k_part;
                int wb = ((K - (t + 1) * 256) * 3) >> 5;
                uint32_t w_cur = (lane <= 24 && (wb + lane) < WPR) ? __ldg(row_codes + wb + lane) : 0u;

                for (; t < num_tiles; t += WP) {
                    const int t_next = t + WP;
                    uint32_t w_next = 0u;
                    if (t_next < num_tiles) {
                        const int wb_next = ((K - (t_next + 1) * 256) * 3) >> 5;
                        if (lane <= 24 && (wb_next + lane) < WPR) {
                            w_next = __ldg(row_codes + wb_next + lane);
                        }
                    }

                    const int col = t * 256 + lane * 8;
                    const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w_cur, wi);
                    const uint32_t hi = __shfl_sync(0xFFFFFFFFu, w_cur, wi + 1);
                    const uint32_t p_lo = __funnelshift_r(lo, hi, off);
                    const uint32_t bit32 = (hi >> off) & 1u;

                    uint4 x_raw[BM];
                    #pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        if (m < m_cnt) {
                            x_raw[m] = __ldg(reinterpret_cast<const uint4*>(
                                X + static_cast<int64_t>(m_base + m) * K + col
                            ));
                        }
                    }

                    const float w0 = s_lut[(p_lo >> 21) | (bit32 << 11)];
                    const float w1 = s_lut[(p_lo >> 18) & 4095u];
                    const float w2 = s_lut[(p_lo >> 15) & 4095u];
                    const float w3 = s_lut[(p_lo >> 12) & 4095u];
                    const float w4 = s_lut[(p_lo >>  9) & 4095u];
                    const float w5 = s_lut[(p_lo >>  6) & 4095u];
                    const float w6 = s_lut[(p_lo >>  3) & 4095u];
                    const float w7 = s_lut[ p_lo        & 4095u];

                    if constexpr (BM == 1) {
                        float xv[8];
                        unpack_8<scalar_t>(x_raw[0], xv);
                        acc0[0] = fmaf(w0, xv[0], acc0[0]);
                        acc1_m0 = fmaf(w1, xv[1], acc1_m0);
                        acc0[0] = fmaf(w2, xv[2], acc0[0]);
                        acc1_m0 = fmaf(w3, xv[3], acc1_m0);
                        acc0[0] = fmaf(w4, xv[4], acc0[0]);
                        acc1_m0 = fmaf(w5, xv[5], acc1_m0);
                        acc0[0] = fmaf(w6, xv[6], acc0[0]);
                        acc1_m0 = fmaf(w7, xv[7], acc1_m0);
                    } else {
                        #pragma unroll
                        for (int m = 0; m < BM; ++m) {
                            if (m < m_cnt) {
                                float xv[8];
                                unpack_8<scalar_t>(x_raw[m], xv);
                                acc0[m] = fmaf(w0, xv[0], acc0[m]);
                                acc0[m] = fmaf(w1, xv[1], acc0[m]);
                                acc0[m] = fmaf(w2, xv[2], acc0[m]);
                                acc0[m] = fmaf(w3, xv[3], acc0[m]);
                                acc0[m] = fmaf(w4, xv[4], acc0[m]);
                                acc0[m] = fmaf(w5, xv[5], acc0[m]);
                                acc0[m] = fmaf(w6, xv[6], acc0[m]);
                                acc0[m] = fmaf(w7, xv[7], acc0[m]);
                            }
                        }
                    }

                    w_cur = w_next;
                }
            }

            // 任意 K%32==0 的尾部处理（仅 k_part == 0 执行）
            if (tail_cols > 0 && k_part == 0) {
                const int active_lanes = tail_cols >> 3;
                const int tile_words = (tail_cols * 3) >> 5;
                const uint32_t w_reg = (lane <= tile_words && lane < WPR) ? __ldg(row_codes + lane) : 0u;
                const int rel_t = (lane < active_lanes) ? ((active_lanes - 1 - lane) * 24) : 0;
                const int wi_t = rel_t >> 5;
                const int off_t = rel_t & 31;
                const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w_reg, wi_t);
                const uint32_t hi = __shfl_sync(0xFFFFFFFFu, w_reg, wi_t + 1);

                if (lane < active_lanes) {
                    const uint32_t p_lo = __funnelshift_r(lo, hi, off_t);
                    const uint32_t bit32 = (hi >> off_t) & 1u;
                    const int col = (num_tiles << 8) + lane * 8;
                    const float w0 = s_lut[(p_lo >> 21) | (bit32 << 11)];
                    const float w1 = s_lut[(p_lo >> 18) & 4095u];
                    const float w2 = s_lut[(p_lo >> 15) & 4095u];
                    const float w3 = s_lut[(p_lo >> 12) & 4095u];
                    const float w4 = s_lut[(p_lo >>  9) & 4095u];
                    const float w5 = s_lut[(p_lo >>  6) & 4095u];
                    const float w6 = s_lut[(p_lo >>  3) & 4095u];
                    const float w7 = s_lut[ p_lo        & 4095u];

                    #pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        if (m < m_cnt) {
                            float xv[8];
                            unpack_8<scalar_t>(
                                __ldg(reinterpret_cast<const uint4*>(
                                    X + static_cast<int64_t>(m_base + m) * K + col
                                )),
                                xv
                            );
                            acc0[m] = fmaf(w0, xv[0], acc0[m]);
                            acc0[m] = fmaf(w1, xv[1], acc0[m]);
                            acc0[m] = fmaf(w2, xv[2], acc0[m]);
                            acc0[m] = fmaf(w3, xv[3], acc0[m]);
                            acc0[m] = fmaf(w4, xv[4], acc0[m]);
                            acc0[m] = fmaf(w5, xv[5], acc0[m]);
                            acc0[m] = fmaf(w6, xv[6], acc0[m]);
                            acc0[m] = fmaf(w7, xv[7], acc0[m]);
                        }
                    }
                }
            }

            if constexpr (BM == 1) acc0[0] += acc1_m0;

            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_cnt) {
                    float sum = acc0[m];
                    #pragma unroll
                    for (int d = 16; d >= 1; d >>= 1) {
                        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, d);
                    }
                    if constexpr (WP == 1) {
                        if (lane == 0) {
                            OUT[static_cast<int64_t>(m_base + m) * N + row] =
                                rtr3_from_f32<scalar_t>(sum * __half2float(__ldg(SCALES + row)));
                        }
                    } else {
                        if (lane == 0) {
                            const int idx = ((buf * ROWS_PER_CTA + local_row) * WP + k_part) * BM + m;
                            s_red[idx] = sum;
                        }
                    }
                }
            }
        }

        if constexpr (WP > 1) {
            __syncthreads();
            if (row < N && k_part == 0 && lane == 0) {
                const float sc = __half2float(__ldg(SCALES + row));
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < m_cnt) {
                        float total = 0.0f;
                        #pragma unroll
                        for (int p = 0; p < WP; ++p) {
                            total += s_red[((buf * ROWS_PER_CTA + local_row) * WP + p) * BM + m];
                        }
                        OUT[static_cast<int64_t>(m_base + m) * N + row] = rtr3_from_f32<scalar_t>(total * sc);
                    }
                }
            }
            buf ^= 1;
        }
    }
}

// 2) 持久化 SMEM-LUT 向量化解包内核 (3-bit codes -> BF16/FP16 供 cuBLAS Tensor Core 消费)
template <typename scalar_t>
__global__ void __launch_bounds__(256, 4) rtr3_dequant_kernel(
    const uint32_t* __restrict__ CODES,
    const __half* __restrict__ SCALES,
    const __half* __restrict__ LUT,
    scalar_t* __restrict__ W_OUT,
    int N, int K, int WPR
) {
    __shared__ __align__(16) float s_lut[4096];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const __half2* g_lut_h2 = reinterpret_cast<const __half2*>(LUT);
    float2* s_lut_f2 = reinterpret_cast<float2*>(s_lut);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = tid + i * 256;
        s_lut_f2[idx] = __half22float2(__ldg(g_lut_h2 + idx));
    }
    __syncthreads();

    const int rel_bit_main = (31 - lane) * 24;
    const int wi_main = rel_bit_main >> 5;
    const int off_main = rel_bit_main & 31;
    const int row_stride = gridDim.x * 8;

    for (int row = blockIdx.x * 8 + warp_id; row < N; row += row_stride) {
        const uint32_t* row_codes = CODES + static_cast<int64_t>(row) * WPR;
        scalar_t* row_out = W_OUT + static_cast<int64_t>(row) * K;
        const float sc = __half2float(__ldg(SCALES + row));

        int col_base = 0;
        for (; col_base + 256 <= K; col_base += 256) {
            const int w_tile_base = ((K - col_base - 256) * 3) >> 5;
            const uint32_t w_reg = (lane <= 24 && (w_tile_base + lane) < WPR)
                                   ? __ldg(row_codes + w_tile_base + lane)
                                   : 0u;
            const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w_reg, wi_main);
            const uint32_t hi = __shfl_sync(0xFFFFFFFFu, w_reg, wi_main + 1);
            const uint32_t p_lo = __funnelshift_r(lo, hi, off_main);
            const uint32_t bit32 = (hi >> off_main) & 1u;

            float w[8];
            w[0] = s_lut[(p_lo >> 21) | (bit32 << 11)] * sc;
            w[1] = s_lut[(p_lo >> 18) & 4095u] * sc;
            w[2] = s_lut[(p_lo >> 15) & 4095u] * sc;
            w[3] = s_lut[(p_lo >> 12) & 4095u] * sc;
            w[4] = s_lut[(p_lo >>  9) & 4095u] * sc;
            w[5] = s_lut[(p_lo >>  6) & 4095u] * sc;
            w[6] = s_lut[(p_lo >>  3) & 4095u] * sc;
            w[7] = s_lut[ p_lo        & 4095u] * sc;
            *reinterpret_cast<uint4*>(row_out + col_base + lane * 8) = pack_8<scalar_t>(w);
        }

        if (col_base < K) {
            const int tile_cols = K - col_base;
            const int active_lanes = tile_cols >> 3;
            const int tile_words = (tile_cols * 3) >> 5;
            const uint32_t w_reg = (lane <= tile_words && lane < WPR) ? __ldg(row_codes + lane) : 0u;
            const int rel_bit_t = (lane < active_lanes) ? ((active_lanes - 1 - lane) * 24) : 0;
            const int wi_t = rel_bit_t >> 5;
            const int off_t = rel_bit_t & 31;
            const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w_reg, wi_t);
            const uint32_t hi = __shfl_sync(0xFFFFFFFFu, w_reg, wi_t + 1);

            if (lane < active_lanes) {
                const uint32_t p_lo = __funnelshift_r(lo, hi, off_t);
                const uint32_t bit32 = (hi >> off_t) & 1u;
                float w[8];
                w[0] = s_lut[(p_lo >> 21) | (bit32 << 11)] * sc;
                w[1] = s_lut[(p_lo >> 18) & 4095u] * sc;
                w[2] = s_lut[(p_lo >> 15) & 4095u] * sc;
                w[3] = s_lut[(p_lo >> 12) & 4095u] * sc;
                w[4] = s_lut[(p_lo >>  9) & 4095u] * sc;
                w[5] = s_lut[(p_lo >>  6) & 4095u] * sc;
                w[6] = s_lut[(p_lo >>  3) & 4095u] * sc;
                w[7] = s_lut[ p_lo        & 4095u] * sc;
                *reinterpret_cast<uint4*>(row_out + col_base + lane * 8) = pack_8<scalar_t>(w);
            }
        }
    }
}

// 3) 40 KB SMEM 全驻留 12-bit/3-bit Viterbi 内核 (T <= 32，零中间全局显存读写)
__global__ void rtr3_viterbi_smem_kernel(
    const float* __restrict__ X,
    const __half* __restrict__ LUT,
    const int32_t* __restrict__ START,
    int32_t* __restrict__ OUT,
    int T, int out_len
) {
    __shared__ __align__(16) __half s_lut[4096];
    __shared__ __align__(16) float s_cost[4096];
    __shared__ uint8_t s_back[32 * 512];
    __shared__ float s_x[32];
    __shared__ float s_warp_val[16];
    __shared__ int s_warp_idx[16];

    const int row = blockIdx.x;
    const int r = threadIdx.x;

    reinterpret_cast<uint4*>(s_lut)[r] = __ldg(reinterpret_cast<const uint4*>(LUT) + r);
    if (r < T) s_x[r] = __ldg(X + static_cast<int64_t>(row) * T + r);
    __syncthreads();

    const float x0 = s_x[0];
    if (START == nullptr) {
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int s = (r << 3) + b;
            const float d = x0 - __half2float(s_lut[s]);
            s_cost[s] = d * d;
        }
    } else {
        const int valid_r = __ldg(START + row) & 511;
        if (r == valid_r) {
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int s = (r << 3) + b;
                const float d = x0 - __half2float(s_lut[s]);
                s_cost[s] = d * d;
            }
        } else {
            #pragma unroll
            for (int b = 0; b < 8; ++b) s_cost[(r << 3) + b] = 1e30f;
        }
    }
    __syncthreads();

    for (int t = 1; t < T; ++t) {
        float best = s_cost[r];
        uint8_t arg = 0;
        #pragma unroll
        for (int h = 1; h < 8; ++h) {
            const float c = s_cost[(h << 9) + r];
            if (c < best) { best = c; arg = static_cast<uint8_t>(h); }
        }
        s_back[t * 512 + r] = arg;
        __syncthreads();

        const float xt = s_x[t];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int s = (r << 3) + b;
            const float d = xt - __half2float(s_lut[s]);
            s_cost[s] = best + d * d;
        }
        __syncthreads();
    }

    float best_v = 1e38f;
    int best_s = 0;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const int s = (r << 3) + b;
        const float v = s_cost[s];
        if (v < best_v) { best_v = v; best_s = s; }
    }
    const int lane = r & 31;
    const int warp = r >> 5;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
        const int os = __shfl_xor_sync(0xFFFFFFFFu, best_s, d);
        if (ov < best_v || (ov == best_v && os < best_s)) { best_v = ov; best_s = os; }
    }
    if (lane == 0) { s_warp_val[warp] = best_v; s_warp_idx[warp] = best_s; }
    __syncthreads();

    if (r == 0) {
        float fv = s_warp_val[0];
        int fs = s_warp_idx[0];
        #pragma unroll
        for (int w = 1; w < 16; ++w) {
            if (s_warp_val[w] < fv || (s_warp_val[w] == fv && s_warp_idx[w] < fs)) {
                fv = s_warp_val[w]; fs = s_warp_idx[w];
            }
        }
        int s = fs;
        int32_t* out_row = OUT + static_cast<int64_t>(row) * out_len;
        for (int t = T - 1; t >= 0; --t) {
            if (t < out_len) out_row[t] = s;
            if (t > 0) {
                const int r0 = s >> 3;
                const int h0 = static_cast<int>(s_back[t * 512 + r0]);
                s = r0 + (h0 << 9);
            }
        }
    }
}

template <typename scalar_t, int BM, int WARPS, int WP, int MIN_CTAS, bool MAX_SMEM>
static void launch_v3(
    const scalar_t* x_ptr, const uint32_t* c_ptr, const __half* s_ptr,
    const __half* lut_ptr, scalar_t* o_ptr,
    int M, int N, int K, int WPR, int sm_count, cudaStream_t stream
) {
    if constexpr (MAX_SMEM) {
        static bool configured = false;
        if (!configured) {
            cudaFuncSetAttribute(
                rtr3_gemv_v3_kernel<scalar_t, BM, WARPS, WP, MIN_CTAS>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared
            );
            configured = true;
        }
    }
    constexpr int ROWS_PER_CTA = WARPS / WP;
    const int gx = std::min((N + ROWS_PER_CTA - 1) / ROWS_PER_CTA, sm_count * MIN_CTAS);
    const int gy = (M + BM - 1) / BM;
    rtr3_gemv_v3_kernel<scalar_t, BM, WARPS, WP, MIN_CTAS>
        <<<dim3(gx, gy), dim3(WARPS * 32), 0, stream>>>(
            x_ptr, c_ptr, s_ptr, lut_ptr, o_ptr, M, N, K, WPR
        );
}

template <typename scalar_t>
static void dispatch_rtr3_gemv(
    const scalar_t* x_ptr, const uint32_t* c_ptr, const __half* s_ptr,
    const __half* lut_ptr, scalar_t* o_ptr,
    int M, int N, int K, int WPR, int sm_count, cudaStream_t stream
) {
    if (M == 1) {
        if (N <= 2048 && K >= 4096) {
            launch_v3<scalar_t, 1, 8, 2, 6, true>(x_ptr, c_ptr, s_ptr, lut_ptr, o_ptr, M, N, K, WPR, sm_count, stream);
        } else if (N <= 2048) {
            launch_v3<scalar_t, 1, 8, 1, 6, true>(x_ptr, c_ptr, s_ptr, lut_ptr, o_ptr, M, N, K, WPR, sm_count, stream);
        } else {
            launch_v3<scalar_t, 1, 16, 1, 3, false>(x_ptr, c_ptr, s_ptr, lut_ptr, o_ptr, M, N, K, WPR, sm_count, stream);
        }
    } else if (M == 2) {
        launch_v3<scalar_t, 2, 16, 1, 3, false>(x_ptr, c_ptr, s_ptr, lut_ptr, o_ptr, M, N, K, WPR, sm_count, stream);
    } else {
        launch_v3<scalar_t, 4, 8, 1, 4, false>(x_ptr, c_ptr, s_ptr, lut_ptr, o_ptr, M, N, K, WPR, sm_count, stream);
    }
}

void rtr3_gemv_forward(
    torch::Tensor x, torch::Tensor codes, torch::Tensor scales,
    torch::Tensor lut, torch::Tensor out
) {
    TORCH_CHECK(x.is_cuda() && codes.is_cuda() && scales.is_cuda() && lut.is_cuda() && out.is_cuda(), "CUDA required");
    TORCH_CHECK(x.is_contiguous() && codes.is_contiguous() && scales.is_contiguous() && lut.is_contiguous() && out.is_contiguous(), "Contiguous required");
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(codes.size(0));
    const int WPR = static_cast<int>(codes.size(1));
    TORCH_CHECK(K % 32 == 0 && WPR == (K * 3) / 32, "rtr3 requires K%32==0 and WPR == 3*K/32");
    if (M == 0 || N == 0) return;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
    const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const uint32_t* c_ptr = reinterpret_cast<const uint32_t*>(codes.data_ptr());
    const __half* s_ptr = reinterpret_cast<const __half*>(scales.data_ptr());
    const __half* lut_ptr = reinterpret_cast<const __half*>(lut.data_ptr());

    if (x.scalar_type() == torch::kBFloat16) {
        dispatch_rtr3_gemv<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), c_ptr, s_ptr, lut_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, N, K, WPR, sm_count, stream);
    } else if (x.scalar_type() == torch::kFloat16) {
        dispatch_rtr3_gemv<__half>(
            reinterpret_cast<const __half*>(x.data_ptr()), c_ptr, s_ptr, lut_ptr,
            reinterpret_cast<__half*>(out.data_ptr()), M, N, K, WPR, sm_count, stream);
    } else {
        TORCH_CHECK(false, "Only bfloat16/float16 supported");
    }
}

void rtr3_dequant_forward(
    torch::Tensor codes, torch::Tensor scales, torch::Tensor lut, torch::Tensor w_out
) {
    TORCH_CHECK(codes.is_cuda() && scales.is_cuda() && lut.is_cuda() && w_out.is_cuda(), "CUDA required");
    TORCH_CHECK(codes.is_contiguous() && scales.is_contiguous() && lut.is_contiguous() && w_out.is_contiguous(), "Contiguous required");
    const int N = static_cast<int>(codes.size(0));
    const int WPR = static_cast<int>(codes.size(1));
    const int K = static_cast<int>(w_out.size(1));
    TORCH_CHECK(w_out.size(0) == N && K % 32 == 0 && WPR == (K * 3) / 32, "rtr3_dequant shape mismatch");
    if (N == 0 || K == 0) return;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(codes.get_device());
    const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    dim3 block(256);
    dim3 grid(std::min((N + 7) / 8, sm_count * 4));
    const uint32_t* c_ptr = reinterpret_cast<const uint32_t*>(codes.data_ptr());
    const __half* s_ptr = reinterpret_cast<const __half*>(scales.data_ptr());
    const __half* lut_ptr = reinterpret_cast<const __half*>(lut.data_ptr());

    if (w_out.scalar_type() == torch::kBFloat16) {
        rtr3_dequant_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            c_ptr, s_ptr, lut_ptr, reinterpret_cast<__nv_bfloat16*>(w_out.data_ptr()), N, K, WPR);
    } else if (w_out.scalar_type() == torch::kFloat16) {
        rtr3_dequant_kernel<__half><<<grid, block, 0, stream>>>(
            c_ptr, s_ptr, lut_ptr, reinterpret_cast<__half*>(w_out.data_ptr()), N, K, WPR);
    } else {
        TORCH_CHECK(false, "Only bfloat16/float16 supported");
    }
}

void rtr3_viterbi_forward(
    torch::Tensor x, torch::Tensor lut, torch::Tensor start, torch::Tensor out
) {
    TORCH_CHECK(x.is_cuda() && lut.is_cuda() && out.is_cuda(), "CUDA required");
    TORCH_CHECK(x.is_contiguous() && lut.is_contiguous() && out.is_contiguous(), "Contiguous required");
    const int N = static_cast<int>(x.size(0));
    const int T = static_cast<int>(x.size(1));
    const int out_len = static_cast<int>(out.size(1));
    TORCH_CHECK(T >= 1 && T <= 32 && out_len >= 1 && out_len <= T, "T must be in [1, 32]");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && lut.scalar_type() == torch::kFloat16 && out.scalar_type() == torch::kInt32, "Dtype mismatch");
    if (N == 0) return;

    const int32_t* start_ptr = (start.numel() > 0) ? start.data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
    rtr3_viterbi_smem_kernel<<<dim3(N), dim3(512), 0, stream>>>(
        x.data_ptr<float>(),
        reinterpret_cast<const __half*>(lut.data_ptr()),
        start_ptr,
        out.data_ptr<int32_t>(),
        T, out_len
    );
}
