#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

static inline int get_sm_count(int dev) {
    int sm_count = 0;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    return sm_count > 0 ? sm_count : 80;
}

template <typename scalar_t>
__device__ __forceinline__ void unpack_4(uint2 raw, float (&v)[4]);

template <>
__device__ __forceinline__ void unpack_4<__nv_bfloat16>(uint2 raw, float (&v)[4]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
}

template <>
__device__ __forceinline__ void unpack_4<__half>(uint2 raw, float (&v)[4]) {
    const __half2* p = reinterpret_cast<const __half2*>(&raw);
    float2 f0 = __half22float2(p[0]);
    float2 f1 = __half22float2(p[1]);
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
}

template <typename scalar_t>
__device__ __forceinline__ uint2 pack_4(const float (&v)[4]);

template <>
__device__ __forceinline__ uint2 pack_4<__nv_bfloat16>(const float (&v)[4]) {
    uint2 raw;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&raw);
    p[0] = __floats2bfloat162_rn(v[0], v[1]);
    p[1] = __floats2bfloat162_rn(v[2], v[3]);
    return raw;
}

template <>
__device__ __forceinline__ uint2 pack_4<__half>(const float (&v)[4]) {
    uint2 raw;
    __half2* p = reinterpret_cast<__half2*>(&raw);
    p[0] = __floats2half2_rn(v[0], v[1]);
    p[1] = __floats2half2_rn(v[2], v[3]);
    return raw;
}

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
__device__ __forceinline__ scalar_t from_f32(float x);

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16_rn(x);
}

template <>
__device__ __forceinline__ __half from_f32<__half>(float x) {
    return __float2half_rn(x);
}

template <typename scalar_t>
__device__ __forceinline__ float to_f32(scalar_t x);

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

template <>
__device__ __forceinline__ float to_f32<__half>(__half x) {
    return __half2float(x);
}

// 1) 零 SMEM 寄存器蝶形 Block-128 RHT (每 Warp 32 线程处理 1 个 128 块)
template <typename scalar_t>
__global__ void rht128_warp_kernel(
    const scalar_t* __restrict__ X,
    const float* __restrict__ SIGNS,
    scalar_t* __restrict__ OUT,
    int64_t total_blocks,
    int64_t blocks_per_row,
    int64_t K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t blk_idx = static_cast<int64_t>(blockIdx.x) * 4 + warp_id;
    if (blk_idx >= total_blocks) return;

    const int64_t row = blk_idx / blocks_per_row;
    const int64_t col = (blk_idx % blocks_per_row) * 128 + lane * 4;

    float v[4];
    unpack_4<scalar_t>(__ldg(reinterpret_cast<const uint2*>(X + row * K + col)), v);
    const float4 sg = __ldg(reinterpret_cast<const float4*>(SIGNS + col));
    v[0] *= sg.x; v[1] *= sg.y; v[2] *= sg.z; v[3] *= sg.w;

    float a = v[0] + v[1], b = v[0] - v[1];
    float c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[2] = a - c;
    v[1] = b + d; v[3] = b - d;

    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float p = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask);
            v[k] = hi ? (p - v[k]) : (v[k] + p);
        }
    }

    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    v[0] *= INV_SQRT_128; v[1] *= INV_SQRT_128;
    v[2] *= INV_SQRT_128; v[3] *= INV_SQRT_128;
    *reinterpret_cast<uint2*>(OUT + row * K + col) = pack_4<scalar_t>(v);
}

// 2) Warp 级 Block-128 LDLQ (4-bit uint4b8 量化与误差回传)
template <typename scalar_t>
__global__ void ldlq_block128_kernel(
    float* __restrict__ W_WORK,
    const float* __restrict__ HINV,
    uint8_t* __restrict__ Q_U8,
    scalar_t* __restrict__ SCALES,
    float* __restrict__ ERR_BLK,
    int N, int K, int col_offset
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    float* w_row = W_WORK + static_cast<int64_t>(row) * K + col_offset;
    uint8_t* q_row = Q_U8 + static_cast<int64_t>(row) * K + col_offset;
    float* e_row = ERR_BLK + static_cast<int64_t>(row) * 128;

    float w[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = w_row[lane * 4 + k];

    float amax = fmaxf(fmaxf(fabsf(w[0]), fabsf(w[1])), fmaxf(fabsf(w[2]), fabsf(w[3])));
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    }
    const scalar_t s_typed = from_f32<scalar_t>(fmaxf(amax / 7.0f, 1e-6f));
    const float s_f32 = fmaxf(to_f32<scalar_t>(s_typed), 1e-6f);
    if (lane == 0) {
        SCALES[static_cast<int64_t>(row) * (K / 128) + (col_offset / 128)] = s_typed;
    }

    for (int j = 0; j < 128; ++j) {
        const int owner = j >> 2;
        const int sub = j & 3;
        const float w_pick = (sub == 0) ? w[0] : ((sub == 1) ? w[1] : ((sub == 2) ? w[2] : w[3]));
        const float w_j = __shfl_sync(0xFFFFFFFFu, w_pick, owner);
        const float h_jj = __ldg(HINV + j * 128 + j);

        const float qf = fminf(fmaxf(rintf(w_j / s_f32) + 8.0f, 0.0f), 15.0f);
        const float wq = (qf - 8.0f) * s_f32;
        const float err = (w_j - wq) / h_jj;

        if (lane == owner) {
            q_row[j] = static_cast<uint8_t>(qf);
            e_row[j] = err;
            if (sub == 0) w[0] = wq;
            else if (sub == 1) w[1] = wq;
            else if (sub == 2) w[2] = wq;
            else w[3] = wq;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int c = lane * 4 + k;
            if (c > j) {
                w[k] -= err * __ldg(HINV + j * 128 + c);
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) w_row[lane * 4 + k] = w[k];
}

// 3) v3 自适应满载 SMEM-LUT 3-bit rtr3 GEMV（含 170-SM Split-K）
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
                        unpack_8<scalar_t>(
                            __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m_base) * K + col)),
                            xv
                        );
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

                    w_cur = w_next;
                }
            }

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
                                from_f32<scalar_t>(sum * __half2float(__ldg(SCALES + row)));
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
                        OUT[static_cast<int64_t>(m_base + m) * N + row] = from_f32<scalar_t>(total * sc);
                    }
                }
            }
            buf ^= 1;
        }
    }
}

// 4) 向量化 SMEM-LUT 解包内核 (供 Prefill cuBLAS 使用)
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

// 5) 40 KB SMEM 零 DRAM 中转 12-bit/3-bit Viterbi 编码内核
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

void rht128_forward(torch::Tensor x, torch::Tensor signs, torch::Tensor out) {
    TORCH_CHECK(x.is_cuda() && signs.is_cuda() && out.is_cuda(), "CUDA required");
    TORCH_CHECK(x.is_contiguous() && signs.is_contiguous() && out.is_contiguous(), "Contiguous required");
    const int64_t K = x.size(-1);
    TORCH_CHECK(K % 128 == 0 && signs.numel() == K, "K must be divisible by 128");
    const int64_t M = x.numel() / K;
    if (M == 0) return;

    const int64_t blocks_per_row = K / 128;
    const int64_t total_blocks = M * blocks_per_row;
    const int64_t grid_x = (total_blocks + 3) / 4;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());

    if (x.scalar_type() == torch::kBFloat16) {
        rht128_warp_kernel<__nv_bfloat16><<<dim3(static_cast<unsigned>(grid_x)), dim3(128), 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            signs.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            total_blocks, blocks_per_row, K
        );
    } else if (x.scalar_type() == torch::kFloat16) {
        rht128_warp_kernel<__half><<<dim3(static_cast<unsigned>(grid_x)), dim3(128), 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr()),
            signs.data_ptr<float>(),
            reinterpret_cast<__half*>(out.data_ptr()),
            total_blocks, blocks_per_row, K
        );
    } else {
        TORCH_CHECK(false, "rht128 only supports bfloat16/float16");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ldlq_block128_forward(
    torch::Tensor w_work, torch::Tensor hinv_blk, torch::Tensor q_u8,
    torch::Tensor scales, torch::Tensor err_blk, int64_t col_offset
) {
    TORCH_CHECK(w_work.is_cuda() && hinv_blk.is_cuda() && q_u8.is_cuda() && scales.is_cuda() && err_blk.is_cuda(), "CUDA required");
    const int N = static_cast<int>(w_work.size(0));
    const int K = static_cast<int>(w_work.size(1));
    if (N == 0) return;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(w_work.get_device());
    dim3 grid((N + 3) / 4);
    dim3 block(128);
    if (scales.scalar_type() == torch::kBFloat16) {
        ldlq_block128_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            w_work.data_ptr<float>(), hinv_blk.data_ptr<float>(), q_u8.data_ptr<uint8_t>(),
            reinterpret_cast<__nv_bfloat16*>(scales.data_ptr()), err_blk.data_ptr<float>(),
            N, K, static_cast<int>(col_offset)
        );
    } else if (scales.scalar_type() == torch::kFloat16) {
        ldlq_block128_kernel<__half><<<grid, block, 0, stream>>>(
            w_work.data_ptr<float>(), hinv_blk.data_ptr<float>(), q_u8.data_ptr<uint8_t>(),
            reinterpret_cast<__half*>(scales.data_ptr()), err_blk.data_ptr<float>(),
            N, K, static_cast<int>(col_offset)
        );
    } else {
        TORCH_CHECK(false, "scales must be bfloat16 or float16");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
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
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
static void dispatch_rtr3_gemv(
    const scalar_t* x_ptr, const uint32_t* c_ptr, const __half* s_ptr,
    const __half* lut_ptr, scalar_t* o_ptr,
    int M, int N, int K, int WPR, int sm_count, cudaStream_t stream
) {
    if (M == 1) {
        if (sm_count > 96) {
            if (N <= sm_count * 24 && K >= 4096) {
                launch_v3<scalar_t, 1, 16, 4, 3, false>(x_ptr, c_ptr, s_ptr, lut_ptr, o_ptr, M, N, K, WPR, sm_count, stream);
            } else if (N <= sm_count * 24) {
                launch_v3<scalar_t, 1, 8, 2, 5, true>(x_ptr, c_ptr, s_ptr, lut_ptr, o_ptr, M, N, K, WPR, sm_count, stream);
            } else {
                launch_v3<scalar_t, 1, 16, 1, 3, false>(x_ptr, c_ptr, s_ptr, lut_ptr, o_ptr, M, N, K, WPR, sm_count, stream);
            }
        } else if (N <= 2048 && K >= 4096) {
            launch_v3<scalar_t, 1, 8, 2, 5, true>(x_ptr, c_ptr, s_ptr, lut_ptr, o_ptr, M, N, K, WPR, sm_count, stream);
        } else if (N <= 2048) {
            launch_v3<scalar_t, 1, 8, 1, 5, true>(x_ptr, c_ptr, s_ptr, lut_ptr, o_ptr, M, N, K, WPR, sm_count, stream);
        } else {
            launch_v3<scalar_t, 1, 16, 1, 3, false>(x_ptr, c_ptr, s_ptr, lut_ptr, o_ptr, M, N, K, WPR, sm_count, stream);
        }
    } else if (M == 2) {
        launch_v3<scalar_t, 2, 16, 1, 3, false>(x_ptr, c_ptr, s_ptr, lut_ptr, o_ptr, M, N, K, WPR, sm_count, stream);
    } else if (M <= 4) {
        launch_v3<scalar_t, 4, 8, 1, 4, false>(x_ptr, c_ptr, s_ptr, lut_ptr, o_ptr, M, N, K, WPR, sm_count, stream);
    } else {
        launch_v3<scalar_t, 8, 8, 1, 4, false>(x_ptr, c_ptr, s_ptr, lut_ptr, o_ptr, M, N, K, WPR, sm_count, stream);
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

    const int dev = x.get_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    const int sm_count = get_sm_count(dev);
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

    const int dev = codes.get_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    const int sm_count = get_sm_count(dev);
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
    C10_CUDA_KERNEL_LAUNCH_CHECK();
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
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// 6) 单核融合 Block-128 RHT + NVFP4 (E2M1 + 16-elem E4M3 128x4 Swizzle) 量化
template <typename scalar_t>
__global__ void rht128_nvfp4_quant_kernel(
    const scalar_t* __restrict__ X,
    const float* __restrict__ SIGNS,
    const float* __restrict__ GLOBAL_SCALE,
    uint8_t* __restrict__ OUT_FP4,
    uint8_t* __restrict__ OUT_SF,
    int64_t M,
    int64_t K,
    int64_t blocks_per_row,
    int64_t total_blocks
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t blk_idx = static_cast<int64_t>(blockIdx.x) * 4 + warp_id;
    if (blk_idx >= total_blocks) return;

    const int64_t row = blk_idx / blocks_per_row;
    const int64_t blk_in_row = blk_idx % blocks_per_row;
    const int64_t col = (blk_in_row << 7) + (lane << 2);

    float v[4];
    unpack_4<scalar_t>(__ldg(reinterpret_cast<const uint2*>(X + row * K + col)), v);
    const float4 sg = __ldg(reinterpret_cast<const float4*>(SIGNS + col));
    v[0] *= sg.x; v[1] *= sg.y; v[2] *= sg.z; v[3] *= sg.w;

    float a = v[0] + v[1], b = v[0] - v[1];
    float c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[2] = a - c;
    v[1] = b + d; v[3] = b - d;

    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float pr = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask);
            v[k] = hi ? (pr - v[k]) : (v[k] + pr);
        }
    }

    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    v[0] *= INV_SQRT_128; v[1] *= INV_SQRT_128;
    v[2] *= INV_SQRT_128; v[3] *= INV_SQRT_128;

    // 连续 4 个 lane (16 元素) 构成 1 个 NVFP4 缩放块，2 轮 shuffle 求出块 amax
    float bmax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));

    const float gs = __ldg(GLOBAL_SCALE);
    const float sf_f32 = gs * (bmax * (1.0f / 6.0f));
    const __nv_fp8_storage_t sf_raw = __nv_cvt_float_to_fp8(sf_f32, __NV_SATFINITE, __NV_E4M3);
    const float sf_deq = __half2float(__half(__nv_cvt_fp8_to_halfraw(sf_raw, __NV_E4M3)));
    const float q_scale = (sf_deq > 0.0f) ? (gs / sf_deq) : 0.0f;

    const __nv_fp4x2_storage_t p01 = __nv_cvt_float2_to_fp4x2(
        make_float2(v[0] * q_scale, v[1] * q_scale), __NV_E2M1, cudaRoundNearest);
    const __nv_fp4x2_storage_t p23 = __nv_cvt_float2_to_fp4x2(
        make_float2(v[2] * q_scale, v[3] * q_scale), __NV_E2M1, cudaRoundNearest);
    const uint16_t packed2 = static_cast<uint16_t>(p01) | (static_cast<uint16_t>(p23) << 8);
    *reinterpret_cast<uint16_t*>(OUT_FP4 + row * (K >> 1) + (blk_in_row << 6) + (lane << 1)) = packed2;

    const int64_t num_k_tiles = K >> 6;
    const int64_t r_tile = row >> 7;
    if ((lane & 3) == 0) {
        const int64_t kb = (blk_in_row << 3) + (lane >> 2);
        const int64_t k_tile = kb >> 2;
        const int64_t k_inner = kb & 3;
        const int64_t r_inner = row & 31;
        const int64_t r_sub = (row >> 5) & 3;
        const int64_t sf_idx = ((r_tile * num_k_tiles + k_tile) << 9) + (r_inner << 4) + (r_sub << 2) + k_inner;
        OUT_SF[sf_idx] = static_cast<uint8_t>(sf_raw);
    }

    // 尾行自动清零 [M, M_pad) 的 Swizzle 填充槽，零额外 memset 开销
    if (row == M - 1) {
        const int64_t r_end = (r_tile + 1) << 7;
        const int64_t kb_p = (blk_in_row << 3) + (lane & 7);
        const int64_t k_tile_p = kb_p >> 2;
        const int64_t k_inner_p = kb_p & 3;
        const int64_t base_tile = (r_tile * num_k_tiles + k_tile_p) << 9;
        for (int64_t r_pad = M + (lane >> 3); r_pad < r_end; r_pad += 4) {
            const int64_t sf_idx_p = base_tile + ((r_pad & 31) << 4) + (((r_pad >> 5) & 3) << 2) + k_inner_p;
            OUT_SF[sf_idx_p] = 0;
        }
    }
}

void rht128_nvfp4_quant_forward(
    torch::Tensor x, torch::Tensor signs, torch::Tensor global_scale,
    torch::Tensor out_fp4, torch::Tensor out_sf
) {
    TORCH_CHECK(x.is_cuda() && signs.is_cuda() && global_scale.is_cuda() && out_fp4.is_cuda() && out_sf.is_cuda(), "CUDA required");
    TORCH_CHECK(x.is_contiguous() && signs.is_contiguous() && out_fp4.is_contiguous() && out_sf.is_contiguous(), "Contiguous required");
    const int64_t K = x.size(-1);
    TORCH_CHECK(K % 128 == 0 && signs.numel() == K, "K must be divisible by 128");
    const int64_t M = x.numel() / K;
    if (M == 0) return;
    const int64_t M_pad = ((M + 127) / 128) * 128;
    TORCH_CHECK(out_fp4.numel() == M * (K / 2) && out_fp4.element_size() == 1, "out_fp4 shape/dtype mismatch");
    TORCH_CHECK(out_sf.numel() == M_pad * (K / 16) && out_sf.element_size() == 1, "out_sf shape/dtype mismatch");

    const int64_t blocks_per_row = K / 128;
    const int64_t total_blocks = M * blocks_per_row;
    const int64_t grid_x = (total_blocks + 3) / 4;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());

    if (x.scalar_type() == torch::kBFloat16) {
        rht128_nvfp4_quant_kernel<__nv_bfloat16><<<dim3(static_cast<unsigned>(grid_x)), dim3(128), 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            signs.data_ptr<float>(),
            global_scale.data_ptr<float>(),
            reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
            reinterpret_cast<uint8_t*>(out_sf.data_ptr()),
            M, K, blocks_per_row, total_blocks
        );
    } else if (x.scalar_type() == torch::kFloat16) {
        rht128_nvfp4_quant_kernel<__half><<<dim3(static_cast<unsigned>(grid_x)), dim3(128), 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr()),
            signs.data_ptr<float>(),
            global_scale.data_ptr<float>(),
            reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
            reinterpret_cast<uint8_t*>(out_sf.data_ptr()),
            M, K, blocks_per_row, total_blocks
        );
    } else {
        TORCH_CHECK(false, "rht128_nvfp4_quant only supports bfloat16/float16");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rht128_forward", &rht128_forward, "Warp-butterfly Block-128 RHT");
    m.def("ldlq_block128_forward", &ldlq_block128_forward, "Warp-level Block-128 LDLQ");
    m.def("rtr3_gemv_forward", &rtr3_gemv_forward, "3-bit rtr3 Adaptive SMEM-LUT GEMV");
    m.def("rtr3_dequant_forward", &rtr3_dequant_forward, "3-bit rtr3 SMEM-LUT Dequant");
    m.def("rtr3_viterbi_forward", &rtr3_viterbi_forward, "40KB SMEM 12-bit/3-bit Viterbi");
    m.def("rht128_nvfp4_quant_forward", &rht128_nvfp4_quant_forward, "Fused Block-128 RHT + NVFP4 128x4 Swizzle Quant");
}
