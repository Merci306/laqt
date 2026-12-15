#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

__device__ __forceinline__ void warp_hadamard_128(float& v0, float& v1, float& v2, float& v3) {
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float sgn = (lane & d) ? -1.0f : 1.0f;
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, d);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, d);
        float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, d);
        float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, d);
        v0 = o0 + sgn * v0;
        v1 = o1 + sgn * v1;
        v2 = o2 + sgn * v2;
        v3 = o3 + sgn * v3;
    }
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    v0 *= inv_sqrt128; v1 *= inv_sqrt128; v2 *= inv_sqrt128; v3 *= inv_sqrt128;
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
__global__ void rht128_kernel(
    const scalar_t* __restrict__ X,
    const float* __restrict__ SIGNS,
    scalar_t* __restrict__ OUT,
    int K,
    int num_blocks_k
) {
    const int m = blockIdx.x;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.y * 4 + warp_in_cta;
    if (blk >= num_blocks_k) return;

    const int col = blk * 128 + lane * 4;
    const int64_t row_off = static_cast<int64_t>(m) * K + col;

    uint2 raw = *reinterpret_cast<const uint2*>(X + row_off);
    const scalar_t* s_ptr = reinterpret_cast<const scalar_t*>(&raw);
    float v0 = to_f32<scalar_t>(s_ptr[0]);
    float v1 = to_f32<scalar_t>(s_ptr[1]);
    float v2 = to_f32<scalar_t>(s_ptr[2]);
    float v3 = to_f32<scalar_t>(s_ptr[3]);

    float4 sg = *reinterpret_cast<const float4*>(SIGNS + col);
    v0 *= sg.x; v1 *= sg.y; v2 *= sg.z; v3 *= sg.w;

    warp_hadamard_128(v0, v1, v2, v3);

    uint2 out_raw;
    scalar_t* d_ptr = reinterpret_cast<scalar_t*>(&out_raw);
    d_ptr[0] = from_f32<scalar_t>(v0);
    d_ptr[1] = from_f32<scalar_t>(v1);
    d_ptr[2] = from_f32<scalar_t>(v2);
    d_ptr[3] = from_f32<scalar_t>(v3);
    *reinterpret_cast<uint2*>(OUT + row_off) = out_raw;
}

template <typename scalar_t>
__global__ void ldlq_block128_kernel(
    const float* __restrict__ W_WORK,
    const float* __restrict__ HINV_BLK,
    uint8_t* __restrict__ Q_U8,
    scalar_t* __restrict__ SCALES,
    float* __restrict__ ERR_BLK,
    int N,
    int K,
    int col_offset
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_in_cta;
    if (row >= N) return;

    const int num_groups = K >> 7;
    const int group_idx = col_offset >> 7;
    const int c0 = lane;
    const int c1 = lane + 32;
    const int c2 = lane + 64;
    const int c3 = lane + 96;

    const float* w_row = W_WORK + static_cast<int64_t>(row) * K + col_offset;
    float v0 = w_row[c0];
    float v1 = w_row[c1];
    float v2 = w_row[c2];
    float v3 = w_row[c3];

    float lmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    float lmin = fminf(fminf(v0, v1), fminf(v2, v3));
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, d));
        lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, d));
    }
    const float s_max = fmaxf(fmaxf(lmax / 7.0f, -lmin / 8.0f), 1e-8f);

    float best_err = 1e30f;
    scalar_t best_s_st = from_f32<scalar_t>(s_max);
    float best_s = fmaxf(to_f32<scalar_t>(best_s_st), 1e-8f);

    #pragma unroll
    for (int step = 0; step < 12; ++step) {
        float ratio = 0.78f + (0.22f / 11.0f) * static_cast<float>(step);
        scalar_t cand_st = from_f32<scalar_t>(s_max * ratio);
        float cand_s = fmaxf(to_f32<scalar_t>(cand_st), 1e-8f);
        float inv_s = 1.0f / cand_s;
        float q0 = fminf(fmaxf(rintf(v0 * inv_s), -8.0f), 7.0f);
        float q1 = fminf(fmaxf(rintf(v1 * inv_s), -8.0f), 7.0f);
        float q2 = fminf(fmaxf(rintf(v2 * inv_s), -8.0f), 7.0f);
        float q3 = fminf(fmaxf(rintf(v3 * inv_s), -8.0f), 7.0f);
        float e0 = v0 - q0 * cand_s;
        float e1 = v1 - q1 * cand_s;
        float e2 = v2 - q2 * cand_s;
        float e3 = v3 - q3 * cand_s;
        float err_sum = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            err_sum += __shfl_xor_sync(0xFFFFFFFFu, err_sum, d);
        }
        if (err_sum < best_err) {
            best_err = err_sum;
            best_s_st = cand_st;
            best_s = cand_s;
        }
    }
    if (lane == 0) {
        SCALES[static_cast<int64_t>(row) * num_groups + group_idx] = best_s_st;
    }

    const float inv_best_s = 1.0f / best_s;
    uint8_t* q_row = Q_U8 + static_cast<int64_t>(row) * K + col_offset;
    float* err_row = ERR_BLK + static_cast<int64_t>(row) * 128;

    for (int j = 0; j < 128; ++j) {
        const int owner_lane = j & 31;
        const int seg = j >> 5;
        float my_val = (seg == 0) ? v0 : ((seg == 1) ? v1 : ((seg == 2) ? v2 : v3));
        float w_j = __shfl_sync(0xFFFFFFFFu, my_val, owner_lane);

        float q_int = fminf(fmaxf(rintf(w_j * inv_best_s), -8.0f), 7.0f);
        float d_jj = fmaxf(__ldg(&HINV_BLK[j * 128 + j]), 1e-8f);
        float err = (w_j - q_int * best_s) / d_jj;

        if (lane == owner_lane) {
            q_row[j] = static_cast<uint8_t>(static_cast<int>(q_int) + 8);
            err_row[j] = err;
        }

        const float* h_row = HINV_BLK + j * 128;
        if (c0 > j) v0 -= err * __ldg(&h_row[c0]);
        if (c1 > j) v1 -= err * __ldg(&h_row[c1]);
        if (c2 > j) v2 -= err * __ldg(&h_row[c2]);
        if (c3 > j) v3 -= err * __ldg(&h_row[c3]);
    }
}

void rht128_forward(torch::Tensor x, torch::Tensor signs, torch::Tensor out) {
    TORCH_CHECK(x.is_cuda() && signs.is_cuda() && out.is_cuda(), "Tensors must be on CUDA");
    TORCH_CHECK(x.is_contiguous() && signs.is_contiguous() && out.is_contiguous(), "Tensors must be contiguous");
    TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(K % 128 == 0, "K must be divisible by 128");
    TORCH_CHECK(signs.numel() == K && signs.scalar_type() == torch::kFloat32, "signs must be fp32 [K]");
    TORCH_CHECK(out.sizes() == x.sizes() && out.scalar_type() == x.scalar_type(), "out mismatch");
    if (M == 0) return;

    const int num_blocks_k = static_cast<int>(K / 128);
    constexpr int WARPS_PER_CTA = 4;
    dim3 grid(static_cast<unsigned int>(M),
              static_cast<unsigned int>((num_blocks_k + WARPS_PER_CTA - 1) / WARPS_PER_CTA));
    dim3 block(32 * WARPS_PER_CTA);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());

    if (x.scalar_type() == torch::kBFloat16) {
        rht128_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            signs.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            static_cast<int>(K),
            num_blocks_k
        );
    } else if (x.scalar_type() == torch::kFloat16) {
        rht128_kernel<__half><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr()),
            signs.data_ptr<float>(),
            reinterpret_cast<__half*>(out.data_ptr()),
            static_cast<int>(K),
            num_blocks_k
        );
    } else {
        TORCH_CHECK(false, "rht128_forward only supports bfloat16 and float16");
    }
}

void ldlq_block128_forward(
    torch::Tensor w_work,
    torch::Tensor hinv_blk,
    torch::Tensor q_u8,
    torch::Tensor scales,
    torch::Tensor err_blk,
    int64_t col_offset
) {
    TORCH_CHECK(w_work.is_cuda() && hinv_blk.is_cuda() && q_u8.is_cuda() && scales.is_cuda() && err_blk.is_cuda(),
                "All tensors must be on CUDA");
    TORCH_CHECK(w_work.is_contiguous() && hinv_blk.is_contiguous() && q_u8.is_contiguous() &&
                scales.is_contiguous() && err_blk.is_contiguous(),
                "All tensors must be contiguous");
    const int N = static_cast<int>(w_work.size(0));
    const int K = static_cast<int>(w_work.size(1));
    if (N == 0) return;

    dim3 grid(static_cast<unsigned int>((N + 3) / 4));
    dim3 block(128);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(w_work.get_device());

    if (scales.scalar_type() == torch::kBFloat16) {
        ldlq_block128_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            w_work.data_ptr<float>(),
            hinv_blk.data_ptr<float>(),
            q_u8.data_ptr<uint8_t>(),
            reinterpret_cast<__nv_bfloat16*>(scales.data_ptr()),
            err_blk.data_ptr<float>(),
            N, K, static_cast<int>(col_offset)
        );
    } else if (scales.scalar_type() == torch::kFloat16) {
        ldlq_block128_kernel<__half><<<grid, block, 0, stream>>>(
            w_work.data_ptr<float>(),
            hinv_blk.data_ptr<float>(),
            q_u8.data_ptr<uint8_t>(),
            reinterpret_cast<__half*>(scales.data_ptr()),
            err_blk.data_ptr<float>(),
            N, K, static_cast<int>(col_offset)
        );
    } else {
        TORCH_CHECK(false, "scales must be bfloat16 or float16");
    }
}

void rtr3_gemv_forward(torch::Tensor x, torch::Tensor codes, torch::Tensor scales, torch::Tensor lut, torch::Tensor out);
void rtr3_dequant_forward(torch::Tensor codes, torch::Tensor scales, torch::Tensor lut, torch::Tensor w_out);
void rtr3_viterbi_forward(torch::Tensor x, torch::Tensor lut, torch::Tensor start, torch::Tensor out);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rht128_forward", &rht128_forward, "Block-128 RHT CUDA kernel (sm_86)");
    m.def("ldlq_block128_forward", &ldlq_block128_forward, "Fast Warp-Shuffle Block-128 LDLQ kernel (sm_86)");
    m.def("rtr3_gemv_forward", &rtr3_gemv_forward, "3-bit rtr3 Trellis SMEM-LUT GEMV (sm_86)");
    m.def("rtr3_dequant_forward", &rtr3_dequant_forward, "3-bit rtr3 Trellis SMEM-LUT Dequant (sm_86)");
    m.def("rtr3_viterbi_forward", &rtr3_viterbi_forward, "Fast SMEM 12-bit/3-bit Viterbi (sm_86)");
}
