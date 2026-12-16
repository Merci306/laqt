#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <utility>

static inline int get_sm_count(int dev) {
    int sm_count = 0;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    return sm_count > 0 ? sm_count : 80;
}

// ---------------------------------------------------------------------------------------------
// kernel 间调度:PDL(programmatic dependent launch,sm_90+)
//
// decode 每个线性层是 rht128 → nvfp4_mma(或 rtr3_mma)两个紧挨着的 kernel。mma 要读的权重 / scale /
// 查找表与 rht128 无关,只有激活 x 依赖它。PDL 下:
//   * rht128 一开始就 griddepcontrol.launch_dependents,允许下一个 kernel 提前上 SM;
//   * mma 先发出与上一个 kernel 无关的读(权重第一块 / 128 KB 查找表),再 griddepcontrol.wait
//     (等前一个 grid 完全结束且写入可见)之后才读 x、写输出。
// griddepcontrol.wait 在没有以 PDL 方式启动时立即返回,所以 kernel 代码不变,开关只影响启动属性。
// 开关:环境变量 LAMQ_PDL(默认 1)、LAMQ_MMA_PREFETCH(nvfp4_mma 每个 warp 多预取一块权重:
// 0 / 1 / auto,默认 auto = 只在 SM ≤ 96 的卡(Thor)且 M ≥ 4 时开 —— 实测 5090 上预取慢 ~2%,
// Thor 上 M=4/8 快 ~1.5%、M=1 慢 0.7%,见 benchmarks/bench_pdl.py);
// 测试 / 基准可用 _C.set_launch_options(pdl, prefetch) 在运行时切换(prefetch: 0/1/2=auto,-1 重读环境变量)。
// ---------------------------------------------------------------------------------------------
static int g_pdl = -1;
static int g_mma_prefetch = -1;

static inline int env_flag(const char* name, int dflt) {
    const char* e = std::getenv(name);
    return (e == nullptr || e[0] == '\0') ? dflt : (e[0] != '0');
}

static inline int env_tristate(const char* name) {  // 未设 / auto → 2,"0" → 0,其他 → 1
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0' || e[0] == 'a' || e[0] == 'A') return 2;
    return e[0] != '0';
}

static inline bool use_pdl(int dev) {
    if (g_pdl < 0) g_pdl = env_flag("LAMQ_PDL", 1);
    if (!g_pdl) return false;
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    return major >= 9;
}

static inline bool use_mma_prefetch(int dev, int M) {
    if (g_mma_prefetch < 0) g_mma_prefetch = env_tristate("LAMQ_MMA_PREFETCH");
    if (g_mma_prefetch == 2) return get_sm_count(dev) <= 96 && M >= 4;
    return g_mma_prefetch != 0;
}

void set_launch_options(int64_t pdl, int64_t mma_prefetch) {
    g_pdl = static_cast<int>(pdl);
    g_mma_prefetch = static_cast<int>(mma_prefetch);
}

std::vector<int64_t> get_launch_options() {
    if (g_pdl < 0) g_pdl = env_flag("LAMQ_PDL", 1);
    if (g_mma_prefetch < 0) g_mma_prefetch = env_tristate("LAMQ_MMA_PREFETCH");
    return {g_pdl, g_mma_prefetch};
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" :::);
#endif
}

template <typename... KArgs, typename... Args>
static void launch_k(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl,
                     Args&&... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...));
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
    // PDL:先放行下一个 kernel(它在 griddepcontrol.wait 之前只读与本 kernel 无关的数据),再等上一个 kernel
    pdl_launch_dependents();
    pdl_wait();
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

// 2b) Warp 级 Block-128 LDLQ,NVFP4 版(E2M1 + 每 16 列一个 E4M3 块 scale)
//     块 scale 在走到该块第一列时,按"已被前面误差回传更新过"的当前权重求 amax ——
//     和 GPTQ 分组量化的做法一致。量化用硬件 cvt(RNE + satfinite),与 vLLM scaled_fp4_quant 同口径。
__device__ __forceinline__ float e2m1_code_to_float(uint32_t code) {
    const uint32_t mag = code & 7u;
    const uint32_t e = mag >> 1;
    const float m = static_cast<float>(mag & 1u);
    const float v = (e == 0u) ? 0.5f * m : ldexpf(1.0f + 0.5f * m, static_cast<int>(e) - 1);
    return (code & 8u) ? -v : v;
}

__global__ void nvfp4_ldlq_block128_kernel(
    float* __restrict__ W_WORK,
    const float* __restrict__ HINV,
    uint8_t* __restrict__ Q_U8,      // [N, K] 4-bit E2M1 码(每字节一个)
    uint8_t* __restrict__ SF_U8,     // [N, K/16] E4M3 块 scale(线性布局)
    float* __restrict__ ERR_BLK,
    const float* __restrict__ GS,    // [1] weight_global_scale
    int N, int K, int col_offset
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    float* w_row = W_WORK + static_cast<int64_t>(row) * K + col_offset;
    uint8_t* q_row = Q_U8 + static_cast<int64_t>(row) * K + col_offset;
    float* e_row = ERR_BLK + static_cast<int64_t>(row) * 128;
    const float gs = __ldg(GS);

    float w[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = w_row[lane * 4 + k];

    float s_deq = 0.0f, q_scale = 0.0f;
    for (int j = 0; j < 128; ++j) {
        const int owner = j >> 2;
        const int sub = j & 3;
        if ((j & 15) == 0) {
            float a = fmaxf(fmaxf(fabsf(w[0]), fabsf(w[1])), fmaxf(fabsf(w[2]), fabsf(w[3])));
            a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 1));
            a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 2));
            const float amax = __shfl_sync(0xFFFFFFFFu, a, owner);  // owner 是该 16 列块的首个 lane
            const __nv_fp8_storage_t sf = __nv_cvt_float_to_fp8(gs * (amax / 6.0f), __NV_SATFINITE, __NV_E4M3);
            const __half_raw hr = __nv_cvt_fp8_to_halfraw(sf, __NV_E4M3);
            const float sf_deq = __half2float(*reinterpret_cast<const __half*>(&hr));
            s_deq = sf_deq / gs;
            q_scale = (sf_deq > 0.0f) ? (gs / sf_deq) : 0.0f;
            if (lane == 0) {
                SF_U8[static_cast<int64_t>(row) * (K / 16) + ((col_offset + j) >> 4)] = static_cast<uint8_t>(sf);
            }
        }
        const float w_pick = (sub == 0) ? w[0] : ((sub == 1) ? w[1] : ((sub == 2) ? w[2] : w[3]));
        const float w_j = __shfl_sync(0xFFFFFFFFu, w_pick, owner);
        const float h_jj = __ldg(HINV + j * 128 + j);

        const uint32_t code = static_cast<uint32_t>(
            __nv_cvt_float_to_fp4(w_j * q_scale, __NV_E2M1, cudaRoundNearest)) & 0xFu;
        const float wq = e2m1_code_to_float(code) * s_deq;
        const float err = (w_j - wq) / h_jj;

        if (lane == owner) {
            q_row[j] = static_cast<uint8_t>(code);
            e_row[j] = err;
            if (sub == 0) w[0] = wq;
            else if (sub == 1) w[1] = wq;
            else if (sub == 2) w[2] = wq;
            else w[3] = wq;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int c = lane * 4 + k;
            if (c > j) w[k] -= err * __ldg(HINV + j * 128 + c);
        }
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) w_row[lane * 4 + k] = w[k];
}

void nvfp4_ldlq_block128_forward(
    torch::Tensor w_work, torch::Tensor hinv_blk, torch::Tensor q_u8, torch::Tensor sf_u8,
    torch::Tensor err_blk, torch::Tensor global_scale, int64_t col_offset
) {
    TORCH_CHECK(w_work.is_cuda() && hinv_blk.is_cuda() && q_u8.is_cuda() && sf_u8.is_cuda() && err_blk.is_cuda() && global_scale.is_cuda(), "CUDA required");
    TORCH_CHECK(w_work.scalar_type() == torch::kFloat32 && hinv_blk.scalar_type() == torch::kFloat32 && global_scale.scalar_type() == torch::kFloat32, "fp32 required");
    const int N = static_cast<int>(w_work.size(0));
    const int K = static_cast<int>(w_work.size(1));
    TORCH_CHECK(K % 128 == 0 && col_offset % 128 == 0 && sf_u8.size(1) == K / 16, "K%128==0, sf [N, K/16]");
    if (N == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(w_work.get_device());
    nvfp4_ldlq_block128_kernel<<<dim3((N + 3) / 4), dim3(128), 0, stream>>>(
        w_work.data_ptr<float>(), hinv_blk.data_ptr<float>(), q_u8.data_ptr<uint8_t>(),
        sf_u8.data_ptr<uint8_t>(), err_blk.data_ptr<float>(), global_scale.data_ptr<float>(),
        N, K, static_cast<int>(col_offset));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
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

// 3b) rtr3 GEMV "成对查表" 版(Thor 这类每 block 可用 smem ≥ 136 KB 的卡)
//
// rtr3 相邻两个权重的 12-bit 状态重叠 9 bit,并起来只有 15 bit:
//   T2[i] = (LUT[i >> 3], LUT[i & 4095]),32768 项 half2 = 128 KB 常驻 smem,
// 一次 LDS 取出两个权重,LDS 次数减半。Thor 上原版 GEMV 是 LDS(随机地址 bank 冲突)瓶颈,
// 只跑到 31% 带宽;5090 每 block 最多 99 KB smem,放不下,继续用原版。
// 另外 1 个 SM 只放 1 个 CTA(128 KB),靠 PF 级寄存器预取环把在途访存撑起来。
template <typename scalar_t, int BM, int PF>
__global__ void __launch_bounds__(1024, 1) rtr3_gemv_pair_kernel(
    const scalar_t* __restrict__ X,
    const uint32_t* __restrict__ CODES,
    const __half* __restrict__ SCALES,
    const __half2* __restrict__ LUT2,     // [32768]
    scalar_t* __restrict__ OUT,
    int M, int N, int K, int WPR
) {
    extern __shared__ __align__(16) unsigned char s_raw[];
    __half2* s_lut2 = reinterpret_cast<__half2*>(s_raw);
    {
        const uint4* g4 = reinterpret_cast<const uint4*>(LUT2);
        uint4* s4 = reinterpret_cast<uint4*>(s_raw);
        for (int i = threadIdx.x; i < 8192; i += blockDim.x) s4[i] = __ldg(g4 + i);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int m_base = blockIdx.y * BM;
    const int m_cnt = min(BM, M - m_base);
    if (m_cnt <= 0) return;

    const int rel = (31 - lane) * 24;
    const int wi = rel >> 5;
    const int off = rel & 31;
    const int num_tiles = K >> 8;
    const int tail_cols = K - (num_tiles << 8);

    for (int row = blockIdx.x * nwarps + warp; row < N; row += gridDim.x * nwarps) {
        const uint32_t* rc = CODES + static_cast<int64_t>(row) * WPR;
        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

        // 第 t 个 256 列 tile 的码字从 (K - (t+1)*256)*3 bit 处开始(行内倒序存放)
        uint32_t ring[PF];
        #pragma unroll
        for (int p = 0; p < PF; ++p) {
            const int wb = ((K - (p + 1) * 256) * 3) >> 5;
            ring[p] = (p < num_tiles && lane <= 24 && (wb + lane) < WPR) ? __ldg(rc + wb + lane) : 0u;
        }

        for (int t0 = 0; t0 < num_tiles; t0 += PF) {
            #pragma unroll
            for (int p = 0; p < PF; ++p) {
                const int t = t0 + p;
                if (t < num_tiles) {
                    const uint32_t w_cur = ring[p];
                    const int tn = t + PF;
                    if (tn < num_tiles) {
                        const int wbn = ((K - (tn + 1) * 256) * 3) >> 5;
                        ring[p] = (lane <= 24 && (wbn + lane) < WPR) ? __ldg(rc + wbn + lane) : 0u;
                    }
                    const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w_cur, wi);
                    const uint32_t hi = __shfl_sync(0xFFFFFFFFu, w_cur, wi + 1);
                    const uint32_t p_lo = __funnelshift_r(lo, hi, off);
                    const uint32_t bit32 = (hi >> off) & 1u;
                    const float2 w01 = __half22float2(s_lut2[(p_lo >> 18) | (bit32 << 14)]);
                    const float2 w23 = __half22float2(s_lut2[(p_lo >> 12) & 0x7FFFu]);
                    const float2 w45 = __half22float2(s_lut2[(p_lo >> 6) & 0x7FFFu]);
                    const float2 w67 = __half22float2(s_lut2[p_lo & 0x7FFFu]);
                    const int col = t * 256 + lane * 8;
                    #pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        if (m < m_cnt) {
                            float xv[8];
                            unpack_8<scalar_t>(__ldg(reinterpret_cast<const uint4*>(
                                X + static_cast<int64_t>(m_base + m) * K + col)), xv);
                            float a = acc[m];
                            a = fmaf(w01.x, xv[0], a); a = fmaf(w01.y, xv[1], a);
                            a = fmaf(w23.x, xv[2], a); a = fmaf(w23.y, xv[3], a);
                            a = fmaf(w45.x, xv[4], a); a = fmaf(w45.y, xv[5], a);
                            a = fmaf(w67.x, xv[6], a); a = fmaf(w67.y, xv[7], a);
                            acc[m] = a;
                        }
                    }
                }
            }
        }

        if (tail_cols > 0) {  // 不足 256 列的尾巴存放在行首
            const int active_lanes = tail_cols >> 3;
            const int tile_words = (tail_cols * 3) >> 5;
            const uint32_t w_reg = (lane <= tile_words && lane < WPR) ? __ldg(rc + lane) : 0u;
            const int rel_t = (lane < active_lanes) ? ((active_lanes - 1 - lane) * 24) : 0;
            const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w_reg, rel_t >> 5);
            const uint32_t hi = __shfl_sync(0xFFFFFFFFu, w_reg, (rel_t >> 5) + 1);
            if (lane < active_lanes) {
                const int off_t = rel_t & 31;
                const uint32_t p_lo = __funnelshift_r(lo, hi, off_t);
                const uint32_t bit32 = (hi >> off_t) & 1u;
                const float2 w01 = __half22float2(s_lut2[(p_lo >> 18) | (bit32 << 14)]);
                const float2 w23 = __half22float2(s_lut2[(p_lo >> 12) & 0x7FFFu]);
                const float2 w45 = __half22float2(s_lut2[(p_lo >> 6) & 0x7FFFu]);
                const float2 w67 = __half22float2(s_lut2[p_lo & 0x7FFFu]);
                const int col = (num_tiles << 8) + lane * 8;
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < m_cnt) {
                        float xv[8];
                        unpack_8<scalar_t>(__ldg(reinterpret_cast<const uint4*>(
                            X + static_cast<int64_t>(m_base + m) * K + col)), xv);
                        float a = acc[m];
                        a = fmaf(w01.x, xv[0], a); a = fmaf(w01.y, xv[1], a);
                        a = fmaf(w23.x, xv[2], a); a = fmaf(w23.y, xv[3], a);
                        a = fmaf(w45.x, xv[4], a); a = fmaf(w45.y, xv[5], a);
                        a = fmaf(w67.x, xv[6], a); a = fmaf(w67.y, xv[7], a);
                        acc[m] = a;
                    }
                }
            }
        }

        const float sc = __half2float(__ldg(SCALES + row));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float v = acc[m];
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
            if (lane == m && m < m_cnt) OUT[static_cast<int64_t>(m_base + m) * N + row] = from_f32<scalar_t>(v * sc);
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
    const int dev = x.get_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    const bool pdl = use_pdl(dev);
    const dim3 grid(static_cast<unsigned>(grid_x));

    if (x.scalar_type() == torch::kBFloat16) {
        launch_k(rht128_warp_kernel<__nv_bfloat16>, grid, dim3(128), 0, stream, pdl,
                 reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), signs.data_ptr<float>(),
                 reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), total_blocks, blocks_per_row, K);
    } else if (x.scalar_type() == torch::kFloat16) {
        launch_k(rht128_warp_kernel<__half>, grid, dim3(128), 0, stream, pdl,
                 reinterpret_cast<const __half*>(x.data_ptr()), signs.data_ptr<float>(),
                 reinterpret_cast<__half*>(out.data_ptr()), total_blocks, blocks_per_row, K);
    } else {
        TORCH_CHECK(false, "rht128 only supports bfloat16/float16");
    }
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

template <typename scalar_t, int BM>
static void launch_rtr3_pair(
    const scalar_t* x, const uint32_t* c, const __half* s, const __half2* lut2, scalar_t* o,
    int M, int N, int K, int WPR, int sm_count, cudaStream_t stream
) {
    constexpr int PF = 4;
    constexpr int SMEM = 32768 * 4;
    static bool configured = false;
    if (!configured) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(rtr3_gemv_pair_kernel<scalar_t, BM, PF>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        configured = true;
    }
    const dim3 grid(static_cast<unsigned>(std::min(sm_count, (N + 31) / 32)), static_cast<unsigned>((M + BM - 1) / BM));
    rtr3_gemv_pair_kernel<scalar_t, BM, PF><<<grid, dim3(1024), SMEM, stream>>>(x, c, s, lut2, o, M, N, K, WPR);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
static void dispatch_rtr3_pair(
    const scalar_t* x, const uint32_t* c, const __half* s, const __half2* lut2, scalar_t* o,
    int M, int N, int K, int WPR, int sm_count, cudaStream_t stream
) {
    if (M == 1) launch_rtr3_pair<scalar_t, 1>(x, c, s, lut2, o, M, N, K, WPR, sm_count, stream);
    else if (M == 2) launch_rtr3_pair<scalar_t, 2>(x, c, s, lut2, o, M, N, K, WPR, sm_count, stream);
    else if (M <= 4) launch_rtr3_pair<scalar_t, 4>(x, c, s, lut2, o, M, N, K, WPR, sm_count, stream);
    else launch_rtr3_pair<scalar_t, 8>(x, c, s, lut2, o, M, N, K, WPR, sm_count, stream);
}

void rtr3_gemv_pair_forward(
    torch::Tensor x, torch::Tensor codes, torch::Tensor scales, torch::Tensor lut2, torch::Tensor out
) {
    TORCH_CHECK(x.is_cuda() && codes.is_cuda() && scales.is_cuda() && lut2.is_cuda() && out.is_cuda(), "CUDA required");
    TORCH_CHECK(x.is_contiguous() && codes.is_contiguous() && scales.is_contiguous() && lut2.is_contiguous() && out.is_contiguous(), "Contiguous required");
    TORCH_CHECK(lut2.scalar_type() == torch::kFloat16 && lut2.numel() == 32768 * 2, "lut2 must be fp16 [32768, 2]");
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
    const __half2* l_ptr = reinterpret_cast<const __half2*>(lut2.data_ptr());
    if (x.scalar_type() == torch::kBFloat16) {
        dispatch_rtr3_pair<__nv_bfloat16>(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), c_ptr, s_ptr, l_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, N, K, WPR, sm_count, stream);
    } else if (x.scalar_type() == torch::kFloat16) {
        dispatch_rtr3_pair<__half>(reinterpret_cast<const __half*>(x.data_ptr()), c_ptr, s_ptr, l_ptr,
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

// 7) NVFP4 W4A16 decode GEMV(M 很小时替代 "激活量化 + cutlass FP4 GEMM")
//
// 直接读 cutlass 的 128x4 swizzle 权重 scale,不需要第二份线性布局的 scale:
//   swizzle 偏移 = ((r_tile * K/64 + k_tile) << 9) + (r_inner << 4) + (r_sub << 2) + k_inner,
//   行号 row = r_tile*128 + r_sub*32 + r_inner。
// 所以 r_inner 相同、r_sub = 0..3 的 4 行,在每个 k_tile(64 列 = 4 个 16 元素块)上的 scale
// 正好是连续 16 字节,一个 uint4 读完。于是:
//   * 1 个 warp 负责这 4 行,lane 负责 1 个 k_tile(每行 32 字节权重,2 个 uint4)。
//   * 激活 x 在这 4 行之间复用,x 的读取量和权重读取量相当,而不是 4 倍。
//   * CTA = 8 warp = RI 个 r_inner × KS 路 K 切分(RI*KS = 8),RI 越小 CTA 越多,给 N 小、K 大的层用。
// 激活保持 bf16/fp16(不量化,W4A16),乘加与累加全程 fp32。
__device__ __forceinline__ void dec_fp4x8(uint32_t w, float (&f)[8]) {
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(
            static_cast<__nv_fp4x2_storage_t>((w >> (8 * b)) & 0xFFu), __NV_E2M1);
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&hr));
        f[2 * b] = v.x;      // 低 4 bit = 偶数号元素(与 vLLM scaled_fp4_quant 的打包一致)
        f[2 * b + 1] = v.y;
    }
}

__device__ __forceinline__ float dec_e4m3(uint32_t byte) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(byte & 0xFFu), __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}

template <typename scalar_t, int BM, int RI>
__global__ void __launch_bounds__(256) nvfp4_gemv_kernel(
    const scalar_t* __restrict__ X,      // [M, K]
    const uint8_t* __restrict__ W,       // [N, K/2],低 nibble 在前
    const uint8_t* __restrict__ SF,      // cutlass swizzle: [N_pad/128][K/64][32][4][4] 个 E4M3
    const float* __restrict__ WSCALE,    // [1],= 1 / weight_global_scale
    scalar_t* __restrict__ OUT,          // [M, N]
    int M, int N, int K
) {
    constexpr int KS = 8 / RI;
    constexpr int GROUPS = 32 / RI;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ri = warp % RI;
    const int ks = warp / RI;
    const int tile = blockIdx.x / GROUPS;
    const int r_inner = (blockIdx.x % GROUPS) * RI + ri;
    const int m0 = blockIdx.y * BM;
    const int m_cnt = min(BM, M - m0);
    const int nkt = K >> 6;
    const int64_t row_bytes = K >> 1;

    int rows[4];
    bool valid[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        rows[s] = tile * 128 + s * 32 + r_inner;
        valid[s] = rows[s] < N;
    }
    const uint8_t* sfp = SF + ((static_cast<int64_t>(tile) * nkt) << 9) + (r_inner << 4);

    float acc[4][BM];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[s][m] = 0.0f;
    }

    for (int kt = ks * 32 + lane; kt < nkt; kt += 32 * KS) {
        const uint4 sf4 = __ldg(reinterpret_cast<const uint4*>(sfp + (static_cast<int64_t>(kt) << 9)));
        const uint32_t sfw[4] = {sf4.x, sf4.y, sf4.z, sf4.w};
        uint4 wq[4][2];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (valid[s]) {
                const uint4* p = reinterpret_cast<const uint4*>(W + rows[s] * row_bytes + (kt << 5));
                wq[s][0] = __ldg(p);
                wq[s][1] = __ldg(p + 1);
            } else {
                wq[s][0] = make_uint4(0u, 0u, 0u, 0u);
                wq[s][1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            float wf[4][16];
            float sc[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 q = wq[s][blk >> 1];
                const uint32_t w0 = (blk & 1) ? q.z : q.x;
                const uint32_t w1 = (blk & 1) ? q.w : q.y;
                float lo[8], hi[8];
                dec_fp4x8(w0, lo);
                dec_fp4x8(w1, hi);
                #pragma unroll
                for (int e = 0; e < 8; ++e) { wf[s][e] = lo[e]; wf[s][8 + e] = hi[e]; }
                sc[s] = dec_e4m3(sfw[s] >> (8 * blk));
            }
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_cnt) {
                    const scalar_t* xp = X + static_cast<int64_t>(m0 + m) * K + (kt << 6) + (blk << 4);
                    float xa[8], xb[8];
                    unpack_8<scalar_t>(__ldg(reinterpret_cast<const uint4*>(xp)), xa);
                    unpack_8<scalar_t>(__ldg(reinterpret_cast<const uint4*>(xp) + 1), xb);
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        float p0 = 0.0f, p1 = 0.0f;
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            p0 = fmaf(wf[s][e], xa[e], p0);
                            p1 = fmaf(wf[s][8 + e], xb[e], p1);
                        }
                        acc[s][m] = fmaf(p0 + p1, sc[s], acc[s][m]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float v = acc[s][m];
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
            acc[s][m] = v;
        }
    }

    const float wscale = __ldg(WSCALE);
    if constexpr (KS == 1) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (lane == s * BM + m && valid[s] && m < m_cnt) {
                    OUT[static_cast<int64_t>(m0 + m) * N + rows[s]] = from_f32<scalar_t>(acc[s][m] * wscale);
                }
            }
        }
    } else {
        __shared__ float s_red[KS][RI][4 * BM];
        if (lane == 0) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                #pragma unroll
                for (int m = 0; m < BM; ++m) s_red[ks][ri][s * BM + m] = acc[s][m];
            }
        }
        __syncthreads();
        if (ks == 0 && lane < 4 * BM) {
            const int s = lane / BM;
            const int m = lane % BM;
            float v = 0.0f;
            #pragma unroll
            for (int p = 0; p < KS; ++p) v += s_red[p][ri][lane];
            if (rows[s] < N && m < m_cnt) {
                OUT[static_cast<int64_t>(m0 + m) * N + rows[s]] = from_f32<scalar_t>(v * wscale);
            }
        }
    }
}

template <typename scalar_t, int BM, int RI>
static void launch_nvfp4_gemv(
    const scalar_t* x, const uint8_t* w, const uint8_t* sf, const float* ws, scalar_t* o,
    int M, int N, int K, cudaStream_t stream
) {
    const int tiles = (N + 127) / 128;
    dim3 grid(static_cast<unsigned>(tiles * (32 / RI)), static_cast<unsigned>((M + BM - 1) / BM));
    nvfp4_gemv_kernel<scalar_t, BM, RI><<<grid, dim3(256), 0, stream>>>(x, w, sf, ws, o, M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t, int BM>
static void dispatch_nvfp4_gemv_ri(
    int ri, const scalar_t* x, const uint8_t* w, const uint8_t* sf, const float* ws, scalar_t* o,
    int M, int N, int K, cudaStream_t stream
) {
    if (ri >= 8) launch_nvfp4_gemv<scalar_t, BM, 8>(x, w, sf, ws, o, M, N, K, stream);
    else if (ri >= 4) launch_nvfp4_gemv<scalar_t, BM, 4>(x, w, sf, ws, o, M, N, K, stream);
    else launch_nvfp4_gemv<scalar_t, BM, 2>(x, w, sf, ws, o, M, N, K, stream);
}

// RI 选择:CTA 数 = ceil(N/128) * (32/RI) * ceil(M/BM)。优先 RI=8(K 不切分),
// CTA 不够铺满 2 轮 SM 时才切 K;切 K 的前提是每路至少有 32 个 k_tile 可分。
static int pick_nvfp4_ri(int M, int N, int K, int BM, int sm_count) {
    const int tiles = (N + 127) / 128;
    const int gy = (M + BM - 1) / BM;
    const int nkt = K / 64;
    const int want = 2 * sm_count;
    if (tiles * 4 * gy >= want || nkt < 64) return 8;
    if (tiles * 8 * gy >= want || nkt < 128) return 4;
    return 2;
}

template <typename scalar_t>
static void dispatch_nvfp4_gemv(
    int ri, const scalar_t* x, const uint8_t* w, const uint8_t* sf, const float* ws, scalar_t* o,
    int M, int N, int K, int sm_count, cudaStream_t stream
) {
    const int BM = (M <= 1) ? 1 : (M <= 2) ? 2 : (M <= 4) ? 4 : 8;
    if (ri <= 0) ri = pick_nvfp4_ri(M, N, K, BM, sm_count);
    switch (BM) {
        case 1: dispatch_nvfp4_gemv_ri<scalar_t, 1>(ri, x, w, sf, ws, o, M, N, K, stream); break;
        case 2: dispatch_nvfp4_gemv_ri<scalar_t, 2>(ri, x, w, sf, ws, o, M, N, K, stream); break;
        case 4: dispatch_nvfp4_gemv_ri<scalar_t, 4>(ri, x, w, sf, ws, o, M, N, K, stream); break;
        default: dispatch_nvfp4_gemv_ri<scalar_t, 8>(ri, x, w, sf, ws, o, M, N, K, stream); break;
    }
}

void nvfp4_gemv_forward(
    torch::Tensor x, torch::Tensor qweight, torch::Tensor scales_swz, torch::Tensor w_inv_gs,
    torch::Tensor out, int64_t ri
) {
    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scales_swz.is_cuda() && w_inv_gs.is_cuda() && out.is_cuda(), "CUDA required");
    TORCH_CHECK(x.is_contiguous() && qweight.is_contiguous() && scales_swz.is_contiguous() && out.is_contiguous(), "Contiguous required");
    TORCH_CHECK(x.dim() == 2 && qweight.dim() == 2, "x: [M, K], qweight: [N, K/2]");
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(qweight.size(0));
    TORCH_CHECK(K % 64 == 0 && qweight.size(1) == K / 2 && qweight.element_size() == 1, "qweight must be uint8 [N, K/2], K%64==0");
    const int64_t N_pad = (static_cast<int64_t>(N) + 127) / 128 * 128;
    TORCH_CHECK(scales_swz.numel() == N_pad * (K / 16) && scales_swz.element_size() == 1, "scales must be swizzled [N_pad, K/16] fp8");
    TORCH_CHECK(w_inv_gs.scalar_type() == torch::kFloat32 && w_inv_gs.numel() >= 1, "w_inv_gs must be float32 [1]");
    TORCH_CHECK(out.size(0) == M && out.size(1) == N && out.scalar_type() == x.scalar_type(), "out must be [M, N] with x.dtype");
    if (M == 0 || N == 0) return;

    const int dev = x.get_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    const int sm_count = get_sm_count(dev);
    const uint8_t* w_ptr = reinterpret_cast<const uint8_t*>(qweight.data_ptr());
    const uint8_t* sf_ptr = reinterpret_cast<const uint8_t*>(scales_swz.data_ptr());
    const float* ws_ptr = w_inv_gs.data_ptr<float>();
    const int ri_i = static_cast<int>(ri);
    if (x.scalar_type() == torch::kBFloat16) {
        dispatch_nvfp4_gemv<__nv_bfloat16>(ri_i,
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), w_ptr, sf_ptr, ws_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, N, K, sm_count, stream);
    } else if (x.scalar_type() == torch::kFloat16) {
        dispatch_nvfp4_gemv<__half>(ri_i,
            reinterpret_cast<const __half*>(x.data_ptr()), w_ptr, sf_ptr, ws_ptr,
            reinterpret_cast<__half*>(out.data_ptr()), M, N, K, sm_count, stream);
    } else {
        TORCH_CHECK(false, "nvfp4_gemv only supports bfloat16/float16");
    }
}

// 8) NVFP4 W4A16 小 batch GEMM(M <= 16),走 mma.sync 张量核
//
// * 权重 e2m1 × E4M3 块 scale 最多 6 个有效位,在 f16 / bf16 里都是精确的,所以先解码再乘 scale,
//   A 操作数就是"精确的反量化权重";激活 x 原样(bf16/fp16)做 B 操作数,fp32 累加 —— 与 W4A16 GEMV 同一数值。
// * K 维置换:点积对 K 的任意置换不变。m16n8k16 里 lane(g,t) 的逻辑列是 {2t,2t+1,2t+8,2t+9},
//   把它映射到物理列 {t*32+4j .. t*32+4j+3}(第 j 步),于是每个 lane 每 128 列只需一个
//   16 字节的连续权重读取 + 一段 64 字节的连续 x 读取,不需要离线重排权重。
// * 一个 CTA = 8 warp,共同负责 16 行(4 个 r_sub × 4 个相邻 r_inner,在 swizzle 布局里正好是连续 64 字节
//   的 scale),warp 之间切 K,最后在 smem 里归约。CTA 数 = N/16 × (M>8 ? 不变),足够铺满 170 个 SM。
template <typename scalar_t>
__device__ __forceinline__ uint32_t f16x2_to_op(uint32_t h);

template <>
__device__ __forceinline__ uint32_t f16x2_to_op<__half>(uint32_t h) { return h; }

template <>
__device__ __forceinline__ uint32_t f16x2_to_op<__nv_bfloat16>(uint32_t h) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);  // 6 个有效位,精确
    return *reinterpret_cast<const uint32_t*>(&b);
}

template <typename scalar_t>
__device__ __forceinline__ void mma_16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1);

template <>
__device__ __forceinline__ void mma_16816<__nv_bfloat16>(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                         uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <>
__device__ __forceinline__ void mma_16816<__half>(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                  uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 权重 / scale 只读一次,不进 L1(L1::no_allocate),把 L1 留给被 16 行反复复用的激活 x。
// M=16 时 x = 16×K bf16(K=3584 时 114 KB),不加这个提示会被流式权重挤出 L1,改从 L2 反复读。
__device__ __forceinline__ uint4 ldg_stream_u4(const void* p) {
    uint4 r;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint16_t ldg_stream_u16(const void* p) {
    uint16_t r;
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];\n" : "=h"(r) : "l"(p));
    return r;
}

// 2 个 e2m1(1 字节)→ f16x2,再乘 f16x2 的块 scale(精确)
__device__ __forceinline__ uint32_t dec_fp4x2_scaled(uint32_t byte, __half2 s) {
    const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte & 0xFFu), __NV_E2M1);
    const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&hr), s);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// PF:每个 warp 在算第 ch 块时已经发出第 ch+8 块的权重读(寄存器双缓冲),一个 warp 同时有两块在路上。
// 第一块权重在 griddepcontrol.wait 之前发出,PDL 启动时与上一个 kernel(rht128)重叠。
template <typename scalar_t, int NT, bool PF>
__global__ void __launch_bounds__(256) nvfp4_mma_kernel(
    const scalar_t* __restrict__ X,      // [M, K]
    const uint8_t* __restrict__ W,       // [N, K/2]
    const uint8_t* __restrict__ SF,      // cutlass swizzle
    const float* __restrict__ WSCALE,    // [1] = 1 / weight_global_scale
    const scalar_t* __restrict__ BIAS,   // [N] 或 nullptr:尾声融合(epilogue fusion)的 bias
    scalar_t* __restrict__ OUT,          // [M, N]
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x >> 3;               // 128 行一个 swizzle tile,里面 8 个 CTA
    const int a_base = (blockIdx.x & 7) << 2;       // 本 CTA 的 4 个相邻 r_inner
    const int nkt = K >> 6;
    const int nchunk = K >> 7;
    const int64_t row_bytes = K >> 1;

    // mma 的第 g 行 / 第 g+8 行 → 真实行号(4 个 r_sub × 4 个 r_inner)
    const int rs = g & 3;
    const int ri_a = a_base + (g >> 2);
    const int ri_b = ri_a + 2;
    const int row_a = tile * 128 + rs * 32 + ri_a;
    const int row_b = tile * 128 + rs * 32 + ri_b;
    const bool va = row_a < N;
    const bool vb = row_b < N;
    const uint8_t* wa_p = W + static_cast<int64_t>(row_a) * row_bytes + (t << 4);
    const uint8_t* wb_p = W + static_cast<int64_t>(row_b) * row_bytes + (t << 4);
    const uint8_t* sf_tile = SF + ((static_cast<int64_t>(tile) * nkt) << 9);
    const int sfa_off = (ri_a << 4) + (rs << 2) + ((t & 1) << 1);
    const int sfb_off = (ri_b << 4) + (rs << 2) + ((t & 1) << 1);

    // B 操作数:lane 的 token 是 g(和 g+8),每 128 列读 32 个连续元素
    const bool vx0 = g < M;
    const bool vx1 = (NT > 1) && (g + 8 < M);
    const scalar_t* x0_p = X + static_cast<int64_t>(g) * K + (t << 5);
    const scalar_t* x1_p = X + static_cast<int64_t>(g + 8) * K + (t << 5);

    float c[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) c[n][i] = 0.0f;
    }

    // 注意(阶段 5 寄存器分析):不要对这些 uint4 取地址再按下标读(&wa → uint32_t*)。它们在循环里被重新赋值
    // (双缓冲),取了地址的变量 nvcc 会放进本地内存栈帧(cuobjdump 显示 STACK:8),tests/test_ir.py 会报出来。
    // 所以按值返回结构体、按分量取字(u4_word 的下标在展开后是常数,选择会被折叠掉)。
    struct WChunk { uint4 a, b; uint16_t sa, sb; };
    auto load_w = [&](int chx) -> WChunk {
        WChunk r;
        r.a = va ? ldg_stream_u4(wa_p + (chx << 6)) : make_uint4(0u, 0u, 0u, 0u);
        r.b = vb ? ldg_stream_u4(wb_p + (chx << 6)) : make_uint4(0u, 0u, 0u, 0u);
        const int kt = (chx << 1) + (t >> 1);
        r.sa = va ? ldg_stream_u16(sf_tile + (static_cast<int64_t>(kt) << 9) + sfa_off) : 0;
        r.sb = vb ? ldg_stream_u16(sf_tile + (static_cast<int64_t>(kt) << 9) + sfb_off) : 0;
        return r;
    };
    auto u4_word = [](const uint4& v, int i) -> uint32_t { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; };

    // 与上一个 kernel 无关:先把第一块权重 / scale 的读发出去,再等 rht128 写完 x
    WChunk cur = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), 0, 0};
    if (warp < nchunk) cur = load_w(warp);
    pdl_wait();

    for (int ch = warp; ch < nchunk; ch += 8) {
        WChunk nxt = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), 0, 0};
        if constexpr (PF) {
            if (ch + 8 < nchunk) nxt = load_w(ch + 8);
        }
        const __half2_raw sa_hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(cur.sa), __NV_E4M3);
        const __half2_raw sb_hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(cur.sb), __NV_E4M3);
        const __half2 sa = *reinterpret_cast<const __half2*>(&sa_hr);
        const __half2 sb = *reinterpret_cast<const __half2*>(&sb_hr);
        const __half2 sa0 = __low2half2(sa), sa1 = __high2half2(sa);
        const __half2 sb0 = __low2half2(sb), sb1 = __high2half2(sb);

        uint4 xr0[4], xr1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            xr0[i] = vx0 ? __ldg(reinterpret_cast<const uint4*>(x0_p + (ch << 7)) + i) : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (NT > 1) {
                xr1[i] = vx1 ? __ldg(reinterpret_cast<const uint4*>(x1_p + (ch << 7)) + i) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const uint32_t* x0_w = reinterpret_cast<const uint32_t*>(xr0);
        const uint32_t* x1_w = reinterpret_cast<const uint32_t*>(xr1);

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            // 第 j 步:物理元素 4j..4j+3 = 字节 2j、2j+1;所在 16 元素块 = 2t + (j>>2)
            const __half2 s_a = (j < 4) ? sa0 : sa1;
            const __half2 s_b = (j < 4) ? sb0 : sb1;
            const uint32_t wa16 = u4_word(cur.a, j >> 1) >> ((j & 1) << 4);
            const uint32_t wb16 = u4_word(cur.b, j >> 1) >> ((j & 1) << 4);
            const uint32_t a0 = f16x2_to_op<scalar_t>(dec_fp4x2_scaled(wa16, s_a));
            const uint32_t a2 = f16x2_to_op<scalar_t>(dec_fp4x2_scaled(wa16 >> 8, s_a));
            const uint32_t a1 = f16x2_to_op<scalar_t>(dec_fp4x2_scaled(wb16, s_b));
            const uint32_t a3 = f16x2_to_op<scalar_t>(dec_fp4x2_scaled(wb16 >> 8, s_b));
            mma_16816<scalar_t>(c[0], a0, a1, a2, a3, x0_w[2 * j], x0_w[2 * j + 1]);
            if constexpr (NT > 1) mma_16816<scalar_t>(c[1], a0, a1, a2, a3, x1_w[2 * j], x1_w[2 * j + 1]);
        }
        if constexpr (PF) {
            cur = nxt;
        } else {
            if (ch + 8 < nchunk) cur = load_w(ch + 8);
        }
    }

    // 8 个 warp 的部分和在 smem 里归约。D 片段:c0/c1 = (行 g, token 2t/2t+1),c2/c3 = (行 g+8, ...)
    __shared__ float s_red[8][NT][16][8];
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        s_red[warp][n][g][2 * t] = c[n][0];
        s_red[warp][n][g][2 * t + 1] = c[n][1];
        s_red[warp][n][g + 8][2 * t] = c[n][2];
        s_red[warp][n][g + 8][2 * t + 1] = c[n][3];
    }
    __syncthreads();
    const float wscale = __ldg(WSCALE);
    for (int idx = threadIdx.x; idx < NT * 128; idx += 256) {
        const int n = idx >> 7;
        const int r = (idx >> 3) & 15;
        const int col = idx & 7;
        const int m = n * 8 + col;
        const int rr = (r < 8) ? r : (r - 8);
        const int row = tile * 128 + (rr & 3) * 32 + a_base + (rr >> 2) + ((r < 8) ? 0 : 2);
        if (m < M && row < N) {
            float v = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) v += s_red[w][n][r][col];
            v *= wscale;
            // bias 在 fp32 里加完再取整一次;原来是 GEMM 输出先取整到 bf16、Inductor 再单独起一个 kernel 加 bias
            if (BIAS != nullptr) v += to_f32<scalar_t>(BIAS[row]);
            OUT[static_cast<int64_t>(m) * N + row] = from_f32<scalar_t>(v);
        }
    }
}

// 8b) nvfp4 小 M 的"行切分 + 跨 CTA 切 K"版本(修 5090 上 batch 9–16 的断崖)
//
// 上面的 nvfp4_mma_kernel:一个 CTA 只算 16 行输出,8 个 warp 沿 K 切分,所以每个 CTA 都要把整段 x(M×K)读一遍,
// x 的读取量 = 权重字节 × 2M / (16 × 0.5625):M=8 时 1.8 倍、M=16 时 3.6 倍。M ≤ 8 时 x(K=3584 是 57 KB)
// 放得进 L1、被同一 SM 上的 CTA 共享;M=16 时 114 KB 放不进,每个 CTA 都从 L2 重读 —— 5090 上 gate_up 48 → 121 µs。
// 这里换分块:
//   * 一个 CTA = 一个 128 行的 swizzle tile(blockIdx.x),8 个 warp 各算其中 16 行(warp w 对应原 kernel 里
//     tile 内第 w 个 CTA 的行),共用同一段 K —— x 被 8 个 warp 复用,读取量降到 1/8,而且一段 K 的 x 放得进 L1;
//   * K 再切成 S = gridDim.y 段,让 qkv / o / down 这种 N 小的层也有足够多的 CTA;
//   * S > 1 时各段把 fp32 部分和写进工作区 WS[S][N_pad][16],最后一个到达的 CTA(按 tile 原子计数)
//     按固定顺序 s = 0..S-1 求和、乘 scale、加 bias、写回,再把计数清零 —— 结果确定(不用浮点原子加),
//     CUDA Graph 回放安全(工作区 / 计数器在加载时一次分配,见 nvfp4_rs_reserve)。
//   * 每个 warp 用深度为 P(1 / 2)的寄存器环形缓冲预取权重。
// 实测(benchmarks/bench_rs.py):5090 上 M=16 的 28 层合计 3.42 ms(cutlass W4A4 4.74 ms、原 kernel 6.28 ms),
// 但 gate_up 只到 ~70% 带宽(原 kernel 在 M=8 时 93%),M ≤ 8 时也比原 kernel 慢 —— 预取深度 1/2/4、切 K 段数都改变不了,
// 瓶颈在这种分块本身(CTA 少、每个 SM 只有 1–2 个),没有查清,所以只在 M = 9..16 用它。
// Thor 上它在所有 M 都不如 cutlass(Thor 的 cutlass FP4 在 M=16 已到 87–94% 带宽,本来就没有断崖),不用。
static constexpr int RS_MAX_SPLITS = 16;

template <typename scalar_t, int NT, int P>
__global__ void __launch_bounds__(256) nvfp4_mma_rs_kernel(
    const scalar_t* __restrict__ X,      // [M, K]
    const uint8_t* __restrict__ W,       // [N, K/2]
    const uint8_t* __restrict__ SF,      // cutlass swizzle
    const float* __restrict__ WSCALE,    // [1]
    const scalar_t* __restrict__ BIAS,   // [N] 或 nullptr
    scalar_t* __restrict__ OUT,          // [M, N]
    float* __restrict__ WS,              // [S, N_pad, 16](S > 1 时)
    int* __restrict__ CNT,               // [N_pad / 128](S > 1 时,调用前后都是 0)
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int split = blockIdx.y;
    const int S = gridDim.y;
    const int a_base = warp << 2;
    const int nkt = K >> 6;
    const int nchunk = K >> 7;
    const int ch0 = (split * nchunk) / S;
    const int ch1 = ((split + 1) * nchunk) / S;
    const int64_t row_bytes = K >> 1;

    const int rs = g & 3;
    const int ri_a = a_base + (g >> 2);
    const int ri_b = ri_a + 2;
    const int row_a = tile * 128 + rs * 32 + ri_a;
    const int row_b = tile * 128 + rs * 32 + ri_b;
    const bool va = row_a < N;
    const bool vb = row_b < N;
    const uint8_t* wa_p = W + static_cast<int64_t>(row_a) * row_bytes + (t << 4);
    const uint8_t* wb_p = W + static_cast<int64_t>(row_b) * row_bytes + (t << 4);
    const uint8_t* sf_tile = SF + ((static_cast<int64_t>(tile) * nkt) << 9);
    const int sfa_off = (ri_a << 4) + (rs << 2) + ((t & 1) << 1);
    const int sfb_off = (ri_b << 4) + (rs << 2) + ((t & 1) << 1);

    const bool vx0 = g < M;
    const bool vx1 = (NT > 1) && (g + 8 < M);
    const scalar_t* x0_p = X + static_cast<int64_t>(g) * K + (t << 5);
    const scalar_t* x1_p = X + static_cast<int64_t>(g + 8) * K + (t << 5);

    float c[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) c[n][i] = 0.0f;
    }

    struct WChunk { uint4 a, b; uint16_t sa, sb; };
    auto load_w = [&](int chx) -> WChunk {
        WChunk r;
        r.a = va ? ldg_stream_u4(wa_p + (chx << 6)) : make_uint4(0u, 0u, 0u, 0u);
        r.b = vb ? ldg_stream_u4(wb_p + (chx << 6)) : make_uint4(0u, 0u, 0u, 0u);
        const int kt = (chx << 1) + (t >> 1);
        r.sa = va ? ldg_stream_u16(sf_tile + (static_cast<int64_t>(kt) << 9) + sfa_off) : 0;
        r.sb = vb ? ldg_stream_u16(sf_tile + (static_cast<int64_t>(kt) << 9) + sfb_off) : 0;
        return r;
    };
    auto u4_word = [](const uint4& v, int i) -> uint32_t { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; };

    // 一块 128 列:读 x(8 个 warp 读同一段,L1 命中)、解码 FP4 权重、8 步 mma
    auto process = [&](const WChunk& w, int ch) {
        const __half2_raw sa_hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w.sa), __NV_E4M3);
        const __half2_raw sb_hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w.sb), __NV_E4M3);
        const __half2 sa = *reinterpret_cast<const __half2*>(&sa_hr);
        const __half2 sb = *reinterpret_cast<const __half2*>(&sb_hr);
        const __half2 sa0 = __low2half2(sa), sa1 = __high2half2(sa);
        const __half2 sb0 = __low2half2(sb), sb1 = __high2half2(sb);
        uint4 xr0[4], xr1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            xr0[i] = vx0 ? __ldg(reinterpret_cast<const uint4*>(x0_p + (ch << 7)) + i) : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (NT > 1) {
                xr1[i] = vx1 ? __ldg(reinterpret_cast<const uint4*>(x1_p + (ch << 7)) + i) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const uint32_t* x0_w = reinterpret_cast<const uint32_t*>(xr0);
        const uint32_t* x1_w = reinterpret_cast<const uint32_t*>(xr1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const __half2 s_a = (j < 4) ? sa0 : sa1;
            const __half2 s_b = (j < 4) ? sb0 : sb1;
            const uint32_t wa16 = u4_word(w.a, j >> 1) >> ((j & 1) << 4);
            const uint32_t wb16 = u4_word(w.b, j >> 1) >> ((j & 1) << 4);
            const uint32_t a0 = f16x2_to_op<scalar_t>(dec_fp4x2_scaled(wa16, s_a));
            const uint32_t a2 = f16x2_to_op<scalar_t>(dec_fp4x2_scaled(wa16 >> 8, s_a));
            const uint32_t a1 = f16x2_to_op<scalar_t>(dec_fp4x2_scaled(wb16, s_b));
            const uint32_t a3 = f16x2_to_op<scalar_t>(dec_fp4x2_scaled(wb16 >> 8, s_b));
            mma_16816<scalar_t>(c[0], a0, a1, a2, a3, x0_w[2 * j], x0_w[2 * j + 1]);
            if constexpr (NT > 1) mma_16816<scalar_t>(c[1], a0, a1, a2, a3, x1_w[2 * j], x1_w[2 * j + 1]);
        }
    };

    // 深度 P 的寄存器环形缓冲:前 P 块的读在 griddepcontrol.wait 之前就发出去;
    // buf[p] 的下标在展开后是常数,留在寄存器里(tests/test_ir.py 检查无栈帧)
    const WChunk zero_w = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), 0, 0};
    WChunk buf[P];
    #pragma unroll
    for (int p = 0; p < P; ++p) buf[p] = (ch0 + p < ch1) ? load_w(ch0 + p) : zero_w;
    pdl_wait();

    for (int base = ch0; base < ch1; base += P) {
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            const int ch = base + p;
            if (ch < ch1) {
                process(buf[p], ch);
                if (ch + P < ch1) buf[p] = load_w(ch + P);
            }
        }
    }

    // D 片段:c[n][0/1] = (行 row_a, token n*8+2t / +1),c[n][2/3] = (行 row_b, 同上);每个 warp 的行互不重叠,不用跨 warp 归约
    const float wscale = __ldg(WSCALE);
    if (S == 1) {
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = (i < 2) ? row_a : row_b;
                const int m = n * 8 + 2 * t + (i & 1);
                if (m < M && row < N) {
                    float v = c[n][i] * wscale;
                    if (BIAS != nullptr) v += to_f32<scalar_t>(BIAS[row]);
                    OUT[static_cast<int64_t>(m) * N + row] = from_f32<scalar_t>(v);
                }
            }
        }
        return;
    }

    const int64_t split_stride = static_cast<int64_t>(gridDim.x) * 128 * 16;
    float* ws = WS + split * split_stride;
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int m = n * 8 + 2 * t;
        *reinterpret_cast<float2*>(ws + static_cast<int64_t>(row_a) * 16 + m) = make_float2(c[n][0], c[n][1]);
        *reinterpret_cast<float2*>(ws + static_cast<int64_t>(row_b) * 16 + m) = make_float2(c[n][2], c[n][3]);
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (threadIdx.x == 0) s_last = (atomicAdd(CNT + tile, 1) == S - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    // 最后到达的 CTA:先把 S 段部分和全部读进寄存器(__ldcg 绕过 L1,读到别的 SM 写的值),
    // 再按 s = 0..S-1 的固定顺序相加 —— 读不串成一条 L2 延迟链,结果仍然确定
    for (int idx = threadIdx.x; idx < 128 * 16; idx += 256) {
        const int m = idx & 15;
        const int row = tile * 128 + (idx >> 4);
        if (m >= M || row >= N) continue;
        float part[RS_MAX_SPLITS];
        #pragma unroll
        for (int s = 0; s < RS_MAX_SPLITS; ++s) {
            part[s] = (s < S) ? __ldcg(WS + s * split_stride + static_cast<int64_t>(row) * 16 + m) : 0.0f;
        }
        float v = 0.0f;
        #pragma unroll
        for (int s = 0; s < RS_MAX_SPLITS; ++s) v += part[s];
        v *= wscale;
        if (BIAS != nullptr) v += to_f32<scalar_t>(BIAS[row]);
        OUT[static_cast<int64_t>(m) * N + row] = from_f32<scalar_t>(v);
    }
    if (threadIdx.x == 0) CNT[tile] = 0;
}

// 9) rtr3 小 batch GEMM(M <= 16)走 mma.sync 张量核
//
// CUDA 核 GEMV 每多一个 token 就多一倍 FMA、每行都重读一遍 x,M=8 时只剩 M=1 的 1/3 吞吐。
// 这里把 LUT 查出的权重直接组成 mma 的 A 片段(行 scale 留到 fp32 累加器上再乘),x 做 B 片段:
// * CTA 负责 RG×16 行,每 16 行由 8 个 warp 按 256 列 tile 切 K,最后在 smem 里归约;
// * lane(g,t) 负责第 g、g+8 行在每个 tile 里的列 [64t, 64t+64)= 8 组 × 8 个权重。
//   该段码字在 tile 内从第 6(3-t) 个字开始、共 7 个字,第 i 组的 24-bit 窗口偏移是编译期常数 (7-i)*24;
// * K 维置换:第 s 步(16 个逻辑 k)对应物理列 64t+4s..64t+4s+3,A、B 用同一置换,点积不变;
// * PAIR=true(Thor):用 128 KB 成对查表,一次 LDS 拿两个相邻权重;否则 16 KB float 表(5090)。
template <typename scalar_t>
__device__ __forceinline__ uint32_t pack2_op(float a, float b);
template <>
__device__ __forceinline__ uint32_t pack2_op<__nv_bfloat16>(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}
template <>
__device__ __forceinline__ uint32_t pack2_op<__half>(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <typename scalar_t>
__device__ __forceinline__ uint32_t half2_to_op(__half2 h);
template <>
__device__ __forceinline__ uint32_t half2_to_op<__half>(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
template <>
__device__ __forceinline__ uint32_t half2_to_op<__nv_bfloat16>(__half2 h) {
    const float2 f = __half22float2(h);
    return pack2_op<__nv_bfloat16>(f.x, f.y);
}

// 一组 8 个权重(4 对)→ 4 个 A 寄存器(每个 2 元素)
template <typename scalar_t, bool PAIR>
__device__ __forceinline__ void rtr3_decode8(const void* s_lut, uint32_t p_lo, uint32_t bit32, uint32_t (&o)[4]) {
    if constexpr (PAIR) {
        const __half2* t2 = reinterpret_cast<const __half2*>(s_lut);
        o[0] = half2_to_op<scalar_t>(t2[(p_lo >> 18) | (bit32 << 14)]);
        o[1] = half2_to_op<scalar_t>(t2[(p_lo >> 12) & 0x7FFFu]);
        o[2] = half2_to_op<scalar_t>(t2[(p_lo >> 6) & 0x7FFFu]);
        o[3] = half2_to_op<scalar_t>(t2[p_lo & 0x7FFFu]);
    } else {
        const float* l = reinterpret_cast<const float*>(s_lut);
        o[0] = pack2_op<scalar_t>(l[(p_lo >> 21) | (bit32 << 11)], l[(p_lo >> 18) & 4095u]);
        o[1] = pack2_op<scalar_t>(l[(p_lo >> 15) & 4095u], l[(p_lo >> 12) & 4095u]);
        o[2] = pack2_op<scalar_t>(l[(p_lo >> 9) & 4095u], l[(p_lo >> 6) & 4095u]);
        o[3] = pack2_op<scalar_t>(l[(p_lo >> 3) & 4095u], l[p_lo & 4095u]);
    }
}

template <typename scalar_t, int NT, int RG, bool PAIR>
__global__ void __launch_bounds__(RG * 256) rtr3_mma_kernel(
    const scalar_t* __restrict__ X,      // [M, K]
    const uint32_t* __restrict__ CODES,  // [N, WPR]
    const __half* __restrict__ SCALES,   // [N]
    const void* __restrict__ LUT,        // PAIR ? half2[32768] : half[4096]
    scalar_t* __restrict__ OUT,          // [M, N]
    int M, int N, int K, int WPR
) {
    extern __shared__ __align__(16) unsigned char smem[];
    constexpr int LUT_BYTES = PAIR ? 32768 * 4 : 4096 * 4;
    float* s_red = reinterpret_cast<float*>(smem + LUT_BYTES);  // [RG][8][NT][16][8]
    if constexpr (PAIR) {
        const uint4* g4 = reinterpret_cast<const uint4*>(LUT);
        uint4* s4 = reinterpret_cast<uint4*>(smem);
        for (int i = threadIdx.x; i < LUT_BYTES / 16; i += blockDim.x) s4[i] = __ldg(g4 + i);
    } else {
        const __half2* g2 = reinterpret_cast<const __half2*>(LUT);
        float2* s2 = reinterpret_cast<float2*>(smem);
        for (int i = threadIdx.x; i < 2048; i += blockDim.x) s2[i] = __half22float2(__ldg(g2 + i));
    }
    __syncthreads();
    // 查找表与上一个 kernel 无关,PDL 启动时上面的灌表与 rht128 重叠;之后才读 rht128 写的 x
    pdl_wait();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int rg = warp >> 3;         // 本 warp 负责 CTA 里第几组 16 行
    const int ks = warp & 7;          // K 切分序号
    const int num_tiles = K >> 8;
    const int w_lane0 = 6 * (3 - t);  // lane 的 7 个码字在 tile 内的起始字

    const bool vx0 = g < M;
    const bool vx1 = (NT > 1) && (g + 8 < M);
    const scalar_t* x0_p = X + static_cast<int64_t>(g) * K + (t << 6);
    const scalar_t* x1_p = X + static_cast<int64_t>(g + 8) * K + (t << 6);

    const int n_blocks = (N + RG * 16 - 1) / (RG * 16);
    for (int blk = blockIdx.x; blk < n_blocks; blk += gridDim.x) {
        const int r0 = blk * RG * 16 + rg * 16;
        const int row_a = r0 + g;
        const int row_b = r0 + g + 8;
        const bool va = row_a < N;
        const bool vb = row_b < N;
        const uint32_t* ca = CODES + static_cast<int64_t>(va ? row_a : 0) * WPR;
        const uint32_t* cb = CODES + static_cast<int64_t>(vb ? row_b : 0) * WPR;

        float c[NT][4];
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) c[n][i] = 0.0f;
        }

        for (int tt = ks; tt < num_tiles; tt += 8) {
            const int wbase = (((K - (tt + 1) * 256) * 3) >> 5) + w_lane0;
            uint32_t wa[7], wb[7];
            #pragma unroll
            for (int i = 0; i < 7; ++i) {
                const bool in = (wbase + i) < WPR;  // 行内最后一个 tile 的第 7 个字越界时按 0 处理(与 GEMV 一致)
                wa[i] = (va && in) ? __ldg(ca + wbase + i) : 0u;
                wb[i] = (vb && in) ? __ldg(cb + wbase + i) : 0u;
            }
            uint4 xr0[8], xr1[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                xr0[i] = vx0 ? __ldg(reinterpret_cast<const uint4*>(x0_p + (tt << 8)) + i) : make_uint4(0u, 0u, 0u, 0u);
                if constexpr (NT > 1) {
                    xr1[i] = vx1 ? __ldg(reinterpret_cast<const uint4*>(x1_p + (tt << 8)) + i) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            const uint32_t* x0w = reinterpret_cast<const uint32_t*>(xr0);
            const uint32_t* x1w = reinterpret_cast<const uint32_t*>(xr1);

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                // 第 i 组 = 列 64t+8i..+7,窗口在 lane 起始字之后 (7-i)*24 bit(i 展开后是常数,
                // wi 最大 5,所以 wi+1 ≤ 6 总在 7 个字之内)
                const int rel = (7 - i) * 24;
                const int wi = rel >> 5;
                const int off = rel & 31;
                uint32_t a_lo[4], b_lo[4];
                rtr3_decode8<scalar_t, PAIR>(smem, __funnelshift_r(wa[wi], wa[wi + 1], off), (wa[wi + 1] >> off) & 1u, a_lo);
                rtr3_decode8<scalar_t, PAIR>(smem, __funnelshift_r(wb[wi], wb[wi + 1], off), (wb[wi + 1] >> off) & 1u, b_lo);
                // 两步 mma:前 4 个权重(s=2i)、后 4 个权重(s=2i+1)
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int s = 2 * i + h;
                    mma_16816<scalar_t>(c[0], a_lo[2 * h], b_lo[2 * h], a_lo[2 * h + 1], b_lo[2 * h + 1],
                                        x0w[2 * s], x0w[2 * s + 1]);
                    if constexpr (NT > 1) {
                        mma_16816<scalar_t>(c[1], a_lo[2 * h], b_lo[2 * h], a_lo[2 * h + 1], b_lo[2 * h + 1],
                                            x1w[2 * s], x1w[2 * s + 1]);
                    }
                }
            }
        }

        float* red = s_red + rg * (8 * NT * 128);
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            red[(ks * NT + n) * 128 + g * 8 + 2 * t] = c[n][0];
            red[(ks * NT + n) * 128 + g * 8 + 2 * t + 1] = c[n][1];
            red[(ks * NT + n) * 128 + (g + 8) * 8 + 2 * t] = c[n][2];
            red[(ks * NT + n) * 128 + (g + 8) * 8 + 2 * t + 1] = c[n][3];
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < RG * NT * 128; idx += blockDim.x) {
            const int r_g = idx / (NT * 128);
            const int n = (idx / 128) % NT;
            const int r = (idx >> 3) & 15;
            const int col = idx & 7;
            const int m = n * 8 + col;
            const int row = blk * RG * 16 + r_g * 16 + r;
            if (m < M && row < N) {
                const float* rr = s_red + r_g * (8 * NT * 128);
                float v = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) v += rr[(w * NT + n) * 128 + r * 8 + col];
                OUT[static_cast<int64_t>(m) * N + row] = from_f32<scalar_t>(v * __half2float(__ldg(SCALES + row)));
            }
        }
        __syncthreads();
    }
}

template <typename scalar_t, int NT, int RG, bool PAIR>
static void launch_rtr3_mma(
    const scalar_t* x, const uint32_t* c, const __half* s, const void* lut, scalar_t* o,
    int M, int N, int K, int WPR, int sm_count, cudaStream_t stream
) {
    constexpr int LUT_BYTES = PAIR ? 32768 * 4 : 4096 * 4;
    constexpr int SMEM = LUT_BYTES + RG * 8 * NT * 128 * 4;
    static bool configured = false;
    if (!configured) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(rtr3_mma_kernel<scalar_t, NT, RG, PAIR>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        configured = true;
    }
    const int n_blocks = (N + RG * 16 - 1) / (RG * 16);
    // PAIR 版每个 CTA 要灌 128 KB 表,常驻网格(每 SM 一个 CTA)循环处理行块;非 PAIR 版直接铺满
    const int grid = PAIR ? std::min(n_blocks, sm_count) : n_blocks;
    int dev = 0;
    cudaGetDevice(&dev);
    launch_k(rtr3_mma_kernel<scalar_t, NT, RG, PAIR>, dim3(grid), dim3(RG * 256), SMEM, stream, use_pdl(dev),
             x, c, s, lut, o, M, N, K, WPR);
}

// lut: PAIR ? fp16 [32768, 2] : fp16 [4096]
void rtr3_mma_forward(
    torch::Tensor x, torch::Tensor codes, torch::Tensor scales, torch::Tensor lut, torch::Tensor out
) {
    TORCH_CHECK(x.is_cuda() && codes.is_cuda() && scales.is_cuda() && lut.is_cuda() && out.is_cuda(), "CUDA required");
    TORCH_CHECK(x.is_contiguous() && codes.is_contiguous() && scales.is_contiguous() && lut.is_contiguous() && out.is_contiguous(), "Contiguous required");
    TORCH_CHECK(lut.scalar_type() == torch::kFloat16 && (lut.numel() == 4096 || lut.numel() == 65536), "lut: fp16 [4096] or pair [32768, 2]");
    const bool pair = lut.numel() == 65536;
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(codes.size(0));
    const int WPR = static_cast<int>(codes.size(1));
    TORCH_CHECK(M <= 16, "rtr3_mma handles M <= 16");
    TORCH_CHECK(K % 256 == 0 && WPR == (K * 3) / 32, "rtr3_mma requires K%256==0 and WPR == 3*K/32");
    if (M == 0 || N == 0) return;
    const int dev = x.get_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    const int sm = get_sm_count(dev);
    const uint32_t* c_ptr = reinterpret_cast<const uint32_t*>(codes.data_ptr());
    const __half* s_ptr = reinterpret_cast<const __half*>(scales.data_ptr());
    const void* l_ptr = lut.data_ptr();
#define LAMQ_RTR3_MMA(T)                                                                                   \
    {                                                                                                      \
        auto xp = reinterpret_cast<const T*>(x.data_ptr());                                                \
        auto op = reinterpret_cast<T*>(out.data_ptr());                                                    \
        if (pair) {                                                                                        \
            if (M <= 8) launch_rtr3_mma<T, 1, 2, true>(xp, c_ptr, s_ptr, l_ptr, op, M, N, K, WPR, sm, stream); \
            else launch_rtr3_mma<T, 2, 2, true>(xp, c_ptr, s_ptr, l_ptr, op, M, N, K, WPR, sm, stream);       \
        } else {                                                                                           \
            if (M <= 8) launch_rtr3_mma<T, 1, 1, false>(xp, c_ptr, s_ptr, l_ptr, op, M, N, K, WPR, sm, stream); \
            else launch_rtr3_mma<T, 2, 1, false>(xp, c_ptr, s_ptr, l_ptr, op, M, N, K, WPR, sm, stream);       \
        }                                                                                                  \
    }
    if (x.scalar_type() == torch::kBFloat16) LAMQ_RTR3_MMA(__nv_bfloat16)
    else if (x.scalar_type() == torch::kFloat16) LAMQ_RTR3_MMA(__half)
    else TORCH_CHECK(false, "Only bfloat16/float16 supported");
#undef LAMQ_RTR3_MMA
}

void nvfp4_mma_forward(
    torch::Tensor x, torch::Tensor qweight, torch::Tensor scales_swz, torch::Tensor w_inv_gs, torch::Tensor out,
    c10::optional<torch::Tensor> bias
) {
    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scales_swz.is_cuda() && w_inv_gs.is_cuda() && out.is_cuda(), "CUDA required");
    TORCH_CHECK(x.is_contiguous() && qweight.is_contiguous() && scales_swz.is_contiguous() && out.is_contiguous(), "Contiguous required");
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(qweight.size(0));
    TORCH_CHECK(M <= 16, "nvfp4_mma handles M <= 16");
    TORCH_CHECK(K % 128 == 0 && qweight.size(1) == K / 2 && qweight.element_size() == 1, "qweight uint8 [N, K/2], K%128==0");
    const int64_t N_pad = (static_cast<int64_t>(N) + 127) / 128 * 128;
    TORCH_CHECK(scales_swz.numel() == N_pad * (K / 16) && scales_swz.element_size() == 1, "scales must be swizzled [N_pad, K/16]");
    TORCH_CHECK(w_inv_gs.scalar_type() == torch::kFloat32, "w_inv_gs float32");
    TORCH_CHECK(out.size(0) == M && out.size(1) == N && out.scalar_type() == x.scalar_type(), "out [M, N]");
    if (M == 0 || N == 0) return;
    const int dev = x.get_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    const bool pdl = use_pdl(dev);
    const bool pf = use_mma_prefetch(dev, M);
    const dim3 grid(static_cast<unsigned>(N_pad / 16));
    const uint8_t* w_ptr = reinterpret_cast<const uint8_t*>(qweight.data_ptr());
    const uint8_t* sf_ptr = reinterpret_cast<const uint8_t*>(scales_swz.data_ptr());
    const float* ws_ptr = w_inv_gs.data_ptr<float>();
    const bool has_bias = bias.has_value() && bias->defined() && bias->numel() > 0;
    if (has_bias) {
        TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() && bias->numel() == N && bias->scalar_type() == x.scalar_type(),
                    "bias must be a contiguous [N] tensor of the activation dtype");
    }
#define LAMQ_NVFP4_MMA(T)                                                                                     \
    {                                                                                                         \
        auto xp = reinterpret_cast<const T*>(x.data_ptr());                                                   \
        auto op = reinterpret_cast<T*>(out.data_ptr());                                                       \
        auto bp = has_bias ? reinterpret_cast<const T*>(bias->data_ptr()) : static_cast<const T*>(nullptr);   \
        if (M <= 8) {                                                                                         \
            if (pf) launch_k(nvfp4_mma_kernel<T, 1, true>, grid, dim3(256), 0, stream, pdl, xp, w_ptr, sf_ptr, ws_ptr, bp, op, M, N, K);  \
            else launch_k(nvfp4_mma_kernel<T, 1, false>, grid, dim3(256), 0, stream, pdl, xp, w_ptr, sf_ptr, ws_ptr, bp, op, M, N, K);   \
        } else {                                                                                              \
            if (pf) launch_k(nvfp4_mma_kernel<T, 2, true>, grid, dim3(256), 0, stream, pdl, xp, w_ptr, sf_ptr, ws_ptr, bp, op, M, N, K);  \
            else launch_k(nvfp4_mma_kernel<T, 2, false>, grid, dim3(256), 0, stream, pdl, xp, w_ptr, sf_ptr, ws_ptr, bp, op, M, N, K);   \
        }                                                                                                     \
    }
    if (x.scalar_type() == torch::kBFloat16) LAMQ_NVFP4_MMA(__nv_bfloat16)
    else if (x.scalar_type() == torch::kFloat16) LAMQ_NVFP4_MMA(__half)
    else TORCH_CHECK(false, "nvfp4_mma only supports bfloat16/float16");
#undef LAMQ_NVFP4_MMA
}

// ---- nvfp4_mma_rs 的切段数与工作区 ----
// 工作区 / 计数器每个设备一份,用 cudaMalloc 直接分配(不走 torch 的缓存分配器),只增不减;
// 只在非 CUDA Graph 捕获状态下分配(插件在加载权重时按层调用 nvfp4_rs_reserve 预留),
// 捕获中如果没预留够,就退回 S = 1(不切 K,不需要工作区)—— 慢一点,但总是正确。
struct RsWorkspace {
    float* ws = nullptr;
    size_t ws_floats = 0;
    int* cnt = nullptr;
    int cnt_n = 0;
};
static RsWorkspace g_rs[64];

// 每个 warp 的权重预取深度 P(1 / 2),环境变量 LAMQ_RS_DEPTH,默认 2;set_rs_depth() 可在运行时切换(基准扫描用)。
// 5090 上 M=16 的 28 层合计:P=1 3.52 ms、P=2 3.42 ms、P=4 3.50 ms;P=4 在 Thor 的编译里还多出 8 B 栈帧,所以不提供。
static int g_rs_depth = -1;
static inline int rs_depth() {
    if (g_rs_depth < 0) {
        const char* e = std::getenv("LAMQ_RS_DEPTH");
        g_rs_depth = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 2;
    }
    return g_rs_depth >= 2 ? 2 : 1;
}
void set_rs_depth(int64_t depth) { g_rs_depth = static_cast<int>(depth); }

static int rs_auto_splits(int dev, int N, int K) {
    static int env_s = -2;
    if (env_s == -2) {
        const char* e = std::getenv("LAMQ_RS_SPLITS");
        env_s = (e != nullptr && e[0] != '\0') ? std::atoi(e) : -1;
    }
    const int tiles = (N + 127) / 128;
    const int nchunk = K / 128;
    int S;
    if (env_s > 0) {
        S = env_s;
    } else {
        // tile 数已经不少于 SM 数时不切 K(5090 上 gate_up:S=1 64 µs,S=2 75 µs —— 切 K 的部分和读写不划算);
        // 否则目标 ~2 个 CTA / SM,每段至少 4 个 128 列的块(更短的话爬坡和归约开销盖过收益)。
        // 5090 实测(P=2,M=16):qkv 自动 S=7 12.1 µs(最好),o S=7 11.6 µs(最好 S=12 也是 11.6),down S=13 35.7 µs(最好 S=12 34.1)
        const int sms = get_sm_count(dev);
        if (tiles >= sms) {
            S = 1;
        } else {
            S = (2 * sms + tiles - 1) / tiles;
            S = std::min(S, std::max(1, nchunk / 4));
        }
    }
    return std::max(1, std::min(std::min(S, nchunk), RS_MAX_SPLITS));
}

static size_t rs_ws_floats(int N, int S) {
    return S > 1 ? static_cast<size_t>(S) * ((N + 127) / 128) * 128 * 16 : 0;
}

static bool rs_reserve_impl(int dev, size_t floats, int tiles) {
    RsWorkspace& w = g_rs[dev];
    if (floats <= w.ws_floats && tiles <= w.cnt_n) return true;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    C10_CUDA_CHECK(cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(dev), &st));
    if (st != cudaStreamCaptureStatusNone) return false;
    c10::cuda::CUDAGuard guard(dev);
    C10_CUDA_CHECK(cudaDeviceSynchronize());  // 旧缓冲可能还被在途的 kernel 用着
    if (floats > w.ws_floats) {
        if (w.ws != nullptr) C10_CUDA_CHECK(cudaFree(w.ws));
        C10_CUDA_CHECK(cudaMalloc(&w.ws, floats * sizeof(float)));
        w.ws_floats = floats;
    }
    if (tiles > w.cnt_n) {
        if (w.cnt != nullptr) C10_CUDA_CHECK(cudaFree(w.cnt));
        C10_CUDA_CHECK(cudaMalloc(&w.cnt, tiles * sizeof(int)));
        C10_CUDA_CHECK(cudaMemset(w.cnt, 0, tiles * sizeof(int)));
        w.cnt_n = tiles;
    }
    return true;
}

int64_t nvfp4_rs_splits(int64_t device, int64_t N, int64_t K) {
    return rs_auto_splits(static_cast<int>(device), static_cast<int>(N), static_cast<int>(K));
}

// 加载时按层调用:按本层的 N/K 和切段启发式预留工作区(M ≤ 16 共用同一个上限)
void nvfp4_rs_reserve(int64_t device, int64_t N, int64_t K) {
    const int dev = static_cast<int>(device);
    const int S = rs_auto_splits(dev, static_cast<int>(N), static_cast<int>(K));
    rs_reserve_impl(dev, rs_ws_floats(static_cast<int>(N), S), static_cast<int>((N + 127) / 128));
}

void nvfp4_mma_rs_forward(
    torch::Tensor x, torch::Tensor qweight, torch::Tensor scales_swz, torch::Tensor w_inv_gs, torch::Tensor out,
    c10::optional<torch::Tensor> bias, int64_t splits
) {
    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scales_swz.is_cuda() && w_inv_gs.is_cuda() && out.is_cuda(), "CUDA required");
    TORCH_CHECK(x.is_contiguous() && qweight.is_contiguous() && scales_swz.is_contiguous() && out.is_contiguous(), "Contiguous required");
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(qweight.size(0));
    TORCH_CHECK(M <= 16, "nvfp4_mma_rs handles M <= 16");
    TORCH_CHECK(K % 128 == 0 && qweight.size(1) == K / 2 && qweight.element_size() == 1, "qweight uint8 [N, K/2], K%128==0");
    const int64_t N_pad = (static_cast<int64_t>(N) + 127) / 128 * 128;
    TORCH_CHECK(scales_swz.numel() == N_pad * (K / 16) && scales_swz.element_size() == 1, "scales must be swizzled [N_pad, K/16]");
    TORCH_CHECK(w_inv_gs.scalar_type() == torch::kFloat32, "w_inv_gs float32");
    TORCH_CHECK(out.size(0) == M && out.size(1) == N && out.scalar_type() == x.scalar_type(), "out [M, N]");
    if (M == 0 || N == 0) return;
    const bool has_bias = bias.has_value() && bias->defined() && bias->numel() > 0;
    if (has_bias) {
        TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() && bias->numel() == N && bias->scalar_type() == x.scalar_type(),
                    "bias must be a contiguous [N] tensor of the activation dtype");
    }
    const int dev = x.get_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    const int tiles = static_cast<int>(N_pad / 128);
    const int nchunk = K / 128;
    int S = splits > 0 ? static_cast<int>(splits) : rs_auto_splits(dev, N, K);
    S = std::max(1, std::min(std::min(S, nchunk), RS_MAX_SPLITS));
    if (S > 1 && !rs_reserve_impl(dev, rs_ws_floats(N, S), tiles)) S = 1;
    float* ws = S > 1 ? g_rs[dev].ws : nullptr;
    int* cnt = S > 1 ? g_rs[dev].cnt : nullptr;
    const bool pdl = use_pdl(dev);
    const int depth = rs_depth();
    const dim3 grid(static_cast<unsigned>(tiles), static_cast<unsigned>(S));
    const uint8_t* w_ptr = reinterpret_cast<const uint8_t*>(qweight.data_ptr());
    const uint8_t* sf_ptr = reinterpret_cast<const uint8_t*>(scales_swz.data_ptr());
    const float* ws_ptr = w_inv_gs.data_ptr<float>();
#define LAMQ_RS_LAUNCH(T, NT_, P_) \
    launch_k(nvfp4_mma_rs_kernel<T, NT_, P_>, grid, dim3(256), 0, stream, pdl, xp, w_ptr, sf_ptr, ws_ptr, bp, op, ws, cnt, M, N, K)
#define LAMQ_NVFP4_RS(T)                                                                                      \
    {                                                                                                         \
        auto xp = reinterpret_cast<const T*>(x.data_ptr());                                                   \
        auto op = reinterpret_cast<T*>(out.data_ptr());                                                       \
        auto bp = has_bias ? reinterpret_cast<const T*>(bias->data_ptr()) : static_cast<const T*>(nullptr);   \
        if (M <= 8) {                                                                                         \
            if (depth == 2) LAMQ_RS_LAUNCH(T, 1, 2); else LAMQ_RS_LAUNCH(T, 1, 1);                            \
        } else {                                                                                              \
            if (depth == 2) LAMQ_RS_LAUNCH(T, 2, 2); else LAMQ_RS_LAUNCH(T, 2, 1);                            \
        }                                                                                                     \
    }
    if (x.scalar_type() == torch::kBFloat16) LAMQ_NVFP4_RS(__nv_bfloat16)
    else if (x.scalar_type() == torch::kFloat16) LAMQ_NVFP4_RS(__half)
    else TORCH_CHECK(false, "nvfp4_mma_rs only supports bfloat16/float16");
#undef LAMQ_NVFP4_RS
#undef LAMQ_RS_LAUNCH
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("nvfp4_mma_rs_forward", &nvfp4_mma_rs_forward,
          "NVFP4 W4A16 small-M GEMM, row-split CTA (128 rows) + split-K across CTAs (M <= 16)",
          py::arg("x"), py::arg("qweight"), py::arg("scales_swz"), py::arg("w_inv_gs"), py::arg("out"),
          py::arg("bias") = py::none(), py::arg("splits") = -1);
    m.def("nvfp4_rs_reserve", &nvfp4_rs_reserve, "reserve nvfp4_mma_rs workspace for a layer (call outside graph capture)");
    m.def("nvfp4_rs_splits", &nvfp4_rs_splits, "auto split-K count the rs kernel would use for (device, N, K)");
    m.def("set_rs_depth", &set_rs_depth, "set_rs_depth(1|2): per-warp weight prefetch depth of nvfp4_mma_rs; -1 = re-read env");
    m.def("nvfp4_mma_forward", &nvfp4_mma_forward, "NVFP4 W4A16 small-M GEMM via mma.sync (M <= 16), optional fused bias",
          py::arg("x"), py::arg("qweight"), py::arg("scales_swz"), py::arg("w_inv_gs"), py::arg("out"),
          py::arg("bias") = py::none());
    m.def("set_launch_options", &set_launch_options,
          "set_launch_options(pdl, mma_prefetch): pdl 1/0;prefetch 1/0/2(auto);-1 = 重读环境变量");
    m.def("get_launch_options", &get_launch_options, "-> [pdl, mma_prefetch]");
    m.def("rtr3_mma_forward", &rtr3_mma_forward, "3-bit rtr3 small-M GEMM via mma.sync (M <= 16, K%256==0)");
    m.def("nvfp4_gemv_forward", &nvfp4_gemv_forward, "NVFP4 W4A16 decode GEMV on cutlass-swizzled scales");
    m.def("rht128_forward", &rht128_forward, "Warp-butterfly Block-128 RHT");
    m.def("ldlq_block128_forward", &ldlq_block128_forward, "Warp-level Block-128 LDLQ");
    m.def("nvfp4_ldlq_block128_forward", &nvfp4_ldlq_block128_forward, "Warp-level Block-128 LDLQ for NVFP4 (E2M1 + E4M3/16)");
    m.def("rtr3_gemv_forward", &rtr3_gemv_forward, "3-bit rtr3 Adaptive SMEM-LUT GEMV");
    m.def("rtr3_gemv_pair_forward", &rtr3_gemv_pair_forward, "3-bit rtr3 GEMV with 128 KB pair LUT (smem >= 128 KB/block)");
    m.def("rtr3_dequant_forward", &rtr3_dequant_forward, "3-bit rtr3 SMEM-LUT Dequant");
    m.def("rtr3_viterbi_forward", &rtr3_viterbi_forward, "40KB SMEM 12-bit/3-bit Viterbi");
    m.def("rht128_nvfp4_quant_forward", &rht128_nvfp4_quant_forward, "Fused Block-128 RHT + NVFP4 128x4 Swizzle Quant");
}
