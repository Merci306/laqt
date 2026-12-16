import os
from typing import Optional

import torch
from . import _C

_ENV_MAX_M = os.environ.get("LAMQ_RTR3_GEMV_MAX_M")
_MAX_M_CACHE: dict[int, int] = {}


def _get_rtr3_gemv_max_m(device: torch.device) -> int:
    if _ENV_MAX_M is not None:
        return int(_ENV_MAX_M)
    idx = device.index or 0
    if idx not in _MAX_M_CACHE:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        _MAX_M_CACHE[idx] = 16 if sms > 96 else 8
    return _MAX_M_CACHE[idx]
_DEQUANT_CAP_CACHE: dict[int, int] = {}


def _get_dequant_max_elems(device: torch.device) -> int:
    idx = device.index or 0
    if idx not in _DEQUANT_CAP_CACHE:
        total_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        _DEQUANT_CAP_CACHE[idx] = 67_108_864 if total_gb >= 20.0 else 33_554_432
    return _DEQUANT_CAP_CACHE[idx]


@torch.library.custom_op("lamq::rht128", mutates_args=("out",))
def rht128(x: torch.Tensor, signs: torch.Tensor, out: torch.Tensor) -> None:
    _C.rht128_forward(x, signs, out)


@rht128.register_fake
def _(x: torch.Tensor, signs: torch.Tensor, out: torch.Tensor) -> None:
    return None


@torch.library.custom_op("lamq::rtr3_gemv", mutates_args=("out",))
def rtr3_gemv(
    x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, out: torch.Tensor
) -> None:
    _C.rtr3_gemv_forward(x, codes, scales, lut, out)


@rtr3_gemv.register_fake
def _(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, out: torch.Tensor) -> None:
    return None


@torch.library.custom_op("lamq::rtr3_dequant", mutates_args=("w_out",))
def rtr3_dequant(codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, w_out: torch.Tensor) -> None:
    _C.rtr3_dequant_forward(codes, scales, lut, w_out)


@rtr3_dequant.register_fake
def _(codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, w_out: torch.Tensor) -> None:
    return None


@torch.library.custom_op("lamq::rtr3_matmul", mutates_args=("out",))
def rtr3_matmul(
    x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, out: torch.Tensor
) -> None:
    N = codes.shape[0]
    K = x.shape[1]
    if x.shape[0] == 0 or N == 0:
        return
    max_elems = _get_dequant_max_elems(x.device)
    if N * K <= max_elems:
        w_deq = torch.empty((N, K), device=x.device, dtype=x.dtype)
        _C.rtr3_dequant_forward(codes, scales, lut, w_deq)
        torch.mm(x, w_deq.t(), out=out)
    else:
        chunk_n = max(64, (max_elems // K // 64) * 64)
        w_buf = torch.empty((chunk_n, K), device=x.device, dtype=x.dtype)
        for n0 in range(0, N, chunk_n):
            n1 = min(n0 + chunk_n, N)
            w_view = w_buf[: n1 - n0]
            _C.rtr3_dequant_forward(codes[n0:n1], scales[n0:n1], lut, w_view)
            torch.mm(x, w_view.t(), out=out[:, n0:n1])


@rtr3_matmul.register_fake
def _(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, out: torch.Tensor) -> None:
    return None


_PAIR_LUT_SMEM = 32768 * 4  # 成对查表 128 KB


def rtr3_pair_lut_supported(device: torch.device) -> bool:
    """每 block 可用 smem ≥ 128 KB 的卡(Thor 227 KB)用成对查表 GEMV;5090(99 KB)不行。"""
    if os.environ.get("LAMQ_RTR3_PAIR_LUT", "1") == "0":
        return False
    props = torch.cuda.get_device_properties(device)
    return getattr(props, "shared_memory_per_block_optin", 0) >= _PAIR_LUT_SMEM


def rtr3_make_lut2(lut: torch.Tensor) -> torch.Tensor:
    """T2[i] = (LUT[i >> 3], LUT[i & 4095]):相邻两个权重的 12-bit 状态重叠 9 bit,并起来 15 bit。"""
    idx = torch.arange(32768, device=lut.device)
    lut = lut.to(torch.float16)
    return torch.stack((lut[idx >> 3], lut[idx & 4095]), dim=-1).contiguous()


@torch.library.custom_op("lamq::rtr3_gemv_pair", mutates_args=("out",))
def rtr3_gemv_pair(
    x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, lut2: torch.Tensor, out: torch.Tensor
) -> None:
    _C.rtr3_gemv_pair_forward(x, codes, scales, lut2, out)


@rtr3_gemv_pair.register_fake
def _(x, codes, scales, lut2, out) -> None:
    return None


@torch.library.custom_op("lamq::rtr3_mma", mutates_args=("out",))
def rtr3_mma(
    x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, lut_or_lut2: torch.Tensor, out: torch.Tensor
) -> None:
    """M <= 16、K%256==0。lut_or_lut2 传 [4096] 的 LUT 或 [32768, 2] 的成对查表(后者需 128 KB smem)。"""
    _C.rtr3_mma_forward(x, codes, scales, lut_or_lut2, out)


@rtr3_mma.register_fake
def _(x, codes, scales, lut_or_lut2, out) -> None:
    return None


_RTR3_MMA_ENABLED = os.environ.get("LAMQ_RTR3_MMA", "1") != "0"


def _rtr3_mma_ok(M: int, K: int, pair: bool) -> bool:
    """rtr3_mma 的适用区间(benchmarks/bench_linear.py 实测,7B 全部线性层合计):

    Thor(成对查表):M=1/4/8/16 分别 23.8/28.2/34.7/49.2 ms,成对查表 GEMV 是 28.2/48.2/89.9 ms,
          M=16 的 反量化+cuBLAS 是 165.5 ms;
          M>16 时按 16 个 token 一片循环调用,到 M=48 仍比 反量化+cuBLAS(gate_up 单层 3.6 ms)快。
    5090(float LUT,16 KB/CTA 占掉 L1,x 只能从 L2 反复读):M<=8 不如 GEMV,只在 9..16 用(12.0 vs 16.2 ms)。
    """
    if not _RTR3_MMA_ENABLED or K % 256 != 0:
        return False
    return M <= 48 if pair else 9 <= M <= 16


@torch.library.custom_op("lamq::rtr3_linear", mutates_args=("out",))
def rtr3_linear(
    x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, out: torch.Tensor,
    lut2: Optional[torch.Tensor] = None,
) -> None:
    M, K = x.shape
    if M == 0:
        return
    if _rtr3_mma_ok(M, K, lut2 is not None):
        tbl = lut2 if lut2 is not None else lut
        for m0 in range(0, M, 16):
            m1 = min(m0 + 16, M)
            _C.rtr3_mma_forward(x[m0:m1], codes, scales, tbl, out[m0:m1])
        return
    if M <= _get_rtr3_gemv_max_m(x.device):
        if lut2 is not None:
            _C.rtr3_gemv_pair_forward(x, codes, scales, lut2, out)
        else:
            _C.rtr3_gemv_forward(x, codes, scales, lut, out)
    else:
        rtr3_matmul(x, codes, scales, lut, out)


@rtr3_linear.register_fake
def _(x, codes, scales, lut, out, lut2=None) -> None:
    return None


@torch.library.custom_op("lamq::nvfp4_gemv", mutates_args=("out",))
def nvfp4_gemv(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales_swz: torch.Tensor,
    w_inv_gs: torch.Tensor,
    out: torch.Tensor,
    ri: int = 0,
) -> None:
    _C.nvfp4_gemv_forward(x, qweight, scales_swz, w_inv_gs, out, ri)


@nvfp4_gemv.register_fake
def _(x, qweight, scales_swz, w_inv_gs, out, ri: int = 0) -> None:
    return None


@torch.library.custom_op("lamq::nvfp4_mma", mutates_args=("out",))
def nvfp4_mma(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales_swz: torch.Tensor,
    w_inv_gs: torch.Tensor,
    out: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> None:
    _C.nvfp4_mma_forward(x, qweight, scales_swz, w_inv_gs, out, bias)


@nvfp4_mma.register_fake
def _(x, qweight, scales_swz, w_inv_gs, out, bias=None) -> None:
    return None


@torch.library.custom_op("lamq::nvfp4_mma_rs", mutates_args=("out",))
def nvfp4_mma_rs(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales_swz: torch.Tensor,
    w_inv_gs: torch.Tensor,
    out: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    splits: int = -1,
) -> None:
    """行切分版(一个 CTA 算 128 行、8 个 warp 共用 x,K 再切 splits 段),M ≤ 16;splits ≤ 0 用自动启发式。"""
    _C.nvfp4_mma_rs_forward(x, qweight, scales_swz, w_inv_gs, out, bias, splits)


@nvfp4_mma_rs.register_fake
def _(x, qweight, scales_swz, w_inv_gs, out, bias=None, splits: int = -1) -> None:
    return None


def nvfp4_rs_reserve(device: torch.device, N: int, K: int) -> None:
    """加载权重时按层调用,预留 nvfp4_mma_rs 的切 K 工作区(CUDA Graph 捕获期间不能分配)。"""
    _C.nvfp4_rs_reserve(device.index if device.index is not None else torch.cuda.current_device(), N, K)


# M = 9..16 在 SM 多的卡(5090)上走行切分版 nvfp4_mma_rs(仍是 W4A16);LAMQ_NVFP4_RS=0 退回旧行为
# (9..12 走旧 NT=2 kernel,13..16 走 cutlass W4A4)。Thor 上 cutlass 本来就到 87–94% 带宽,行切分版更慢,不用。
_NVFP4_RS = os.environ.get("LAMQ_NVFP4_RS", "1") != "0"
_RS_DEV_CACHE: dict[int, bool] = {}


def _use_nvfp4_rs(device: torch.device) -> bool:
    idx = device.index or 0
    if idx not in _RS_DEV_CACHE:
        _RS_DEV_CACHE[idx] = _NVFP4_RS and torch.cuda.get_device_properties(device).multi_processor_count > 96
    return _RS_DEV_CACHE[idx]


_FUSE_BIAS = os.environ.get("LAMQ_FUSE_BIAS", "1") != "0"
_ENV_NVFP4_MAX_M = os.environ.get("LAMQ_NVFP4_SMALL_M")
_NVFP4_MAX_M_CACHE: dict[int, int] = {}


def _get_nvfp4_small_m(device: torch.device) -> int:
    """M <= 该值走 W4A16(M ≤ 8 用 nvfp4_mma,9..16 用 nvfp4_mma_rs),否则走 "RHT+激活量化 + cutlass FP4 GEMM"(W4A4)。

    旧拐点(只有 nvfp4_mma 时,benchmarks/bench_linear.py,7B 全部线性层合计):
      5090:mma 在 M=1..8 是 2.8~2.9 ms、M=12 是 4.9 ms,cutlass 5.3~5.7 ms;M=16 时 mma 6.3 ms 反输 → 12;
      Thor:mma 在 M=1..8 是 15.3~15.6 ms,cutlass 16.0 ms(已接近带宽);M=16 时 mma 19.1 ms 反输 → 8。
    原因:nvfp4_mma 一个 CTA 只算 16 行,每个 CTA 都读整段 x,M=16 时 x 放不进 L1,每个 CTA 都从 L2 重读。
    行切分版 nvfp4_mma_rs 把 x 的读取量降到 1/8:5090 上 M=16 的线性层 4.74 ms(cutlass)→ 3.42 ms,
    而且 batch 9..16(CUDA Graph 补齐到 16)留在 W4A16 → 5090 拐点是 16。Thor 不用它,拐点仍是 8。
    """
    if _ENV_NVFP4_MAX_M is not None:
        return int(_ENV_NVFP4_MAX_M)
    idx = device.index or 0
    if idx not in _NVFP4_MAX_M_CACHE:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        _NVFP4_MAX_M_CACHE[idx] = 16 if _use_nvfp4_rs(device) else (12 if sms > 96 else 8)
    return _NVFP4_MAX_M_CACHE[idx]


@torch.library.custom_op("lamq::nvfp4_linear", mutates_args=())
def nvfp4_linear(
    x: torch.Tensor,
    signs: torch.Tensor,
    a_gs: torch.Tensor,
    qweight: torch.Tensor,
    scales_swz: torch.Tensor,
    alpha: torch.Tensor,
    w_inv_gs: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """x: [M, K](未旋转)。分支放在 custom op 内部,torch.compile 不会对 M 做特化。

    bias(可选)在 mma 分支里融进 kernel 尾声(epilogue fusion):图里就没有单独的 add 节点,
    Inductor 不再为 qkv 的 bias 生成 triton_poi_fused_add_* kernel(Qwen2 每层一个)。
    LAMQ_FUSE_BIAS=0 时在 op 里单独加(对照用)。开关放在 op 内部而不是插件的 apply 里:
    apply 会被 Dynamo 追踪,而 vLLM 的编译缓存键不含我们的环境变量,切换开关会加载到另一种图。
    """
    M, K = x.shape
    N = qweight.shape[0]
    if M == 0:
        return torch.empty((0, N), device=x.device, dtype=x.dtype)
    if M <= min(16, _get_nvfp4_small_m(x.device)):
        x_rot = torch.empty_like(x)
        _C.rht128_forward(x, signs, x_rot)
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        b = bias if _FUSE_BIAS else None
        if M > 8 and _use_nvfp4_rs(x.device):
            _C.nvfp4_mma_rs_forward(x_rot, qweight, scales_swz, w_inv_gs, out, b, -1)
        else:
            _C.nvfp4_mma_forward(x_rot, qweight, scales_swz, w_inv_gs, out, b)
        if bias is not None and not _FUSE_BIAS:
            out += bias
        return out
    from vllm import _custom_ops as vops

    M_pad = (M + 127) // 128 * 128
    a_fp4 = torch.empty((M, K // 2), device=x.device, dtype=torch.uint8)
    a_sf = torch.empty((M_pad, K // 16), device=x.device, dtype=torch.float8_e4m3fn)
    _C.rht128_nvfp4_quant_forward(x, signs, a_gs, a_fp4, a_sf)
    out = vops.cutlass_scaled_fp4_mm(a_fp4, qweight, a_sf, scales_swz, alpha, x.dtype)
    if bias is not None:
        out += bias
    return out


@nvfp4_linear.register_fake
def _(x, signs, a_gs, qweight, scales_swz, alpha, w_inv_gs, bias=None) -> torch.Tensor:
    return x.new_empty((x.shape[0], qweight.shape[0]))


@torch.library.custom_op("lamq::rht128_nvfp4_quant", mutates_args=("out_fp4", "out_sf"))
def rht128_nvfp4_quant(
    x: torch.Tensor,
    signs: torch.Tensor,
    global_scale: torch.Tensor,
    out_fp4: torch.Tensor,
    out_sf: torch.Tensor,
) -> None:
    _C.rht128_nvfp4_quant_forward(x, signs, global_scale, out_fp4, out_sf)


@rht128_nvfp4_quant.register_fake
def _(
    x: torch.Tensor,
    signs: torch.Tensor,
    global_scale: torch.Tensor,
    out_fp4: torch.Tensor,
    out_sf: torch.Tensor,
) -> None:
    return None
