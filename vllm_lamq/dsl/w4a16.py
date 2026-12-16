"""lm_head 的 W4A16(int4 对称、每 128 个一组 fp16 scale,可选 RHT 旋转)skinny GEMM,Triton(MLIR)写。

为什么:int8 lm_head 之后,Thor 上 lm_head 仍占每步约 12%(2.27 ms / 18 ms),5090 约 9%;decode 是带宽瓶颈,
字节再减半 ≈ 时间再减半。精度代价单独用 eval_ppl_kl.py 量(int4 比 int8 粗得多,所以默认仍是 int8)。

布局协同设计(layout co-design):每 128 个权重一组,组内第 j 个字节的低 4 位 = 第 j 个元素、高 4 位 = 第 j+64 个。
kernel 把一组的 [BN, 64] 字节拆成低 / 高两个 [BN, 64] 的 int4 块,分别和 x 的前 64 / 后 64 列做 tl.dot,
不需要任何 nibble 交错(Triton 里 interleave 会生成一堆布局转换);组 scale 乘在 fp32 部分和上
(每组一次,[BM, BN] 个乘法,而不是 [BN, 128] 个)。int4 值 -8..7 转 bf16 是精确的,tl.dot 直接走张量核。

RHT 版(LAMQ_LMHEAD=int4r):加载时 W_rot = rht128(W)(逐行沿 K 做 Block-128 随机 Hadamard),
运行时先 x_rot = rht128(x) 再乘;(H·D) 正交,W_rot·x_rot = W·x。旋转把每组里的离群值摊平,RTN 误差更小。
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import _tune  # 配置查 dsl/pretuned.json(benchmarks/tune_lm_head.py 生成),查不到才 autotune

GROUP = 128


def quantize_int4_g128(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """w: [N, K] → (uint8 [N, K/2](上面的组内低/高布局), fp16 [N, K/128])。对称 RTN:s = amax/7。

    先把 scale 舍入成 fp16 再量化,kernel 里用的就是同一个 scale。分块做,避免 GB 级 fp32 临时张量。
    """
    N, K = w.shape
    assert K % GROUP == 0, K
    G = K // GROUP
    q = torch.empty((N, K // 2), dtype=torch.uint8, device=w.device)
    s = torch.empty((N, G), dtype=torch.float16, device=w.device)
    step = 4096
    for n0 in range(0, N, step):
        blk = w[n0:n0 + step].float().reshape(-1, G, GROUP)
        sc = (blk.abs().amax(dim=2).clamp(min=1e-6) / 7.0).to(torch.float16)
        qi = torch.round(blk / sc.float()[..., None]).clamp_(-8, 7).to(torch.int16) + 8
        q[n0:n0 + step] = (qi[..., :64] | (qi[..., 64:] << 4)).to(torch.uint8).reshape(-1, K // 2)
        s[n0:n0 + step] = sc
        del blk, qi
    return q, s


def dequantize_int4_g128(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """测试用参考实现:→ fp32 [N, K]。"""
    N = q.shape[0]
    G = s.shape[1]
    b = q.reshape(N, G, 64).to(torch.int16)
    lo = (b & 0xF) - 8
    hi = (b >> 4) - 8
    return (torch.cat([lo, hi], dim=2).float() * s.float()[..., None]).reshape(N, G * GROUP)


def _configs():
    cfgs = []
    for bn in (64, 128, 256):
        for warps in (4, 8):
            for stages in (3, 4, 5):
                cfgs.append(triton.Config({"BLOCK_N": bn}, num_warps=warps, num_stages=stages))
    return cfgs


@triton.autotune(configs=_configs(), key=["M_BUCKET", "N", "K"])
@triton.jit
def _w4a16_kernel(
    x_ptr, w_ptr, s_ptr, o_ptr,
    M, N, K, M_BUCKET,
    stride_xm, stride_wn, stride_sn, stride_om,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BITS: tl.constexpr, BIAS: tl.constexpr,
):
    # 量化映射(阶段 4):int4 → 浮点不走整数转浮点指令。nibble v ∈ [0,15] 直接拼成浮点的位模式:
    #   bf16: BITS=0x4300,0x4300 | v = 128 + v(bf16 在 128 处的步长正好是 1)
    #   fp16: BITS=0x6400,0x6400 | v = 1024 + v(fp16 在 1024 处的步长是 1)
    # 真实权重 q = v - 8,所以张量核算的是 Σ x·(q + BIAS),BIAS = 136 / 1032;偏置不逐元素减,
    # 而是每组减一次 BIAS·Σx(零点折叠)。每个权重只剩 and / shift / or 三条整数指令。
    # (第一版用 (v - 8).to(bf16) 的写法,5090 上只跑到 1271 GB/s = 上限的 75%,int8 版是 98%。)
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_h = tl.arange(0, 64)
    m_mask = offs_m[:, None] < M
    n_mask = offs_n < N
    x_p = x_ptr + offs_m[:, None] * stride_xm + offs_h[None, :]
    w_p = w_ptr + offs_n[:, None] * stride_wn + offs_h[None, :]
    s_p = s_ptr + offs_n * stride_sn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _g in range(0, K // 128):
        xl = tl.load(x_p, mask=m_mask, other=0.0)
        xh = tl.load(x_p + 64, mask=m_mask, other=0.0)
        wb = tl.load(w_p, mask=n_mask[:, None], other=0)
        lo = ((wb & 0xF).to(tl.uint16) | BITS).to(tl.uint16).to(x_ptr.dtype.element_ty, bitcast=True)
        hi = ((wb >> 4).to(tl.uint16) | BITS).to(tl.uint16).to(x_ptr.dtype.element_ty, bitcast=True)
        part = tl.dot(xl, tl.trans(lo))
        part = tl.dot(xh, tl.trans(hi), part)
        xs = tl.sum(xl.to(tl.float32), axis=1) + tl.sum(xh.to(tl.float32), axis=1)
        sc = tl.load(s_p, mask=n_mask, other=0.0).to(tl.float32)
        acc += (part - BIAS * xs[:, None]) * sc[None, :]
        x_p += 128
        w_p += 64
        s_p += 1
    o_p = o_ptr + offs_m[:, None] * stride_om + offs_n[None, :]
    tl.store(o_p, acc.to(o_ptr.dtype.element_ty), mask=m_mask & n_mask[None, :])


def magic(dtype: torch.dtype) -> tuple[int, float]:
    """(BITS, BIAS):nibble 拼浮点位模式的常数,见 kernel 注释。"""
    return (0x4300, 136.0) if dtype == torch.bfloat16 else (0x6400, 1032.0)


def _launch(x, w_q, w_scale, out, M, N, K, bm, cfg):
    bits, bias = magic(x.dtype)
    if cfg is None:
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), triton.cdiv(M, bm))  # noqa: E731
        _w4a16_kernel[grid](x, w_q, w_scale, out, M, N, K, bm,
                            x.stride(0), w_q.stride(0), w_scale.stride(0), out.stride(0),
                            BLOCK_M=bm, BITS=bits, BIAS=bias)
    else:
        bn, _bk, nw, ns = cfg
        _w4a16_kernel.fn[(triton.cdiv(N, bn), triton.cdiv(M, bm))](
            x, w_q, w_scale, out, M, N, K, bm,
            x.stride(0), w_q.stride(0), w_scale.stride(0), out.stride(0),
            BLOCK_M=bm, BLOCK_N=bn, BITS=bits, BIAS=bias, num_warps=nw, num_stages=ns)


@torch.library.custom_op("lamq::w4a16_linear", mutates_args=())
def w4a16_linear(x: torch.Tensor, w_q: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """x: [M, K] bf16/fp16,w_q: uint8 [N, K/2],w_scale: fp16 [N, K/128] → [M, N]。"""
    x = x.contiguous()
    M, K = x.shape
    N = w_q.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    if M == 0:
        return out
    bm = _tune.block_m(M)
    _launch(x, w_q, w_scale, out, M, N, K, bm, _tune.pick("w4a16", x.device, bm))
    return out


@w4a16_linear.register_fake
def _(x, w_q, w_scale) -> torch.Tensor:
    return x.new_empty((x.shape[0], w_q.shape[0]))


def warmup(w_q: torch.Tensor, w_scale: torch.Tensor, dtype: torch.dtype) -> None:
    """加载后把 4 个 M 桶都编译 / 调好,服务时不再 JIT。"""
    K = w_q.shape[1] * 2
    for M in _tune.WARMUP_MS:
        w4a16_linear(torch.zeros((M, K), device=w_q.device, dtype=dtype), w_q, w_scale)
    torch.cuda.synchronize(w_q.device)
