"""lm_head 的 W8A16(int8 逐行 scale)skinny GEMM,用 Triton(MLIR)写。

为什么是 lm_head:nsys 实测 Qwen2.5-7B decode 每步里,bf16 的 lm_head(152064×3584 = 1.09 GB)
在 5090 上占 18%、在 Thor 上占约 27%,是线性层之外唯一的大头;其余小 kernel 全部加起来只有 7% / 2%。
decode 是带宽瓶颈,权重字节减半 ≈ 时间减半。

为什么是 int8 逐行而不是 FP8:同样 1 字节,int8 逐行对称量化的 SNR(~40 dB)比 E4M3(~31 dB)高,
而 int8 → bf16 的转换是精确的(|q| ≤ 127 只要 7 个有效位),tl.dot 直接走张量核。
权重在加载时由 bf16 现场量化,不需要重新打包。
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import _tune  # 配置查 dsl/pretuned.json(benchmarks/tune_lm_head.py 生成),查不到才 autotune


def quantize_int8_per_row(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """w: [N, K] → (int8 [N, K], fp32 scale [N]),对称、逐行。分块做,避免 1 GB 级的 fp32 临时张量。"""
    N = w.shape[0]
    q = torch.empty(w.shape, dtype=torch.int8, device=w.device)
    s = torch.empty((N,), dtype=torch.float32, device=w.device)
    step = 8192
    for n0 in range(0, N, step):
        blk = w[n0:n0 + step].float()
        sc = blk.abs().amax(dim=1).clamp(min=1e-12) / 127.0
        q[n0:n0 + step] = torch.round(blk / sc[:, None]).clamp_(-127, 127).to(torch.int8)
        s[n0:n0 + step] = sc
        del blk
    return q, s


def _configs():
    cfgs = []
    for bn in (64, 128, 256):
        for bk in (128, 256):
            for warps in (4, 8):
                for stages in (3, 4):
                    cfgs.append(triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=warps, num_stages=stages))
    return cfgs


@triton.autotune(configs=_configs(), key=["M_BUCKET", "N", "K"])
@triton.jit
def _w8a16_kernel(
    x_ptr, w_ptr, s_ptr, o_ptr,
    M, N, K, M_BUCKET,
    stride_xm, stride_wn, stride_om,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m[:, None] < M
    n_mask = offs_n[:, None] < N
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_mask = (k0 + offs_k)[None, :] < K
        x = tl.load(x_ptrs, mask=m_mask & k_mask, other=0.0)
        w = tl.load(w_ptrs, mask=n_mask & k_mask, other=0)
        acc = tl.dot(x, tl.trans(w.to(x.dtype)), acc)   # int8 → bf16/fp16 精确,fp32 累加
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    s = tl.load(s_ptr + offs_n, mask=offs_n < N, other=0.0)
    out = acc * s[None, :]
    o_ptrs = o_ptr + offs_m[:, None] * stride_om + offs_n[None, :]
    tl.store(o_ptrs, out.to(o_ptr.dtype.element_ty), mask=m_mask & (offs_n[None, :] < N))


_block_m = _tune.block_m


@torch.library.custom_op("lamq::w8a16_linear", mutates_args=())
def w8a16_linear(x: torch.Tensor, w_q: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """x: [M, K] bf16/fp16,w_q: [N, K] int8,w_scale: [N] fp32 → [M, N]。"""
    x = x.contiguous()
    M, K = x.shape
    N = w_q.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    if M == 0:
        return out
    bm = _block_m(M)
    cfg = _tune.pick("w8a16", x.device, bm)
    if cfg is None:
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), triton.cdiv(M, bm))  # noqa: E731
        _w8a16_kernel[grid](
            x, w_q, w_scale, out, M, N, K, bm,
            x.stride(0), w_q.stride(0), out.stride(0),
            BLOCK_M=bm,
        )
    else:
        bn, bk, nw, ns = cfg
        _w8a16_kernel.fn[(triton.cdiv(N, bn), triton.cdiv(M, bm))](
            x, w_q, w_scale, out, M, N, K, bm,
            x.stride(0), w_q.stride(0), out.stride(0),
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw, num_stages=ns,
        )
    return out


@w8a16_linear.register_fake
def _(x, w_q, w_scale) -> torch.Tensor:
    return x.new_empty((x.shape[0], w_q.shape[0]))


def warmup(w_q: torch.Tensor, w_scale: torch.Tensor, dtype: torch.dtype) -> None:
    """加载后把 4 个 M 桶都编译 / 调好,服务时不再 JIT。"""
    K = w_q.shape[1]
    for M in _tune.WARMUP_MS:
        w8a16_linear(torch.zeros((M, K), device=w_q.device, dtype=dtype), w_q, w_scale)
    torch.cuda.synchronize(w_q.device)
