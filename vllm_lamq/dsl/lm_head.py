"""lm_head 的量化变体(插件与 eval_ppl_kl.py 共用),LAMQ_LMHEAD 选择:

  int8  (默认)int8 逐行对称,Triton W8A16                        字节 = 1/2 bf16
  int4        int4 每 128 个一组对称(fp16 scale),Triton W4A16   字节 ≈ 1/4 bf16
  int4r       同上,但量化前沿 K 做 Block-128 RHT,运行时先旋转 x
  nvfp4       RHT + NVFP4(E2M1,每 16 个一个 E4M3 scale),复用手写 CUDA 的 nvfp4_mma   字节 ≈ 0.28 bf16
  bf16        不量化(vLLM 原实现)

全部在加载时由 bf16 权重现场量化,不需要重新打包 checkpoint。

为什么 int4 之外还要 nvfp4(阶段 4,量化映射):Triton 的 W4A16 每个权重解出来都要以 bf16 换成 tl.dot 的
操作数布局,字节减半后只吃到 71%(5090)/ 84%(Thor)的带宽;nvfp4_mma 用 Blackwell 的 cvt e2m1x2→f16x2
指令解码,K 维置换让解出的寄存器直接就是 mma 的 A 片段,两台机器上都是 95–98% 带宽(M=1:5090 186 µs、
Thor 1230 µs,int8 是 328 / 2171 µs)。代价:batch > 8 时按 8 行一片循环(每片重读一遍权重),而且精度
明显差于 int8(KL 0.060 vs 0.0315),所以只作为小 batch 低延迟的可选项。
"""
from __future__ import annotations

import torch

import vllm_lamq.ops  # noqa: F401  (注册 lamq::rht128 / lamq::nvfp4_mma)

from . import w4a16, w8a16

MODES = ("int8", "int4", "int4r", "nvfp4")
_SIGN_SEED = 20261216
_NVFP4_SLICE = 8  # nvfp4_mma 的 NT=1 版本最多 8 个 token;NT=2(9..16)在 5090 上慢 2.6 倍,不用


def rht_signs(K: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(_SIGN_SEED)
    return (torch.randint(0, 2, (K,), generator=g) * 2 - 1).float().to(device)


def _rotate(w: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    w_rot = torch.empty_like(w)
    torch.ops.lamq.rht128(w.contiguous(), signs, w_rot)
    return w_rot


def quantize(w: torch.Tensor, mode: str) -> dict[str, torch.Tensor]:
    if mode == "int8":
        q, s = w8a16.quantize_int8_per_row(w)
        return {"q": q, "s": s}
    if mode == "int4":
        q, s = w4a16.quantize_int4_g128(w)
        return {"q": q, "s": s}
    signs = rht_signs(w.shape[1], w.device)
    w_rot = _rotate(w, signs)
    if mode == "int4r":
        q, s = w4a16.quantize_int4_g128(w_rot)
        return {"q": q, "s": s, "signs": signs}
    if mode == "nvfp4":
        from vllm import _custom_ops as vops

        gs = torch.tensor([448.0 * 6.0 / w_rot.float().abs().max().item()], device=w.device, dtype=torch.float32)
        q, sf = vops.scaled_fp4_quant(w_rot, gs)  # [N, K/2] uint8 + cutlass 128×4 swizzle 的 E4M3 scale
        return {"q": q, "s": sf, "signs": signs, "inv_gs": (1.0 / gs).contiguous()}
    raise ValueError(f"unknown lm_head mode {mode!r}")


def apply(x: torch.Tensor, t: dict[str, torch.Tensor], mode: str) -> torch.Tensor:
    if mode == "int8":
        return torch.ops.lamq.w8a16_linear(x, t["q"], t["s"])
    if mode == "int4":
        return torch.ops.lamq.w4a16_linear(x, t["q"], t["s"])
    x = x.contiguous()
    xr = torch.empty_like(x)
    torch.ops.lamq.rht128(x, t["signs"], xr)
    if mode == "int4r":
        return torch.ops.lamq.w4a16_linear(xr, t["q"], t["s"])
    M = xr.shape[0]
    out = torch.empty((M, t["q"].shape[0]), device=x.device, dtype=x.dtype)
    for m0 in range(0, M, _NVFP4_SLICE):
        m1 = min(m0 + _NVFP4_SLICE, M)
        torch.ops.lamq.nvfp4_mma(xr[m0:m1], t["q"], t["s"], t["inv_gs"], out[m0:m1])
    return out


def warmup(t: dict[str, torch.Tensor], mode: str, dtype: torch.dtype) -> None:
    """Triton 版:加载后把 4 个 M 桶都编译 / 调好,服务时不再 JIT。nvfp4 是预编译的 CUDA kernel,不用。"""
    if mode == "int8":
        w8a16.warmup(t["q"], t["s"], dtype)
    elif mode in ("int4", "int4r"):
        w4a16.warmup(t["q"], t["s"], dtype)
