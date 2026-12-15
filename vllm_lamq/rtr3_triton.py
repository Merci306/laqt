from __future__ import annotations
import torch
import triton
import triton.language as tl


@triton.jit
def _rtr3_matmul_kernel(
    X, C, S, LUT, OUT,
    M, N, K, WPR,
    stride_xm, stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N
    m_c = tl.where(m_mask, offs_m, 0).to(tl.int64)
    n_c = tl.where(n_mask, offs_n, 0).to(tl.int64)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    base_c = C + n_c[:, None] * WPR

    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        cols_c = tl.where(k_mask, offs_k, 0)

        bp = (K - 1 - cols_c) * 3
        wi = (bp >> 5).to(tl.int64)
        off = (bp & 31).to(tl.uint64)

        w0 = tl.load(
            base_c + wi[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0,
        ).to(tl.uint32, bitcast=True).to(tl.uint64)
        w1 = tl.load(
            base_c + wi[None, :] + 1,
            mask=n_mask[:, None] & k_mask[None, :] & ((wi[None, :] + 1) < WPR),
            other=0,
        ).to(tl.uint32, bitcast=True).to(tl.uint64)

        st = (((w0 | (w1 << 32)) >> off[None, :]) & 4095).to(tl.int32)
        wh = tl.load(LUT + st, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        xh = tl.load(
            X + m_c[:, None] * stride_xm + offs_k[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float16)

        acc = tl.dot(xh, tl.trans(wh), acc)

    sc = tl.load(S + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    y = (acc * sc[None, :]).to(OUT.dtype.element_ty)
    tl.store(
        OUT + offs_m[:, None] * stride_om + offs_n[None, :],
        y,
        mask=m_mask[:, None] & n_mask[None, :],
    )


def rtr3_matmul_forward(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    lut: torch.Tensor,
    out: torch.Tensor,
) -> None:
    M, K = x.shape
    N, WPR = codes.shape
    if M == 0 or N == 0:
        return
    if M <= 16:
        BLOCK_M, BLOCK_N, BLOCK_K, warps, stages = 16, 64, 64, 4, 2
    elif M <= 32:
        BLOCK_M, BLOCK_N, BLOCK_K, warps, stages = 32, 64, 64, 4, 2
    else:
        BLOCK_M, BLOCK_N, BLOCK_K, warps, stages = 64, 64, 64, 4, 2

    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    with torch.cuda.device(x.device):
        _rtr3_matmul_kernel[grid](
            x, codes, scales, lut, out,
            M, N, K, WPR,
            x.stride(0), out.stride(0),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, GROUP_M=8,
            num_warps=warps, num_stages=stages,
        )
