"""算子正确性测试(5090 / Thor 通用):python tests/test_kernels.py

1. nvfp4_gemv / nvfp4_mma(W4A16)对 fp32 反量化参考:M=1..16、N 不是 128 倍数、bf16/fp16。
2. nvfp4_linear 两条分支(mma / 激活量化 + cutlass)都对 fp32 参考。
3. rht128_nvfp4_quant 与 "rht128 + vLLM scaled_fp4_quant" 对拍(scale 差 ≤1 ULP,填充行全 0)。
4. rtr3_gemv / rtr3_gemv_pair / rtr3_mma 与 rtr3_dequant + mm 互相对拍,rtr3_linear 各分发分支整体对拍。
5. NVFP4 LDLQ:H=I 时必须退化为 RTN;相关 H 下代理损失必须低于 RTN。
6. dsl/w8a16(Triton,lm_head 用)对 int8 反量化 fp32 参考,M=1..300、N/K 非块整数倍、bf16/fp16。
7. dsl/w4a16(int4 g128)对 int4 反量化 fp32 参考;int4r(RHT + int4)整体对拍。
8. PDL / 权重预取的 4 种启动选项,在 eager 与 CUDA Graph 回放下与基线逐位相同(链式 4 层,暴露读写竞争)。
"""
import sys

import torch

import vllm_lamq  # noqa: F401
from vllm import _custom_ops as vops

dev = torch.device("cuda:0")
torch.manual_seed(0)
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=dev)
FAILS = []


def check(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {msg}")
    if not ok:
        FAILS.append(name)


def unswizzle_sf(sf_swz: torch.Tensor, N: int, K: int) -> torch.Tensor:
    N_pad = sf_swz.shape[0]
    return (sf_swz.view(torch.uint8).reshape(N_pad // 128, K // 64, 32, 4, 4)
            .permute(0, 3, 2, 1, 4).reshape(N_pad, K // 16)[:N])


def dequant_nvfp4(q: torch.Tensor, sf_swz: torch.Tensor, gs: torch.Tensor, N: int, K: int) -> torch.Tensor:
    lo = E2M1[(q & 0x0F).long()]
    hi = E2M1[((q >> 4) & 0x0F).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(N, K)
    sf = unswizzle_sf(sf_swz, N, K).view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)
    return vals * sf / gs.float()


def quant_weight(N, K, dtype):
    w = (torch.randn((N, K), device=dev) * 0.05).to(dtype)
    w[:, ::97] *= 8.0  # 制造块内离群值,让 scale 分布更散
    b_gs = torch.tensor([448.0 * 6.0 / w.float().abs().max().item()], device=dev)
    q, sf = vops.scaled_fp4_quant(w, b_gs)
    return q, sf, b_gs


def rel_err(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


# ---------------------------------------------------------------- 1. nvfp4_gemv
print("=== 1. nvfp4_gemv (W4A16) vs fp32 dequant reference ===")
for dtype in (torch.bfloat16, torch.float16):
    for (N, K) in [(3584, 3584), (1040, 1024), (4608, 18944), (256, 64 * 3)]:
        q, sf, b_gs = quant_weight(N, K, dtype)
        w_deq = dequant_nvfp4(q, sf, b_gs, N, K)
        inv = (1.0 / b_gs).contiguous()
        # 输出取整到 bf16 的相对误差约 2^-9;fp32 累加顺序差异远小于此
        tol = 6e-3 if dtype == torch.bfloat16 else 1.5e-3
        worst_g = worst_m = worst_rs = 0.0
        for M in (1, 2, 3, 4, 5, 8, 9, 11, 16):
            x = torch.randn((M, K), device=dev, dtype=dtype)
            ref = x.float() @ w_deq.t()
            for ri in (0, 2, 4, 8):
                out = torch.full((M, N), float("nan"), device=dev, dtype=dtype)
                torch.ops.lamq.nvfp4_gemv(x, q, sf, inv, out, ri)
                e = rel_err(out, ref) if torch.isfinite(out).all() else float("inf")
                worst_g = max(worst_g, e)
            if K % 128 == 0:
                out = torch.full((M, N), float("nan"), device=dev, dtype=dtype)
                torch.ops.lamq.nvfp4_mma(x, q, sf, inv, out)
                e = rel_err(out, ref) if torch.isfinite(out).all() else float("inf")
                worst_m = max(worst_m, e)
                # 行切分版:预取深度 1/2 × 不切 K / 切 3 段 / 自动段数(切 K 时走工作区 + 最后一个 CTA 归约)
                for depth in (1, 2):
                    vllm_lamq._C.set_rs_depth(depth)
                    for splits in (1, 3, -1):
                        out = torch.full((M, N), float("nan"), device=dev, dtype=dtype)
                        torch.ops.lamq.nvfp4_mma_rs(x, q, sf, inv, out, None, splits)
                        e = rel_err(out, ref) if torch.isfinite(out).all() else float("inf")
                        worst_rs = max(worst_rs, e)
                vllm_lamq._C.set_rs_depth(-1)
        name = f"{str(dtype)[6:]} N={N} K={K} M∈1..16"
        check(f"gemv {name} (ri∈auto/2/4/8)", worst_g < tol, f"worst rel_err={worst_g:.2e}")
        if K % 128 == 0:
            check(f"mma  {name}", worst_m < tol, f"worst rel_err={worst_m:.2e}")
            check(f"mma_rs {name} (P∈1/2 × splits∈1/3/auto)", worst_rs < tol, f"worst rel_err={worst_rs:.2e}")

# ---------------------------------------------------------------- 2. nvfp4_linear
print("\n=== 2. nvfp4_linear 两条分支 vs fp32 参考 ===")
max_m = vllm_lamq.ops._get_nvfp4_small_m(dev)
for (N, K) in [(4608, 3584), (3584, 18944)]:
    sg = (torch.randint(0, 2, (K,), device=dev) * 2 - 1).float()
    w = (torch.randn((N, K), device=dev) * 0.05).bfloat16()
    w_rot = torch.empty_like(w)
    torch.ops.lamq.rht128(w, sg, w_rot)
    b_gs = torch.tensor([448.0 * 6.0 / w_rot.float().abs().max().item()], device=dev)
    q, sf = vops.scaled_fp4_quant(w_rot, b_gs)
    w_deq_rot = dequant_nvfp4(q, sf, b_gs, N, K)
    for M in (1, max_m, max_m + 1, 64):
        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
        x_rot = torch.empty_like(x)
        torch.ops.lamq.rht128(x, sg, x_rot)
        ref = x_rot.float() @ w_deq_rot.t()
        a_gs = torch.tensor([448.0 * 6.0 / x_rot.float().abs().max().item()], device=dev)
        alpha = 1.0 / (a_gs * b_gs)
        out = torch.ops.lamq.nvfp4_linear(x, sg, a_gs, q, sf, alpha, 1.0 / b_gs)
        e = rel_err(out, ref)
        branch = "mma" if M <= max_m else "cutlass"
        # mma 分支激活不量化(W4A16),误差只来自输出取整;cutlass 分支多了激活 FP4 量化(约 10%)
        tol = 6e-3 if branch == "mma" else 0.15
        check(f"nvfp4_linear N={N} K={K} M={M} [{branch}]", e < tol, f"rel_err={e:.2e}")
        # bias 尾声融合:mma 分支在 kernel 里加,cutlass 分支在 op 里加;都要等于"不带 bias 的结果 + bias"
        bias = (torch.randn((N,), device=dev) * ref.std()).bfloat16()
        out_b = torch.ops.lamq.nvfp4_linear(x, sg, a_gs, q, sf, alpha, 1.0 / b_gs, bias)
        e_b = rel_err(out_b, ref + bias.float())
        check(f"nvfp4_linear+bias N={N} K={K} M={M} [{branch}]", e_b < tol, f"rel_err={e_b:.2e}")

# ---------------------------------------------------------------- 3. fused quant
print("\n=== 3. rht128_nvfp4_quant vs rht128 + vLLM scaled_fp4_quant ===")
for M, K in [(1, 3584), (7, 3584), (130, 4096), (16, 18944)]:
    x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 2.5
    sg = (torch.randint(0, 2, (K,), device=dev) * 2 - 1).float()
    gs = torch.tensor([448.0 * 6.0 / x.float().abs().max().item()], device=dev)
    x_rot = torch.empty_like(x)
    torch.ops.lamq.rht128(x, sg, x_rot)
    q_ref, sf_ref = vops.scaled_fp4_quant(x_rot, gs)
    M_pad = (M + 127) // 128 * 128
    q = torch.empty((M, K // 2), device=dev, dtype=torch.uint8)
    sf = torch.full((M_pad, K // 16), 7.0, device=dev).to(torch.float8_e4m3fn)  # 故意填脏,验证填充行被清零
    torch.ops.lamq.rht128_nvfp4_quant(x, sg, gs, q, sf)
    a = unswizzle_sf(sf, M_pad, K).to(torch.int16)
    b = unswizzle_sf(sf_ref, M_pad, K).to(torch.int16)
    ulp1 = ((a[:M] - b[:M]).abs() <= 1).float().mean().item()
    exact = (a[:M] == b[:M]).float().mean().item()
    pad_zero = bool((a[M:] == 0).all().item())
    # 参考路径先把旋转结果取整到 bf16 再量化,融合核直接用 fp32 —— 所以只要求 scale ≤1 ULP
    deq = dequant_nvfp4(q, sf, gs, M, K)
    deq_ref = dequant_nvfp4(q_ref, sf_ref, gs, M, K)
    e_f = rel_err(deq, x_rot)
    e_r = rel_err(deq_ref, x_rot)
    check(f"fused quant M={M} K={K}", ulp1 == 1.0 and pad_zero and e_f <= e_r * 1.02,
          f"sf exact={exact * 100:.2f}% ≤1ulp={ulp1 * 100:.2f}% pad_zero={pad_zero} "
          f"quant_err fused/ref={e_f:.4f}/{e_r:.4f}")

# ---------------------------------------------------------------- 4. rtr3
print("\n=== 4. rtr3_gemv vs rtr3_dequant + mm ===")
lut = torch.randn((4096,), device=dev).half()
for (N, K) in [(4608, 3584), (3584, 18944), (2048, 1536 + 128)]:
    wpr = K * 3 // 32
    c = torch.randint(-2**31, 2**31 - 1, (N, wpr), device=dev, dtype=torch.int32)
    sc = (torch.rand((N,), device=dev) * 0.02).half()
    w = torch.empty((N, K), device=dev, dtype=torch.bfloat16)
    torch.ops.lamq.rtr3_dequant(c, sc, lut, w)
    pair = vllm_lamq.ops.rtr3_pair_lut_supported(dev)
    lut2 = vllm_lamq.ops.rtr3_make_lut2(lut) if pair else None
    worst = worst_p = 0.0
    worst_mma = {"lut": 0.0, "lut2": 0.0}
    for M in (1, 2, 3, 4, 7, 8, 9, 16):
        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
        ref = x.float() @ w.float().t()
        out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
        torch.ops.lamq.rtr3_gemv(x, c, sc, lut, out)
        worst = max(worst, rel_err(out, ref))
        if pair:
            out_p = torch.full((M, N), float("nan"), device=dev, dtype=torch.bfloat16)
            torch.ops.lamq.rtr3_gemv_pair(x, c, sc, lut2, out_p)
            worst_p = max(worst_p, rel_err(out_p, ref) if torch.isfinite(out_p).all() else float("inf"))
        if K % 256 == 0:
            for tag, tbl in (("lut", lut), ("lut2", lut2)):
                if tbl is None:
                    continue
                out_m = torch.full((M, N), float("nan"), device=dev, dtype=torch.bfloat16)
                torch.ops.lamq.rtr3_mma(x, c, sc, tbl, out_m)
                e = rel_err(out_m, ref) if torch.isfinite(out_m).all() else float("inf")
                worst_mma[tag] = max(worst_mma[tag], e)
    check(f"rtr3_gemv N={N} K={K} (M∈1..16)", worst < 6e-3, f"worst rel_err={worst:.2e}")
    if pair:
        check(f"rtr3_gemv_pair N={N} K={K} (M∈1..16)", worst_p < 6e-3, f"worst rel_err={worst_p:.2e}")
    if K % 256 == 0:
        # mma 版把 LUT 值取整到 bf16 当 A 操作数(与 prefill 的 rtr3_dequant 同口径),误差略大于 GEMV
        check(f"rtr3_mma N={N} K={K} (M∈1..16, float LUT)", worst_mma["lut"] < 6e-3, f"worst rel_err={worst_mma['lut']:.2e}")
        if pair:
            check(f"rtr3_mma N={N} K={K} (M∈1..16, pair LUT)", worst_mma["lut2"] < 6e-3, f"worst rel_err={worst_mma['lut2']:.2e}")

# rtr3_linear 的分发(GEMV / 成对查表 / mma 按 16 token 切片 / 反量化+cuBLAS)整体对拍
N, K = 3584, 3584
c = torch.randint(-2**31, 2**31 - 1, (N, K * 3 // 32), device=dev, dtype=torch.int32)
sc = (torch.rand((N,), device=dev) * 0.02).half()
w = torch.empty((N, K), device=dev, dtype=torch.bfloat16)
torch.ops.lamq.rtr3_dequant(c, sc, lut, w)
lut2 = vllm_lamq.ops.rtr3_make_lut2(lut) if vllm_lamq.ops.rtr3_pair_lut_supported(dev) else None
worst = 0.0
for M in (1, 5, 8, 12, 16, 17, 33, 48, 64):
    x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
    out = torch.full((M, N), float("nan"), device=dev, dtype=torch.bfloat16)
    torch.ops.lamq.rtr3_linear(x, c, sc, lut, out, lut2)
    worst = max(worst, rel_err(out, x.float() @ w.float().t()) if torch.isfinite(out).all() else float("inf"))
check(f"rtr3_linear 分发 (M∈1..64, pair={lut2 is not None})", worst < 6e-3, f"worst rel_err={worst:.2e}")

# ---------------------------------------------------------------- 5. NVFP4 LDLQ
print("\n=== 5. nvfp4_ldlq_block128 (打包用) ===")


def ldlq_nvfp4(W, U, gs):
    N, K = W.shape
    Ww = W.float().clone()
    q = torch.empty((N, K), dtype=torch.uint8, device=dev)
    sf = torch.empty((N, K // 16), dtype=torch.uint8, device=dev)
    err = torch.empty((N, 128), device=dev)
    for i1 in range(0, K, 128):
        vllm_lamq._C.nvfp4_ldlq_block128_forward(Ww, U[i1:i1 + 128, i1:i1 + 128].contiguous(), q, sf, err, gs, i1)
        if i1 + 128 < K:
            Ww[:, i1 + 128:] -= err @ U[i1:i1 + 128, i1 + 128:]
    deq = E2M1[q.long()] * sf.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1) / gs
    return q, sf, deq


N, K = 512, 1024
W = (torch.randn((N, K), device=dev) * 0.05).bfloat16().float()  # 与 vLLM 路径同一份输入
gs = torch.tensor([448.0 * 6.0 / W.abs().max().item()], device=dev)
# (a) H = I 时没有误差回传,必须退化成逐块 RTN:与 vLLM scaled_fp4_quant 对拍
_, sf_i, deq_i = ldlq_nvfp4(W, torch.eye(K, device=dev), gs)
q_v, sf_v = vops.scaled_fp4_quant(W.bfloat16(), gs)
deq_v = dequant_nvfp4(q_v, sf_v, gs, N, K)
same = (deq_i == deq_v).float().mean().item()
check("LDLQ(H=I) == RTN", same > 0.995, f"逐元素相同 {same * 100:.2f}%(差异来自 W 先取整到 bf16 / scale 的 1 ULP)")
# (b) 有相关性的 H:LDLQ 的代理损失 tr(E H E^T) 必须明显低于 RTN
X = torch.randn((4096, K), device=dev) @ (torch.eye(K, device=dev) + 0.3 * torch.randn((K, K), device=dev) / K ** 0.5)
H = X.t() @ X / X.shape[0]
H.diagonal().add_(0.01 * H.diagonal().mean())
U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
_, _, deq_l = ldlq_nvfp4(W, U, gs)
loss = lambda D: torch.einsum("nk,kj,nj->", W - D, H, W - D).item()
check("LDLQ 代理损失 < RTN", loss(deq_l) < 0.9 * loss(deq_v),
      f"tr(EHEᵀ): LDLQ {loss(deq_l):.4e} vs RTN {loss(deq_v):.4e} ({loss(deq_l) / loss(deq_v):.2f}×)")

# ---------------------------------------------------------------- 6. Triton W8A16(lm_head)
print("\n=== 6. dsl/w8a16(Triton,lm_head 用)vs int8 反量化 fp32 参考 ===")
from vllm_lamq.dsl.w8a16 import quantize_int8_per_row, w8a16_linear  # noqa: E402

for dtype in (torch.bfloat16, torch.float16):
    for (N, K) in [(1000, 1000), (4100, 3584)]:      # N、K 都不是块大小的整数倍,走 mask 路径
        w = (torch.randn((N, K), device=dev) * 0.02).to(dtype)
        q, s = quantize_int8_per_row(w)
        ok_q = bool((q.abs() <= 127).all()) and torch.allclose(
            (q.float() * s[:, None]), w.float(), atol=float(s.max()) * 0.51)
        w_deq = q.float() * s[:, None]
        worst = 0.0
        for M in (1, 5, 16, 17, 33, 100, 300):
            x = torch.randn((M, K), device=dev, dtype=dtype)
            out = w8a16_linear(x, q, s)
            ref = x.float() @ w_deq.t()
            worst = max(worst, rel_err(out, ref) if torch.isfinite(out).all() else float("inf"))
        tol = 6e-3 if dtype == torch.bfloat16 else 1.5e-3
        check(f"w8a16 {str(dtype)[6:]} N={N} K={K} M∈1..300", ok_q and worst < tol,
              f"量化误差≤半步={ok_q} worst rel_err={worst:.2e}")

# ---------------------------------------------------------------- 7. Triton W4A16(int4 lm_head)
print("\n=== 7. dsl/w4a16(int4 g128,组内低/高半字节布局)vs int4 反量化 fp32 参考;RHT 版整体对拍 ===")
from vllm_lamq.dsl import lm_head as lmh  # noqa: E402
from vllm_lamq.dsl.w4a16 import dequantize_int4_g128, quantize_int4_g128, w4a16_linear  # noqa: E402

for dtype in (torch.bfloat16, torch.float16):
    for (N, K) in [(1000, 1024), (4100, 3584)]:         # N 不是 BLOCK_N 的整数倍,走 mask 路径
        w = (torch.randn((N, K), device=dev) * 0.02).to(dtype)
        q, s = quantize_int4_g128(w)
        w_deq = dequantize_int4_g128(q, s)
        half_step = (s.float().repeat_interleave(128, dim=1) * 0.51)
        ok_q = bool(((w_deq - w.float()).abs() <= half_step + 1e-6).all())
        worst = 0.0
        for M in (1, 5, 16, 17, 33, 100, 300):
            x = torch.randn((M, K), device=dev, dtype=dtype)
            out = w4a16_linear(x, q, s)
            worst = max(worst, rel_err(out, x.float() @ w_deq.t()) if torch.isfinite(out).all() else float("inf"))
        tol = 6e-3 if dtype == torch.bfloat16 else 1.5e-3
        check(f"w4a16 {str(dtype)[6:]} N={N} K={K} M∈1..300", ok_q and worst < tol,
              f"量化误差≤半步={ok_q} worst rel_err={worst:.2e}")
# int4r:x_rot·W_rotᵀ 与 x·Wᵀ 只差 int4 量化误差;对"旋转后反量化"的参考则只差累加顺序
N, K = 2048, 3584
w = (torch.randn((N, K), device=dev) * 0.02).bfloat16()
t = lmh.quantize(w, "int4r")
x = torch.randn((8, K), device=dev, dtype=torch.bfloat16)
xr = torch.empty_like(x)
torch.ops.lamq.rht128(x, t["signs"], xr)
e_kernel = rel_err(lmh.apply(x, t, "int4r"), xr.float() @ dequantize_int4_g128(t["q"], t["s"]).t())
e_model = rel_err(lmh.apply(x, t, "int4r"), x.float() @ w.float().t())
check("int4r lm_head(rht128 + w4a16)", e_kernel < 6e-3 and e_model < 0.15,
      f"对旋转参考 {e_kernel:.2e},对 bf16 原权重 {e_model:.2e}(int4 量化本身)")
# nvfp4 lm_head:RHT + vLLM scaled_fp4_quant 打包,复用 nvfp4_mma;M > 8 按 8 行切片
t = lmh.quantize(w, "nvfp4")
w_deq_rot = dequant_nvfp4(t["q"], t["s"], 1.0 / t["inv_gs"], N, K)
worst_k = worst_m = 0.0
for M in (1, 8, 20):
    x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
    xr = torch.empty_like(x)
    torch.ops.lamq.rht128(x, t["signs"], xr)
    y = lmh.apply(x, t, "nvfp4")
    worst_k = max(worst_k, rel_err(y, xr.float() @ w_deq_rot.t()))
    worst_m = max(worst_m, rel_err(y, x.float() @ w.float().t()))
check("nvfp4 lm_head(rht128 + nvfp4_mma,M∈1/8/20)", worst_k < 6e-3 and worst_m < 0.15,
      f"对旋转参考 {worst_k:.2e},对 bf16 原权重 {worst_m:.2e}(NVFP4 量化本身)")

# ---------------------------------------------------------------- 8. PDL / 预取 / CUDA Graph
print("\n=== 8. PDL 与权重预取:4 种启动选项 × eager / CUDA Graph,结果必须与基线逐位相同 ===")
# 链式 4 层(上一层输出是下一层输入):PDL 的 griddepcontrol.wait 放错位置时,下一层会读到旧的 x,
# 这种竞争在 graph 回放里最容易暴露,所以每种选项回放 5 次逐次比较。
N = K = 3584
sg = (torch.randint(0, 2, (K,), device=dev) * 2 - 1).float()
layers = []
for _ in range(4):
    q_, sf_, gs_ = quant_weight(N, K, torch.bfloat16)
    a_gs_ = torch.tensor([10.0], device=dev)
    layers.append((q_, sf_, (1.0 / (a_gs_ * gs_)).contiguous(), (1.0 / gs_).contiguous(), a_gs_))
c3 = torch.randint(-2**31, 2**31 - 1, (N, K * 3 // 32), device=dev, dtype=torch.int32)
sc3 = (torch.rand((N,), device=dev) * 0.002).half()
lut3 = (torch.randn((4096,), device=dev) * 0.5).half()
lut3_2 = vllm_lamq.ops.rtr3_make_lut2(lut3) if vllm_lamq.ops.rtr3_pair_lut_supported(dev) else None


def chain_nvfp4(x):
    for q_, sf_, al_, ig_, ag_ in layers:
        x = torch.ops.lamq.nvfp4_linear(x, sg, ag_, q_, sf_, al_, ig_) * 0.05
    return x


def chain_rtr3(x):
    for _ in range(4):
        xr_ = torch.empty_like(x)
        torch.ops.lamq.rht128(x, sg, xr_)
        y = torch.empty_like(x)
        torch.ops.lamq.rtr3_linear(xr_, c3, sc3, lut3, y, lut3_2)
        x = y
    return x


# nvfp4 的 M=12 / 16 走行切分版(切 K + 最后一个 CTA 归约):graph 回放 5 次都逐位相同,也说明计数器每次都被清零了
for name, fn, Ms in (("nvfp4", chain_nvfp4, (1, 4, 8, 12, 16)), ("rtr3", chain_rtr3, (1, 8, 16))):
    for M in Ms:
        x0 = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
        vllm_lamq._C.set_launch_options(0, 0)
        base = fn(x0.clone())
        mism = []
        for pdl in (0, 1):
            for pf in (0, 1):
                vllm_lamq._C.set_launch_options(pdl, pf)
                if not torch.equal(fn(x0.clone()), base):
                    mism.append(f"eager pdl={pdl} pf={pf}")
                xs = x0.clone()
                s_ = torch.cuda.Stream()
                s_.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s_):
                    fn(xs)
                torch.cuda.current_stream().wait_stream(s_)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s_):
                    yg = fn(xs)
                for _ in range(5):
                    yg.zero_()
                    g.replay()
                    torch.cuda.synchronize()
                    if not torch.equal(yg, base):
                        mism.append(f"graph pdl={pdl} pf={pf}")
                        break
        check(f"{name} 链式 4 层 M={M}:PDL/预取 × eager/graph 与基线逐位相同", not mism, ", ".join(mism))
vllm_lamq._C.set_launch_options(-1, -1)

print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
sys.exit(1 if FAILS else 0)
