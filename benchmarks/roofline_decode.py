"""Decode 的 roofline 与 kernel 衔接开销(5090 / Thor 通用):python benchmarks/roofline_decode.py [--ms 1,2,4,8,16,32]

1. 显存读带宽上限:Triton 流式读 kernel(128-bit 向量读、2 GiB、取最好的一次)。
   旧的 bench_linear 用 torch.sum 估带宽,偏低(5090 上 w8a16 实测超过了它)。
2. CUDA Graph 里每个 kernel 的固定开销:N 个空 kernel 录成一个 graph,回放时间 / N。
   decode 每步约 500 个 kernel,这个数乘上去就是"衔接空泡"的量级。
3. 每层 decode 路径:rht128、nvfp4_mma 各自单独计时,再按模型里的顺序成对计时(rht128→mma),
   以及插件真实分发的 nvfp4_linear(M 大时会切到 RHT+激活量化+cutlass);lm_head 用 int8 Triton W8A16。
   轮转 ≥3×L2 的权重副本,整串录进 CUDA Graph(bench_linear.bench_calls)。
   注意:倒数 1/gs 预先算好再放进闭包,否则每次调用都会多录一个除法 kernel(旧 bench_linear 有这个问题)。
4. 按 Qwen2.5-7B(28 层)汇总每步:字节下限、实测 kernel 时间、效率。
"""
import argparse
import os
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_linear import L2, bench_calls, dev, make_nvfp4, n_copies, props  # noqa: E402

import vllm_lamq  # noqa: E402,F401
import vllm_lamq.ops as lo  # noqa: E402
from vllm_lamq.dsl.w8a16 import quantize_int8_per_row  # noqa: E402  (同时注册 lamq::w8a16_linear)

LAYERS = {"qkv": (4608, 3584), "o": (3584, 3584), "gate_up": (37888, 3584), "down": (3584, 18944)}
LM_HEAD = (152064, 3584)
N_LAYERS = 28


@triton.jit
def _stream_read(p, out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    # 注意:Blackwell 的 ptxas 不接受 .cg 与 L1::evict_first 同时出现,只留驱逐策略
    v = tl.load(p + offs, mask=offs < n, other=0, eviction_policy="evict_first")
    tl.store(out + pid, tl.sum(v, axis=0))


@triton.jit
def _noop(p):
    tl.store(p + tl.program_id(0), 1)


def dram_read_ceiling() -> float:
    n = (2 << 30) // 4
    a = torch.ones(n, dtype=torch.int32, device=dev)
    best = 0.0
    for block in (4096, 8192):
        grid = (triton.cdiv(n, block),)
        out = torch.empty(grid[0], dtype=torch.int32, device=dev)
        for warps in (4, 8):
            for _ in range(2):
                _stream_read[grid](a, out, n, BLOCK=block, num_warps=warps)
            torch.cuda.synchronize()
            for _ in range(5):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                _stream_read[grid](a, out, n, BLOCK=block, num_warps=warps)
                e.record()
                e.synchronize()
                best = max(best, n * 4 / (s.elapsed_time(e) * 1e-3) / 1e9)
        del out
    del a
    torch.cuda.empty_cache()
    return best


def graph_kernel_overhead(ctas: int, nk: int = 256) -> float:
    buf = torch.zeros(max(ctas, 1), dtype=torch.int32, device=dev)
    return bench_calls([lambda: _noop[(ctas,)](buf)] * nk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="1,2,4,8,16,32")
    args = ap.parse_args()
    Ms = [int(m) for m in args.ms.split(",")]

    bw = dram_read_ceiling()
    sms = props.multi_processor_count
    ov1 = graph_kernel_overhead(1)
    ovf = graph_kernel_overhead(sms)
    print(f"=== {props.name} (sm_{props.major}{props.minor}, {sms} SMs, L2 {L2 / 2**20:.0f} MiB)")
    print(f"显存读带宽上限(Triton 流式读,2 GiB):{bw:.0f} GB/s")
    print(f"CUDA Graph 里每个 kernel 的固定开销:1 个 CTA 的空 kernel {ov1:.2f} us,{sms} 个 CTA 的空 kernel {ovf:.2f} us")
    print(f"nvfp4 分发拐点:M <= {min(16, lo._get_nvfp4_small_m(dev))} 走 rht128 + nvfp4_mma,否则 RHT+激活量化 + cutlass FP4\n")

    hdr = (f"{'layer':8s} {'M':>3s} | {'MB':>6s} {'下限us':>7s} | {'rht128':>7s} {'mma':>7s} {'mma效率':>7s} | "
           f"{'rht→mma':>8s} {'效率':>5s} | {'真实分发':>8s} {'效率':>5s}")
    print(hdr)
    per_step = {M: {"bytes": 0.0, "rht": 0.0, "mma": 0.0, "pair": 0.0, "op": 0.0} for M in Ms}
    for name, (N, K) in LAYERS.items():
        wbytes = N * K // 2 + N * K // 16
        nc = n_copies(wbytes)
        ws = []
        for _ in range(nc):
            q, sf, gs = make_nvfp4(N, K)
            ws.append((q, sf, (1.0 / gs).contiguous()))
        sg = (torch.randint(0, 2, (K,), device=dev) * 2 - 1).float()
        a_gs = torch.tensor([10.0], device=dev)
        for M in Ms:
            x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
            xr = torch.empty_like(x)
            out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
            floor_us = wbytes / (bw * 1e9) * 1e6
            t_rht = bench_calls([lambda: torch.ops.lamq.rht128(x, sg, xr)] * nc)
            t_mma = t_pair = float("nan")
            if M <= 16:
                t_mma = bench_calls([(lambda q=q, sf=sf, ig=ig: torch.ops.lamq.nvfp4_mma(xr, q, sf, ig, out))
                                     for q, sf, ig in ws])
                t_pair = bench_calls([(lambda q=q, sf=sf, ig=ig: (torch.ops.lamq.rht128(x, sg, xr),
                                                                  torch.ops.lamq.nvfp4_mma(xr, q, sf, ig, out)))
                                      for q, sf, ig in ws])
            alphas = [(1.0 / (a_gs * (1.0 / ig))).contiguous() for _, _, ig in ws]
            t_op = bench_calls([(lambda q=q, sf=sf, ig=ig, al=al: torch.ops.lamq.nvfp4_linear(x, sg, a_gs, q, sf, al, ig))
                                for (q, sf, ig), al in zip(ws, alphas)])
            print(f"{name:8s} {M:3d} | {wbytes / 1e6:6.1f} {floor_us:7.1f} | {t_rht:7.2f} {t_mma:7.2f} "
                  f"{floor_us / t_mma * 100:6.0f}% | {t_pair:8.2f} {floor_us / t_pair * 100:4.0f}% | "
                  f"{t_op:8.2f} {floor_us / t_op * 100:4.0f}%")
            d = per_step[M]
            d["bytes"] += wbytes * N_LAYERS
            d["rht"] += t_rht * N_LAYERS
            d["mma"] += t_mma * N_LAYERS
            d["pair"] += t_pair * N_LAYERS
            d["op"] += t_op * N_LAYERS
        del ws
        torch.cuda.empty_cache()

    # lm_head:int8 逐行 + Triton W8A16
    N, K = LM_HEAD
    lm_bytes = N * K + N * 4
    nc = n_copies(lm_bytes)
    lws = []
    for _ in range(nc):
        w = torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.02
        lws.append(quantize_int8_per_row(w))
        del w
    torch.cuda.empty_cache()
    lm = {}
    for M in Ms:
        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
        lm[M] = bench_calls([(lambda q=q, s=s: torch.ops.lamq.w8a16_linear(x, q, s)) for q, s in lws], reps=10)
    del lws
    torch.cuda.empty_cache()

    print(f"\n=== 每个 decode step(Qwen2.5-7B,{N_LAYERS} 层线性层 + lm_head)的 roofline 汇总 ===")
    print(f"{'M':>3s} | {'线性层MB':>8s} {'下限us':>7s} {'实测us':>7s} {'效率':>5s} {'其中rht':>7s} | "
          f"{'lm_head下限':>10s} {'实测':>7s} {'效率':>5s} | {'合计下限':>8s} {'合计实测':>8s}")
    for M in Ms:
        d = per_step[M]
        lin_floor = d["bytes"] / (bw * 1e9) * 1e6
        lm_floor = lm_bytes / (bw * 1e9) * 1e6
        lin = d["op"]
        rht_part = d["rht"] if M <= min(16, lo._get_nvfp4_small_m(dev)) else 0.0
        print(f"{M:3d} | {d['bytes'] / 1e6:8.0f} {lin_floor:7.0f} {lin:7.0f} {lin_floor / lin * 100:4.0f}% {rht_part:7.0f} | "
              f"{lm_floor:10.0f} {lm[M]:7.0f} {lm_floor / lm[M] * 100:4.0f}% | {lin_floor + lm_floor:8.0f} {lin + lm[M]:8.0f}")
    print(f"\n算术强度(W4A16,每个权重 0.5625 B):M=1 时 {2 / 0.5625:.1f} FLOP/B,M=16 时 {32 / 0.5625:.0f} FLOP/B;"
          f"本机 roofline 拐点 = 张量核峰值 / {bw:.0f} GB/s。")


if __name__ == "__main__":
    main()
