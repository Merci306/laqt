"""PDL / 权重预取的 A/B(阶段 5:kernel 间调度):python benchmarks/bench_pdl.py [--fmt nvfp4|rtr3] [--ms 1,4,8]

按 Qwen2.5-7B 的真实顺序(28 层 × qkv → o → gate_up → down)把 112 对 "rht128 → mma" 录进一个 CUDA Graph,
每层用不同的随机权重(nvfp4 共 3.7 GB / rtr3 共 2.8 GB,远大于 L2),比较 4 种启动选项下每步线性层的时间:
  pdl=0 pf=0  原来的启动方式
  pdl=0 pf=1  只加 nvfp4_mma 的寄存器双缓冲预取
  pdl=1 pf=0  只加 PDL(rht128 提前放行;mma 先读权重 / 灌查找表,再等 rht128)
  pdl=1 pf=1  两者都开(默认)
下限 = 权重字节 / 显存读带宽(benchmarks/roofline_decode.py 的流式读上限)。
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_linear import dev, make_nvfp4, props  # noqa: E402
from roofline_decode import dram_read_ceiling  # noqa: E402

import vllm_lamq  # noqa: E402,F401
import vllm_lamq.ops as lo  # noqa: E402

SHAPES = [(4608, 3584), (3584, 3584), (37888, 3584), (3584, 18944)]
N_LAYERS = 28


OPTS = [(0, 0), (0, 1), (1, 0), (1, 1)]


def capture(fn):
    fn()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        fn()
    return g


def replay_ms(g, reps):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e3


def ab_graphs(step, rounds=7, reps=10, warm_s=3.0):
    """4 种启动选项各录一个 graph(启动属性在录制时就固定进 graph),先轮流预热 warm_s 秒,
    再交替测 rounds 轮(每轮换起点),取中位数。Thor 上刚分配完大块内存后的前几段计时会慢 30% 以上,
    顺序测量会把这种漂移算成选项之间的差别(第一版就是这样测出了互相矛盾的数)。"""
    graphs = {}
    for p, f in OPTS:
        vllm_lamq._C.set_launch_options(p, f)
        graphs[(p, f)] = capture(step)
    vllm_lamq._C.set_launch_options(-1, -1)
    t_end = time.perf_counter() + warm_s
    while time.perf_counter() < t_end:
        for g in graphs.values():
            g.replay()
        torch.cuda.synchronize()
    res = {o: [] for o in OPTS}
    for r in range(rounds):
        for o in OPTS[r % 4:] + OPTS[:r % 4]:
            res[o].append(replay_ms(graphs[o], reps))
    del graphs
    return {o: sorted(v)[len(v) // 2] for o, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", default="nvfp4", choices=["nvfp4", "rtr3"])
    ap.add_argument("--ms", default="1,4,8")
    args = ap.parse_args()
    Ms = [int(m) for m in args.ms.split(",")]
    bw = dram_read_ceiling()
    signs = {K: (torch.randint(0, 2, (K,), device=dev) * 2 - 1).float() for K in (3584, 18944)}

    layers, total = [], 0
    pair = lo.rtr3_pair_lut_supported(dev)
    for _ in range(N_LAYERS):
        for N, K in SHAPES:
            if args.fmt == "nvfp4":
                q, sf, gs = make_nvfp4(N, K)
                layers.append((N, K, q, sf, (1.0 / gs).contiguous()))
                total += N * K // 2 + N * K // 16
            else:
                c = torch.randint(-2**31, 2**31 - 1, (N, K * 3 // 32), device=dev, dtype=torch.int32)
                sc = (torch.rand((N,), device=dev) * 0.02).half()
                layers.append((N, K, c, sc, None))
                total += N * (K * 3 // 32) * 4 + N * 2
    lut = torch.randn((4096,), device=dev).half()
    lut2 = lo.rtr3_make_lut2(lut) if pair else None
    floor_ms = total / (bw * 1e9) * 1e3
    print(f"=== {props.name} | {args.fmt} | 112 对 rht128→mma,权重 {total / 1e9:.2f} GB | 读带宽上限 {bw:.0f} GB/s"
          f" → 字节下限 {floor_ms:.2f} ms/步 ===")
    print(f"{'M':>3s} | " + " | ".join(f"pdl={p} pf={f}" for p in (0, 1) for f in (0, 1)) + " | 最好 vs 原来")

    for M in Ms:
        xs = {K: torch.randn((M, K), device=dev, dtype=torch.bfloat16) for K in (3584, 18944)}
        xr = {K: torch.empty_like(v) for K, v in xs.items()}
        outs = {N: torch.empty((M, N), device=dev, dtype=torch.bfloat16) for N, _ in SHAPES}

        def step():
            for N, K, a, b, ig in layers:
                torch.ops.lamq.rht128(xs[K], signs[K], xr[K])
                if args.fmt == "nvfp4":
                    torch.ops.lamq.nvfp4_mma(xr[K], a, b, ig, outs[N])
                else:
                    torch.ops.lamq.rtr3_linear(xr[K], a, b, lut, outs[N], lut2)

        res = ab_graphs(step)
        base = res[(0, 0)]
        best = min(res.values())
        cells = " | ".join(f"{res[(p, f)]:6.3f} ms {floor_ms / res[(p, f)] * 100:3.0f}%" for p in (0, 1) for f in (0, 1))
        print(f"{M:3d} | {cells} | {base / best:5.3f}× (省 {(base - best) * 1e3:5.0f} us/步)")


if __name__ == "__main__":
    main()
