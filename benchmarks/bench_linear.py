"""单层 decode/小 batch 基准(5090 / Thor 通用):python benchmarks/bench_linear.py [--fmt nvfp4|rtr3|all] [--sweep-ri]

方法学(和旧版 bench_rtr3_*.py 的区别):
* 轮转多份权重,总量 ≥ 3×L2(5090 L2=96 MiB,Thor 32 MiB)。旧脚本反复读同一份权重,
  7B 的 qkv/o_proj(3-bit 只有 5~6 MB)整份驻留 L2,测出来是 L2 带宽而不是显存带宽。
* 整串调用录进一个 CUDA Graph 回放,排除 launch 开销;报每次调用的平均时间。
* 带宽 = 每次调用实际读的权重字节(含 scale)/ 时间,和 bwcal 实测的 DRAM 读带宽比。
"""
import argparse
import time

import torch

import vllm_lamq  # noqa: F401
from vllm import _custom_ops as vops

dev = torch.device("cuda:0")
props = torch.cuda.get_device_properties(dev)
L2 = props.L2_cache_size


def measure_dram_read_bw() -> float:
    n = 512 * 1024 * 1024 // 4
    a = torch.empty(n, device=dev).uniform_()
    a.sum()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        a.sum()
    torch.cuda.synchronize()
    bw = n * 4 * 10 / (time.perf_counter() - t0) / 1e9
    del a
    return bw


def bench_calls(fns, reps=20) -> float:
    """fns: 一组闭包(每个读不同的权重副本),整串录进 graph,返回单次调用 us。"""
    for f in fns:
        f()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for f in fns:
            f()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for f in fns:
            f()
    # 按时间预热 1 s(不是固定次数):Thor 上刚分配完大块内存后,前几百毫秒的计时会慢 30% 以上,
    # 只回放 3 次时,同一层先测的 M 比后测的 M 慢,看起来像 M 越大越快(roofline_decode 第一版就是这样)
    t_end = time.perf_counter() + 1.0
    while time.perf_counter() < t_end:
        g.replay()
        torch.cuda.synchronize()
    # 取 3 段计时的中位数:Thor 上刚分配完大块内存后的第一段计时会慢 30% 左右(原因未查清,
    # 不是 GPU/EMC 降频 —— 两者都已锁定),单次计时会把它当成 kernel 本身的差异
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(reps):
            g.replay()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) / (reps * len(fns)) * 1e6)
    return sorted(ts)[1]


def n_copies(bytes_per_copy: int) -> int:
    return max(2, min(64, -(-3 * L2 // bytes_per_copy)))


SHAPES = {
    "7B qkv": (4608, 3584), "7B o": (3584, 3584), "7B gate_up": (37888, 3584), "7B down": (3584, 18944),
    "14B qkv": (7168, 5120), "14B gate_up": (27648, 5120), "14B down": (5120, 13824),
}
LAYERS_7B = {"7B qkv": 28, "7B o": 28, "7B gate_up": 28, "7B down": 28}


def make_nvfp4(N, K):
    w = (torch.randn((N, K), device=dev) * 0.05).bfloat16()
    gs = torch.tensor([448.0 * 6.0 / w.float().abs().max().item()], device=dev)
    q, sf = vops.scaled_fp4_quant(w, gs)
    return q, sf, gs


def bench_nvfp4(Ms, sweep_ri, bw_ref):
    print("\n=== NVFP4: W4A16 GEMV / W4A16 mma(均含 rht128) vs RHT+激活量化+cutlass FP4 vs BF16 cuBLAS ===")
    print(f"{'layer':12s} {'M':>3s} | {'gemv':>8s} {'GB/s':>6s} {'%BW':>4s} | {'mma':>8s} {'%BW':>4s} | "
          f"{'cutlass':>8s} | {'bf16':>8s} | best ri")
    tot = {}
    for name, (N, K) in SHAPES.items():
        wbytes = N * K // 2 + N * K // 16
        nc = n_copies(wbytes)
        ws = [make_nvfp4(N, K) for _ in range(nc)]
        sg = (torch.randint(0, 2, (K,), device=dev) * 2 - 1).float()
        nb = n_copies(N * K * 2)
        wb = [(torch.randn((N, K), device=dev) * 0.05).bfloat16() for _ in range(min(nb, 8))]
        for M in Ms:
            x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
            xr = torch.empty_like(x)
            out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
            a_gs = torch.tensor([10.0], device=dev)
            res = {}
            for ri in ((0, 2, 4, 8) if sweep_ri else (0,)):
                fns = [(lambda q=q, sf=sf, gs=gs, ri=ri: (
                    torch.ops.lamq.rht128(x, sg, xr),
                    torch.ops.lamq.nvfp4_gemv(xr, q, sf, 1.0 / gs, out, ri))) for q, sf, gs in ws]
                res[ri] = bench_calls(fns)
            u_g = res[0]
            best_ri = min(res, key=res.get)
            u_mma = float("nan")
            if M <= 16:
                u_mma = bench_calls([(lambda q=q, sf=sf, gs=gs: (
                    torch.ops.lamq.rht128(x, sg, xr),
                    torch.ops.lamq.nvfp4_mma(xr, q, sf, 1.0 / gs, out))) for q, sf, gs in ws])
            fns_c = [(lambda q=q, sf=sf, gs=gs: torch.ops.lamq.nvfp4_linear(
                x, sg, a_gs, q, sf, 1.0 / (a_gs * gs), 1.0 / gs)) for q, sf, gs in ws]
            import vllm_lamq.ops as lo
            old = lo._ENV_NVFP4_MAX_M
            lo._ENV_NVFP4_MAX_M = "0"  # 强制 cutlass 分支
            u_c = bench_calls(fns_c)
            lo._ENV_NVFP4_MAX_M = old
            u_b = bench_calls([(lambda w=w: torch.mm(x, w.t(), out=out)) for w in wb])
            bw = wbytes / (u_g * 1e-6) / 1e9
            bw_m = wbytes / (u_mma * 1e-6) / 1e9
            tag = f"{best_ri}({res[best_ri]:.1f}us)" if sweep_ri and best_ri != 0 else "auto"
            print(f"{name:12s} {M:3d} | {u_g:6.1f}us {bw:6.0f} {bw / bw_ref * 100:3.0f}% | "
                  f"{u_mma:6.1f}us {bw_m / bw_ref * 100:3.0f}% | {u_c:6.1f}us | {u_b:6.1f}us | {tag}")
            if name in LAYERS_7B:
                t = tot.setdefault(M, [0.0, 0.0, 0.0, 0.0])
                t[0] += u_g * 28; t[1] += u_mma * 28; t[2] += u_c * 28; t[3] += u_b * 28
        del ws, wb
        torch.cuda.empty_cache()
    print("7B 全部 28 层线性层合计(ms):")
    for M, (g, mm, c, b) in tot.items():
        print(f"  M={M:2d}: gemv {g / 1e3:6.2f} | mma {mm / 1e3:6.2f} | cutlass {c / 1e3:6.2f} | bf16 {b / 1e3:6.2f}")


def bench_rtr3(Ms, bw_ref):
    import vllm_lamq.ops as lo
    pair = lo.rtr3_pair_lut_supported(dev)
    print("\n=== rtr3:rht128 + rtr3_linear(按 M 自动选 GEMV / 反量化+cuBLAS) ===")
    print(f"成对查表 GEMV(128 KB smem):{'启用' if pair else '不支持(smem/block 不足 128 KB)'}")
    print(f"{'layer':12s} {'M':>3s} | {'rtr3':>8s} {'GB/s':>6s} {'%BW':>4s} | {'gemv':>8s} | {'pair':>8s} | "
          f"{'mma':>8s} | {'deq+mm':>8s}")
    lut = torch.randn((4096,), device=dev).half()
    lut2 = lo.rtr3_make_lut2(lut) if pair else None
    tot = {}
    for name, (N, K) in SHAPES.items():
        wpr = K * 3 // 32
        wbytes = N * wpr * 4 + N * 2
        nc = n_copies(wbytes)
        ws = [(torch.randint(-2**31, 2**31 - 1, (N, wpr), device=dev, dtype=torch.int32),
               (torch.rand((N,), device=dev) * 0.02).half()) for _ in range(nc)]
        sg = (torch.randint(0, 2, (K,), device=dev) * 2 - 1).float()
        for M in Ms:
            x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
            xr = torch.empty_like(x)
            out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
            u = bench_calls([(lambda c=c, sc=sc: (torch.ops.lamq.rht128(x, sg, xr),
                                                  torch.ops.lamq.rtr3_linear(xr, c, sc, lut, out, lut2))) for c, sc in ws])
            u_g = bench_calls([(lambda c=c, sc=sc: torch.ops.lamq.rtr3_gemv(xr, c, sc, lut, out)) for c, sc in ws])
            u_p = float("nan")
            if pair:
                u_p = bench_calls([(lambda c=c, sc=sc: torch.ops.lamq.rtr3_gemv_pair(xr, c, sc, lut2, out)) for c, sc in ws])
            u_mma = float("nan")
            if M <= 16 and K % 256 == 0:
                tbl = lut2 if pair else lut
                u_mma = bench_calls([(lambda c=c, sc=sc: torch.ops.lamq.rtr3_mma(xr, c, sc, tbl, out)) for c, sc in ws])
            u_m = bench_calls([(lambda c=c, sc=sc: torch.ops.lamq.rtr3_matmul(xr, c, sc, lut, out)) for c, sc in ws[:4]], reps=5)
            bw = wbytes / (u * 1e-6) / 1e9
            print(f"{name:12s} {M:3d} | {u:6.1f}us {bw:6.0f} {bw / bw_ref * 100:3.0f}% | {u_g:6.1f}us | {u_p:6.1f}us | "
                  f"{u_mma:6.1f}us | {u_m:6.1f}us")
            if name in LAYERS_7B:
                t = tot.setdefault(M, [0.0, 0.0])
                t[0] += u * 28
                t[1] += u_mma * 28
        del ws
        torch.cuda.empty_cache()
    print("7B 全部 28 层线性层合计(ms):")
    for M, (v, vm) in tot.items():
        print(f"  M={M:2d}: rtr3_linear {v / 1e3:6.2f} | rtr3_mma {vm / 1e3:6.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", default="all", choices=["all", "nvfp4", "rtr3"])
    ap.add_argument("--ms", default="1,2,4,8,16")
    ap.add_argument("--sweep-ri", action="store_true")
    args = ap.parse_args()
    Ms = [int(m) for m in args.ms.split(",")]
    bw = measure_dram_read_bw()
    print(f"=== {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs, "
          f"L2 {L2 / 2**20:.0f} MiB) | 实测 DRAM 读带宽 {bw:.0f} GB/s ===")
    if args.fmt in ("all", "nvfp4"):
        bench_nvfp4(Ms, args.sweep_ri, bw)
    if args.fmt in ("all", "rtr3"):
        bench_rtr3(Ms, bw)


if __name__ == "__main__":
    main()
