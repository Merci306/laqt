"""nvfp4 小 M 的两种分块对比 + 预取深度 / 切 K 段数扫描(5090 / Thor 通用):python benchmarks/bench_rs.py [--ms 8,12,16]

  old       nvfp4_mma:一个 CTA 16 行,8 个 warp 沿 K 切分,每个 CTA 读整段 x
  rs(P,S)   nvfp4_mma_rs:一个 CTA 128 行(8 个 warp 各 16 行,共用 x),K 再切 S 段;每个 warp 预取深度 P
  cutlass   RHT + 激活 NVFP4 量化 + cutlass FP4 GEMM(W4A4,原来 M > 拐点时走这条)
全部不含 rht128(真实分发的总时间看 roofline_decode.py)。轮转 ≥3×L2 的权重副本、整串录进 CUDA Graph、按时间预热。
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_linear import bench_calls, dev, make_nvfp4, n_copies, props  # noqa: E402
from roofline_decode import dram_read_ceiling  # noqa: E402

import vllm_lamq  # noqa: E402,F401
import vllm_lamq.ops as lo  # noqa: E402

LAYERS = {"qkv": (4608, 3584), "o": (3584, 3584), "gate_up": (37888, 3584), "down": (3584, 18944)}
SPLITS = (1, 2, 4, 8, 12, 16)
DEPTHS = (1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="8,12,16")
    args = ap.parse_args()
    Ms = [int(m) for m in args.ms.split(",")]
    bw = dram_read_ceiling()
    print(f"=== {props.name}({props.multi_processor_count} SM)| 读带宽上限 {bw:.0f} GB/s ===")
    keys = ["floor", "old", "cutlass"] + [f"rs P={p} best" for p in DEPTHS] + [f"rs P={p} auto" for p in DEPTHS]
    tot = {M: {k: 0.0 for k in keys} for M in Ms}
    for name, (N, K) in LAYERS.items():
        wbytes = N * K // 2 + N * K // 16
        nc = n_copies(wbytes)
        ws = []
        for _ in range(nc):
            q, sf, gs = make_nvfp4(N, K)
            ws.append((q, sf, (1.0 / gs).contiguous(), gs))
        sg = (torch.randint(0, 2, (K,), device=dev) * 2 - 1).float()
        a_gs = torch.tensor([10.0], device=dev)
        alphas = [(1.0 / (a_gs * gs)).contiguous() for _, _, _, gs in ws]
        floor = wbytes / (bw * 1e9) * 1e6
        s_auto = vllm_lamq._C.nvfp4_rs_splits(dev.index or 0, N, K)
        print(f"\n--- {name} N={N} K={K}:{wbytes / 1e6:.1f} MB,字节下限 {floor:.1f} us,自动 S={s_auto} ---")
        print(f"{'M':>3s} {'P':>2s} | " + " | ".join(f"{'S=' + str(s):>7s}" for s in SPLITS) + f" | {'S自动':>7s} | 最好")
        for M in Ms:
            x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
            out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
            t_old = bench_calls([(lambda q=q, sf=sf, ig=ig: torch.ops.lamq.nvfp4_mma(x, q, sf, ig, out))
                                 for q, sf, ig, _ in ws])
            old_env = lo._ENV_NVFP4_MAX_M
            lo._ENV_NVFP4_MAX_M = "0"  # 强制 cutlass 分支
            t_c = bench_calls([(lambda q=q, sf=sf, ig=ig, al=al: torch.ops.lamq.nvfp4_linear(x, sg, a_gs, q, sf, al, ig))
                               for (q, sf, ig, _), al in zip(ws, alphas)])
            lo._ENV_NVFP4_MAX_M = old_env
            d = tot[M]
            d["floor"] += floor * 28
            d["old"] += t_old * 28
            d["cutlass"] += t_c * 28
            for p in DEPTHS:
                vllm_lamq._C.set_rs_depth(p)
                t_rs = {}
                for s in SPLITS + (s_auto,):
                    if s > K // 128 or s in t_rs:
                        continue
                    t_rs[s] = bench_calls([(lambda q=q, sf=sf, ig=ig, s=s: torch.ops.lamq.nvfp4_mma_rs(x, q, sf, ig, out, None, s))
                                           for q, sf, ig, _ in ws])
                best_s = min(t_rs, key=t_rs.get)
                cells = " | ".join(f"{t_rs[s]:7.2f}" if s in t_rs else f"{'-':>7s}" for s in SPLITS)
                print(f"{M:3d} {p:2d} | {cells} | {t_rs[s_auto]:7.2f} | S={best_s} {t_rs[best_s]:.1f} us "
                      f"{floor / t_rs[best_s] * 100:3.0f}%(old {t_old:.1f} us {floor / t_old * 100:3.0f}%,"
                      f"cutlass {t_c:.1f} us {floor / t_c * 100:3.0f}%)")
                d[f"rs P={p} best"] += t_rs[best_s] * 28
                d[f"rs P={p} auto"] += t_rs[s_auto] * 28
            vllm_lamq._C.set_rs_depth(-1)
        del ws
        torch.cuda.empty_cache()
    print("\n=== 7B 全部 28 层线性层合计(ms,不含 rht128)===")
    print(f"{'M':>3s} | " + " | ".join(f"{k:>12s}" for k in keys))
    for M, d in tot.items():
        print(f"{M:3d} | " + " | ".join(f"{d[k] / 1e3:12.2f}" for k in keys))


if __name__ == "__main__":
    main()
