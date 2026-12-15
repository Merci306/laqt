"""lm_head:cuBLAS bf16 vs Triton(MLIR)W8A16,Qwen2.5-7B 形状(N=152064,K=3584)。

  python benchmarks/bench_lm_head.py

正确性:Triton 输出对"int8×scale 反量化权重的 fp32 参考"(只差累加顺序与输出取整);
另报一行量化本身带来的 logits 误差(对 bf16 原权重)。
"""
import time

import torch

from vllm_lamq.dsl.w8a16 import quantize_int8_per_row, w8a16_linear

dev = torch.device("cuda:0")
N, K = 152064, 3584
torch.manual_seed(0)
w = (torch.randn((N, K), device=dev) * 0.02).bfloat16()
q, s = quantize_int8_per_row(w)
w_deq = q.float() * s[:, None]


def bench(fn, it=20):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / it * 1e6


print(f"=== {torch.cuda.get_device_name(0)} | lm_head N={N} K={K} | bf16 {N*K*2/1e9:.2f} GB → int8 {N*K/1e9:.2f} GB ===")
print(f"{'M':>4s} | {'bf16 cuBLAS':>11s} {'GB/s':>6s} | {'int8 Triton':>11s} {'GB/s':>6s} | {'加速':>5s} | {'kernel 误差':>9s} | {'量化误差':>8s}")
for M in (1, 2, 4, 8, 16, 64, 256):
    x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
    ref_q = x.float() @ w_deq.t()
    out = w8a16_linear(x, q, s)          # 第一次调用时 autotune
    e_kernel = ((out.float() - ref_q).norm() / ref_q.norm()).item()
    ref_bf = x.float() @ w.float().t()
    e_quant = ((ref_q - ref_bf).norm() / ref_bf.norm()).item()
    t_bf = bench(lambda: x @ w.t())
    t_q = bench(lambda: w8a16_linear(x, q, s))
    print(f"{M:4d} | {t_bf:9.1f}us {N*K*2/t_bf/1e3:6.0f} | {t_q:9.1f}us {N*K/t_q/1e3:6.0f} | {t_bf/t_q:4.2f}× | "
          f"{e_kernel:9.1e} | {e_quant:8.1e}")
