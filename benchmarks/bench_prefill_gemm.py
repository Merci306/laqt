"""prefill 规模的 GEMM 吞吐:vLLM cutlass FP4(W4A4)/ FP8 / cuBLAS BF16,并打印实际 kernel 名。

  python benchmarks/bench_prefill_gemm.py

用来确认 Thor 上 prefill 走的是 tcgen05 + 2-SM + 原生块缩放 FP4(kernel 名里的 SM100_MMA_MXF4_2x1SM)。
"""
import torch
from vllm import _custom_ops as ops
from torch.profiler import profile, ProfilerActivity
dev = "cuda"
N, K = 37888, 3584   # Qwen2.5-7B gate_up
def bench(fn, it=10):
    fn(); torch.cuda.synchronize()
    s = torch.cuda.Event(True); e = torch.cuda.Event(True)
    s.record()
    for _ in range(it): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / it * 1000.0
w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.05
gs_w = torch.tensor([2688.0 / w.abs().max().item()], device=dev)
wq, wsf = ops.scaled_fp4_quant(w, gs_w)
w8t = (w * 10).to(torch.float8_e4m3fn).t()          # [K, N] column-major, cutlass_scaled_mm 要求
one = torch.ones(1, device=dev)
print(torch.cuda.get_device_name(0), "| gate_up N=%d K=%d | 单位 TFLOPS" % (N, K))
print("%6s | %8s | %8s | %8s | FP4/FP8 FP8/BF16" % ("M", "FP4", "FP8", "BF16"))
fns = {}
for M in (256, 1024, 4096, 8192):
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    gs_x = torch.tensor([2688.0 / x.abs().max().item()], device=dev)
    xq, xsf = ops.scaled_fp4_quant(x, gs_x)
    alpha = 1.0 / (gs_x * gs_w)
    x8 = x.to(torch.float8_e4m3fn)
    f4 = lambda: ops.cutlass_scaled_fp4_mm(xq, wq, xsf, wsf, alpha, torch.bfloat16)
    f8 = lambda: ops.cutlass_scaled_mm(x8, w8t, one, one, torch.bfloat16)
    fb = lambda: x @ w.t()
    fl = 2.0 * M * N * K / 1e6
    t4, t8, tb = bench(f4), bench(f8), bench(fb)
    print("%6d | %8.1f | %8.1f | %8.1f | %6.2f %6.2f" % (M, fl / t4, fl / t8, fl / tb, t8 / t4, tb / t8))
    fns = {"fp4": f4, "fp8": f8, "bf16": fb}
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for f in fns.values(): f()
    torch.cuda.synchronize()
for ev in prof.key_averages():
    print("  kernel:", ev.key[:160])
