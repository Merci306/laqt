"""lm_head 的 Triton kernel:在本机上 autotune 出每个 M 桶的最优配置(生成 dsl/*.py 里的 _PRETUNED 表),
再对比 bf16 cuBLAS / int8 W8A16 / int4 W4A16 / int4+RHT 的耗时与带宽(Qwen2.5-7B:N=152064,K=3584)。

  python benchmarks/tune_lm_head.py

计时:CUDA Graph 回放 20 次取平均(lm_head 权重 ≥ 280 MB,远大于 L2,不用轮转副本)。
"""
import os
import time

os.environ["LAMQ_TRITON_AUTOTUNE"] = "1"  # 强制在线 autotune,才能看到每个桶的最优配置

import torch  # noqa: E402

import vllm_lamq  # noqa: E402,F401
from vllm_lamq.dsl import _tune, w4a16, w8a16  # noqa: E402

dev = torch.device("cuda:0")
N, K = 152064, 3584
key = _tune.device_key(dev)
torch.manual_seed(0)
w = torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.02
q8, s8 = w8a16.quantize_int8_per_row(w)
q4, s4 = w4a16.quantize_int4_g128(w)
signs = (torch.randint(0, 2, (K,), device=dev) * 2 - 1).float()
w_rot = torch.empty_like(w)
torch.ops.lamq.rht128(w, signs, w_rot)
q4r, s4r = w4a16.quantize_int4_g128(w_rot)
del w_rot

print(f"=== {torch.cuda.get_device_name(0)} ({key}) | lm_head N={N} K={K} ===")
tables = {}
for name, mod, fn, args in (("w8a16", w8a16, w8a16.w8a16_linear, (q8, s8)),
                            ("w4a16", w4a16, w4a16.w4a16_linear, (q4, s4))):
    tables[name] = {}
    for M in _tune.WARMUP_MS:
        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
        t0 = time.perf_counter()
        fn(x, *args)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        kern = mod._w8a16_kernel if name == "w8a16" else mod._w4a16_kernel
        bc = kern.best_config
        kw = bc.kwargs
        tables[name][_tune.block_m(M)] = (kw["BLOCK_N"], kw.get("BLOCK_K", 128), bc.num_warps, bc.num_stages)
        print(f"  {name} M={M:3d}(桶 {_tune.block_m(M):3d}):autotune {len(kern.configs)} 个候选用了 {dt:6.1f} s → {bc}")
print("\n候选配置(先不写回,下面做完测量环境体检再决定):")
for name, t in tables.items():
    print(f"  {name} {key}: {t}")


def graph_time(fn, reps=20):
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
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(reps):
            g.replay()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) / reps * 1e6)
    return sorted(ts)[1]


from vllm_lamq.dsl import lm_head as lmh  # noqa: E402

tnv = lmh.quantize(w, "nvfp4")
B8, B4, BN4 = N * K + N * 4, N * K // 2 + N * (K // 128) * 2, N * K // 2 + N * K // 16
print(f"\n字节:bf16 {N * K * 2 / 1e6:.0f} MB | int8 {B8 / 1e6:.0f} MB | int4 g128 {B4 / 1e6:.0f} MB | "
      f"nvfp4 {BN4 / 1e6:.0f} MB")
print(f"{'M':>4s} | {'bf16':>8s} | {'int8':>8s} {'GB/s':>6s} | {'int4':>8s} {'GB/s':>6s} | {'int4+rht':>8s} | "
      f"{'nvfp4':>8s} {'GB/s':>6s} | {'量化误差 int8':>12s} {'int4':>7s} {'int4r':>7s} {'nvfp4':>7s}")
for M in (1, 4, 8, 16, 64, 256):
    x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
    xr = torch.empty_like(x)
    t_bf = graph_time(lambda: x @ w.t())
    t8 = graph_time(lambda: w8a16.w8a16_linear(x, q8, s8))
    t4 = graph_time(lambda: w4a16.w4a16_linear(x, q4, s4))
    t4r = graph_time(lambda: (torch.ops.lamq.rht128(x, signs, xr), w4a16.w4a16_linear(xr, q4r, s4r)))
    tn = graph_time(lambda: lmh.apply(x, tnv, "nvfp4"))
    ref = x.float() @ w.float().t()
    err = lambda y: ((y.float() - ref).norm() / ref.norm()).item()  # noqa: E731
    e8 = err(w8a16.w8a16_linear(x, q8, s8))
    e4 = err(w4a16.w4a16_linear(x, q4, s4))
    torch.ops.lamq.rht128(x, signs, xr)
    e4r = err(w4a16.w4a16_linear(xr, q4r, s4r))
    en = err(lmh.apply(x, tnv, "nvfp4"))
    print(f"{M:4d} | {t_bf:6.1f}us | {t8:6.1f}us {B8 / t8 / 1e3:6.0f} | {t4:6.1f}us {B4 / t4 / 1e3:6.0f} | {t4r:6.1f}us | "
          f"{tn:6.1f}us {BN4 / tn / 1e3:6.0f} | {e8:12.2e} {e4:7.2e} {e4r:7.2e} {en:7.2e}")
    if M == 1:
        bw_int8 = B8 / t8 / 1e3

# 测量环境体检:int8 W8A16 在 M=1 时应当贴着显存带宽(两台机器干净时都 ≥ 90%)。
# Thor 上出现过整段时间里 kernel 慢 2–6 倍的情况(autotune 每个桶要 10–23 s,正常 1.5–4 s),
# 那时调出的配置会被写进调参库长期生效 —— 所以带宽不达标就不写回。
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from roofline_decode import dram_read_ceiling  # noqa: E402

ceil = dram_read_ceiling()
ok = bw_int8 >= 0.85 * ceil
print(f"\n测量环境体检:int8 M=1 实测 {bw_int8:.0f} GB/s / 流式读上限 {ceil:.0f} GB/s = {bw_int8 / ceil * 100:.0f}%"
      f" → {'干净,写回调参库' if ok else '低于 85%,疑似有干扰,不写回(换个时间重跑)'}")
if ok:
    for name, t in tables.items():
        print(f"  {name} {key}: {t} → {_tune.save(name, dev, t)}")
