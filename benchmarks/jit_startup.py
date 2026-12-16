"""阶段 6(JIT / AOT 缓存):lm_head 的 Triton kernel 从"权重就绪"到"4 个 M 桶都能直接跑"要多久。

  python benchmarks/jit_startup.py

每种情况起一个新进程(Triton 的 autotune 结果只在进程内缓存):
  autotune  + 冷缓存:全部候选各编译一次 + 逐个计时 —— 改动前每次换机器 / 清缓存后的首个请求
  autotune  + 热缓存:编译产物命中磁盘缓存,但每个新进程仍要把全部候选重新计时 —— 改动前每次重启服务
  预调表    + 冷缓存:每个桶只编译 1 个配置
  预调表    + 热缓存:直接从磁盘缓存加载
改动前这段时间发生在服务过程中(某个 batch 大小第一次出现时卡住);现在 warmup() 在加载权重时做掉。
"""
import os
import subprocess
import sys
import tempfile

CHILD = r"""
import sys, time, torch
import vllm_lamq
from vllm_lamq.dsl import lm_head as lmh
dev = torch.device("cuda:0")
w = torch.randn((152064, 3584), device=dev, dtype=torch.bfloat16) * 0.02
t = lmh.quantize(w, sys.argv[1]); del w
torch.cuda.synchronize()
t0 = time.perf_counter()
lmh.warmup(t["q"], t["s"], sys.argv[1], torch.bfloat16)
print(f"RESULT {time.perf_counter() - t0:.2f}")
"""


def run(mode: str, autotune: bool, cache: str) -> float:
    env = dict(os.environ, TRITON_CACHE_DIR=cache, LAMQ_TRITON_AUTOTUNE="1" if autotune else "0")
    r = subprocess.run([sys.executable, "-c", CHILD, mode], env=env, capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("RESULT"):
            return float(line.split()[1])
    print(r.stderr[-2000:])
    return float("nan")


modes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["int8", "int4"]
print(f"{'lm_head':8s} | {'方式':8s} | {'冷缓存 s':>8s} | {'热缓存 s':>8s}")
for mode in modes:
    for autotune in (True, False):
        cache = tempfile.mkdtemp(prefix="lamq_jit_")
        cold = run(mode, autotune, cache)
        warm = run(mode, autotune, cache)
        print(f"{mode:8s} | {'autotune' if autotune else '预调表':8s} | {cold:8.1f} | {warm:8.1f}")
