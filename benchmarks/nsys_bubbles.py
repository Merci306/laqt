"""nsys sqlite → decode 每步的 kernel 忙碌时间与空泡,按"前一个 kernel → 后一个 kernel"的衔接类型拆开。

  nsys export --type sqlite -o prof.sqlite prof.nsys-rep && python benchmarks/nsys_bubbles.py prof.sqlite

两个 kernel 之间的空闲 ≤ 阈值(默认 15 us)算 CUDA Graph 内部的衔接空泡,> 阈值算主机侧空闲
(graph 回放之间、eager 的 lm_head / 采样前后 CPU 在忙)。步数 = lm_head kernel 的个数。
注意 nsys 自身会把 kernel 和空泡都拉长(Thor 上整体约 1.3-1.4 倍),这里看的是占比和相对大小。
"""
import collections
import re
import sqlite3
import sys

THRESH_NS = int(float(sys.argv[2]) * 1000) if len(sys.argv) > 2 else 15000


def cat(n: str) -> str:
    rules = [("flash|fmha|FlashAttention|attn", "attn"), ("reshape_and_cache", "kv写入"),
             ("nvfp4_mma", "mma"), ("rtr3_mma|rtr3_gemv", "rtr3"), ("rht128_nvfp4_quant", "rht+quant"),
             ("rht128", "rht"), ("w8a16|w4a16|gemvx|nvjet", "lm_head"), ("cutlass|gemm|Gemm", "gemm"),
             ("rms_norm", "norm"), ("silu", "silu"), ("triton_", "inductor"),
             ("sample|gather|argmax|topk|softmax|post_update|slot_mapping|index", "采样/簿记")]
    for pat, name in rules:
        if re.search(pat, n):
            return name
    return "其他"


db = sqlite3.connect(sys.argv[1])
rows = db.execute(
    "SELECT start, end, (SELECT value FROM StringIds WHERE id = demangledName) "
    "FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
steps = sum(1 for _, _, n in rows if cat(n) == "lm_head")
span = rows[-1][1] - rows[0][0]
busy = sum(e - s for s, e, _ in rows)
intra = collections.defaultdict(lambda: [0, 0])
host = 0
gaps = []
for (s0, e0, n0), (s1, e1, n1) in zip(rows, rows[1:]):
    g = max(0, s1 - e0)
    gaps.append(g)
    if g > THRESH_NS:
        host += g
    else:
        k = f"{cat(n0)} → {cat(n1)}"
        intra[k][0] += g
        intra[k][1] += 1
intra_tot = sum(v[0] for v in intra.values())
gs = sorted(gaps)
pct = lambda p: gs[min(len(gs) - 1, int(len(gs) * p))] / 1e3  # noqa: E731
print(f"{steps} 步, {len(rows) / steps:.0f} 个 kernel/步, 每步跨度 {span / steps / 1e3:.0f} us")
print(f"  kernel 忙碌      {busy / steps / 1e3:7.0f} us/步 ({busy / span * 100:4.1f}%)")
print(f"  graph 内衔接空泡 {intra_tot / steps / 1e3:7.0f} us/步 ({intra_tot / span * 100:4.1f}%)  "
      f"[每个衔接 p50 {pct(0.5):.2f} us, p90 {pct(0.9):.2f} us]")
print(f"  主机侧空闲(>{THRESH_NS / 1e3:.0f} us){host / steps / 1e3:7.0f} us/步 ({host / span * 100:4.1f}%)")
print("  衔接空泡按类型(us/步, 次/步, 平均 us):")
for k, (t, c) in sorted(intra.items(), key=lambda x: -x[1][0])[:12]:
    print(f"    {k:22s} {t / steps / 1e3:7.1f} {c / steps:6.1f} {t / c / 1e3:6.2f}")
