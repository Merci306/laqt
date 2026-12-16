"""把 bench_vllm_e2e.py 的多个 JSON 结果并成一张表(聚合 tok/s),并给出相对第一个文件的变化。

  python benchmarks/e2e_table.py 基线.json 对比1.json [对比2.json ...]
  python benchmarks/e2e_table.py --avg a1.json,a2.json b1.json,b2.json   # 逗号分隔的多个文件取平均(ABBA)
"""
import json
import os
import sys

args = [a for a in sys.argv[1:] if a != "--avg"]
groups = [a.split(",") for a in args]


def load(paths):
    rows = {}
    for p in paths:
        for r in json.load(open(p))["rows"]:
            rows.setdefault(r["M"], []).append(r["agg_tps"])
    return {m: sum(v) / len(v) for m, v in rows.items()}


data = [load(g) for g in groups]
names = [os.path.basename(g[0]).replace(".json", "") + (f"(×{len(g)})" if len(g) > 1 else "") for g in groups]
Ms = sorted(data[0])
print(f"{'M':>4s} | " + " | ".join(f"{n[:26]:>26s}" for n in names))
for m in Ms:
    base = data[0].get(m)
    cells = []
    for d in data:
        v = d.get(m)
        if v is None:
            cells.append(f"{'-':>26s}")
        elif d is data[0]:
            cells.append(f"{v:26.1f}")
        else:
            cells.append(f"{v:17.1f} ({(v / base - 1) * 100:+5.1f}%)")
    print(f"{m:4d} | " + " | ".join(cells))
