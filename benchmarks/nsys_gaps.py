"""nsys 导出的 sqlite → lm_head kernel 的平均耗时、前后 GPU 空泡、整体 GPU 忙碌率。

  nsys export --type sqlite -o prof.sqlite prof.nsys-rep && python benchmarks/nsys_gaps.py prof.sqlite
"""
import sqlite3, sys
db = sqlite3.connect(sys.argv[1])
rows = db.execute("SELECT start, end, (SELECT value FROM StringIds WHERE id = demangledName) FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
lm = [(s, e) for s, e, n in rows if "w8a16" in n or "gemvx" in n]
print(f"lm_head kernels: {len(lm)}, mean {sum(e - s for s, e in lm) / len(lm) / 1e3:.1f} us")
# 每个 lm_head 前后 GPU 空闲(本 kernel 开始 - 上一个 kernel 结束)
idx = {s: i for i, (s, e, n) in enumerate(rows)}
before = [rows[idx[s]][0] - rows[idx[s] - 1][1] for s, e in lm if idx[s] > 0]
after = [rows[idx[s] + 1][0] - e for s, e in lm if idx[s] + 1 < len(rows)]
print(f"gap before lm_head: median {sorted(before)[len(before)//2]/1e3:.1f} us | gap after: median {sorted(after)[len(after)//2]/1e3:.1f} us")
span = rows[-1][1] - rows[0][0]; busy = sum(e - s for s, e, n in rows)
print(f"span {span/1e6:.1f} ms, kernel busy {busy/1e6:.1f} ms ({busy/span*100:.1f}%)")
