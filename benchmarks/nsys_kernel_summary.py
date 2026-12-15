"""nsys 导出的 cuda_gpu_kern_sum.csv → 按类别汇总每个 decode step 的 kernel 时间。

  nsys stats -r cuda_gpu_kern_sum --format csv -o prof prof.nsys-rep
  python benchmarks/nsys_kernel_summary.py prof_cuda_gpu_kern_sum.csv <decode 步数>
"""
import csv, sys, re
rows = list(csv.DictReader(open(sys.argv[1])))
steps = int(sys.argv[2])
def cat(n):
    rules = [("flash|fmha|FlashAttention|attn", "attention"), ("nvfp4_mma", "lamq nvfp4_mma(线性层)"), ("rtr3_mma|rtr3_gemv", "lamq rtr3(线性层)"),
             ("rht128_nvfp4_quant", "lamq rht+quant"), ("rht128", "lamq rht128"),
             ("w8a16", "lm_head(Triton W8A16)"), ("nvjet|gemv|gemm|Gemm|cutlass", "cuBLAS/cutlass GEMM(lm_head 等)"),
             ("rms_norm|rmsnorm|RMSNorm", "RMSNorm"),
             ("rotary", "rotary"), ("silu|act_and_mul", "SiLU*mul"), ("reshape_and_cache|cache", "KV cache 写入"),
             ("triton_", "Inductor 生成的 Triton 融合核"), ("argmax|topk|sample|softmax|sort|scatter|gather", "采样/logits")]
    for pat, name in rules:
        if re.search(pat, n): return name
    return "其他"
tot = {}
detail = {}
for r in rows:
    n, t, c = r["Name"], float(r["Total Time (ns)"]), int(r["Instances"])
    k = cat(n); tot[k] = tot.get(k, (0.0, 0))
    tot[k] = (tot[k][0] + t, tot[k][1] + c)
    detail.setdefault(k, []).append((t, c, n))
all_t = sum(v[0] for v in tot.values()); all_c = sum(v[1] for v in tot.values())
print(f"GPU kernel 合计 {all_t/1e6:.1f} ms / {steps} 步 = {all_t/1e3/steps:.0f} us/步, {all_c/steps:.0f} 个 kernel/步")
for k, (t, c) in sorted(tot.items(), key=lambda x: -x[1][0]):
    print(f"  {k:34s} {t/1e3/steps:7.1f} us/步 {t/all_t*100:5.1f}%  {c/steps:6.1f} 个/步")
    for tt, cc, nn in sorted(detail[k], reverse=True)[:3]:
        print(f"      {tt/1e3/steps:7.1f} us/步 x{cc/steps:5.1f}  {nn[:110]}")
