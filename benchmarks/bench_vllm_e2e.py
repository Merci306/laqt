"""vLLM 端到端吞吐基准(5090 / Thor 通用)。

用法:
  python benchmarks/bench_vllm_e2e.py --model ~/laqt/qwen25-7b-nvfp4 [--attn-fa4] [--batches 1,4,8,16,32]

每个 batch 先热身一次(同样的 batch、同样的输出长度),再计时 --repeat 次取中位数,
避免首测把 CUDA Graph 捕获、cuBLAS 选算法这类一次性开销算进去。
"""
import argparse
import json
import statistics
import time

from vllm import LLM, SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batches", default="1,4,8,16,32")
    ap.add_argument("--out-len", type=int, default=256)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--attn-fa4", action="store_true", help="Thor 上必须显式选 FA4(默认 FA2 启动即崩)")
    ap.add_argument("--attn-backend", default=None, help="例如 TRITON_ATTN / FLASHINFER / FLASH_ATTN")
    ap.add_argument("--quantization", default=None, help="默认按 config.json 自动识别")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    kw = dict(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, enable_prefix_caching=False)
    if args.quantization:
        kw["quantization"] = args.quantization
    if args.attn_fa4:
        kw["attention_config"] = {"backend": "FLASH_ATTN", "flash_attn_version": 4}
    elif args.attn_backend:
        kw["attention_config"] = {"backend": args.attn_backend}
    llm = LLM(**kw)

    print("\n=== [1] Sanity (greedy) ===")
    sanity = [
        "Explain in 3 concise bullet points why quantization accelerates LLM decode on GPUs.",
        "用两句话通俗解释什么是 KV Cache，以及它为什么会占用大量显存。",
        "What is 17 * 23? Answer with the number only.",
    ]
    for o in llm.generate(sanity, SamplingParams(temperature=0.0, max_tokens=96), use_tqdm=False):
        print(f"Q: {o.prompt}\nA: {o.outputs[0].text.strip()}\n")

    base = ("Write a detailed technical explanation of how modern GPU memory hierarchies, "
            "including HBM/GDDR, L2 cache, and shared memory, affect transformer inference latency.")
    params = SamplingParams(temperature=0.0, max_tokens=args.out_len, ignore_eos=True)
    rows = []
    print(f"=== [2] Throughput ({args.out_len} output tok/stream, median of {args.repeat}) ===")
    print(f"{'M':>4s} | {'elapsed':>8s} | {'per-stream':>12s} | {'aggregate':>12s} | spread")
    for bs in [int(b) for b in args.batches.split(",")]:
        prompts = [f"[req {i}] {base}" for i in range(bs)]
        llm.generate(prompts, params, use_tqdm=False)  # 热身:同形状
        dts = []
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            outs = llm.generate(prompts, params, use_tqdm=False)
            dts.append(time.perf_counter() - t0)
            assert sum(len(o.outputs[0].token_ids) for o in outs) == bs * args.out_len
        dt = statistics.median(dts)
        agg = bs * args.out_len / dt
        spread = (max(dts) - min(dts)) / dt
        rows.append({"M": bs, "elapsed_s": dt, "per_stream_tps": agg / bs, "agg_tps": agg, "spread": spread})
        print(f"{bs:4d} | {dt:6.2f} s | {agg / bs:7.1f} tok/s | {agg:7.1f} tok/s | {spread * 100:4.1f}%")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"model": args.model, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
