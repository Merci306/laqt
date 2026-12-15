import os
import time
import torch
from vllm import LLM, SamplingParams


def main():
    model_dir = os.path.expanduser("~/lamq_vllm_lab/qwen25-1.5b-lamq")
    llm = LLM(
        model=model_dir,
        quantization="lookatmyquant",
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        max_model_len=4096,
        max_num_seqs=16,
    )

    prompts = [
        "What is 17 * 23? Show the arithmetic steps.",
        "Write a concise Python function merge_intervals(intervals) in O(n log n) time.",
        "Explain in two sentences why Randomized Hadamard Transform helps 4-bit quantization.",
        "How much shared memory / L1 cache does one Ampere sm_86 SM have?",
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=128)

    llm.generate(prompts[:1], sp)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sp)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    toks = sum(len(o.outputs[0].token_ids) for o in outputs)

    for i, o in enumerate(outputs):
        print(f"\n--- [Prompt {i}] {o.prompt}")
        print(o.outputs[0].text.strip())
    print(f"\n[VLLM PASS] {toks} tokens in {dt:.2f}s ({toks / dt:.1f} tok/s)")


if __name__ == "__main__":
    main()
