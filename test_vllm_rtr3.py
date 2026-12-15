import os, time, torch
from vllm import LLM, SamplingParams


def main():
    model_dir = os.path.expanduser("~/lamq_vllm_lab/qwen25-1.5b-rtr3")
    llm = LLM(
        model=model_dir,
        quantization="lookatmyquant",
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        max_model_len=4096,
        max_num_seqs=16,
    )

    sp = SamplingParams(temperature=0.0, max_tokens=160)
    chat_q = [{"role": "user", "content": "What is 17 * 23? Show the arithmetic steps briefly."}]

    # 预热 + 单流 (Batch=1) 延迟与回答质量实测
    llm.chat(chat_q, sampling_params=SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    out1 = llm.chat(chat_q, sampling_params=sp, use_tqdm=False)
    torch.cuda.synchronize()
    dt1 = time.perf_counter() - t0
    toks1 = len(out1[0].outputs[0].token_ids)
    print("\n[RTR3 CHAT M=1 OUTPUT]:")
    print(out1[0].outputs[0].text.strip())
    print(f"[VLLM RTR3 M=1] {toks1} tokens in {dt1:.2f}s -> {toks1 / dt1:.1f} tok/s")

    # 8 并发批处理吞吐实测
    prompts = [
        f"Write a clean Python implementation of algorithm #{i}: merge sort, binary search, and Dijkstra."
        for i in range(8)
    ]
    t1 = time.perf_counter()
    outs8 = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=192), use_tqdm=False)
    torch.cuda.synchronize()
    dt8 = time.perf_counter() - t1
    toks8 = sum(len(o.outputs[0].token_ids) for o in outs8)
    print(f"[VLLM RTR3 M=8] {toks8} tokens in {dt8:.2f}s -> {toks8 / dt8:.1f} tok/s (total)")


if __name__ == "__main__":
    main()
