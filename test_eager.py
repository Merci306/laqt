import os
from vllm import LLM, SamplingParams

def main():
    model_dir = os.path.expanduser("~/lamq_vllm_lab/qwen25-1.5b-lamq")
    llm = LLM(
        model=model_dir,
        quantization="lookatmyquant",
        dtype="bfloat16",
        enforce_eager=True,
        gpu_memory_utilization=0.80,
        max_model_len=2048,
        max_num_seqs=4,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=64)
    out = llm.chat(
        [{"role": "user", "content": "What is 17 * 23? Show the arithmetic steps briefly."}],
        sampling_params=sp,
    )
    print("\n[EAGER CHAT OUTPUT]:")
    print(out[0].outputs[0].text)

if __name__ == "__main__":
    main()
