"""vLLM decode 的 nsys 采集脚本(引擎同进程,cudaProfilerStart/Stop 只框住第二次 generate)。

  nsys profile -o prof --trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi \\
      --capture-range-end=stop python benchmarks/profile_decode.py <模型目录> [fa4]
"""
import os, sys, torch
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"   # 引擎同进程,cudaProfilerStart 才能框住 GPU 工作
from vllm import LLM, SamplingParams
model, fa4 = sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == "fa4"
kw = dict(model=model, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.5, enable_prefix_caching=False)
if fa4:
    kw["attention_config"] = {"backend": "FLASH_ATTN", "flash_attn_version": 4}
llm = LLM(**kw)
p = SamplingParams(temperature=0.0, max_tokens=65, ignore_eos=True)
prompt = ["Explain how GPU memory bandwidth limits LLM decode speed."]
llm.generate(prompt, p, use_tqdm=False)
torch.cuda.synchronize(); torch.cuda.profiler.start()
llm.generate(prompt, p, use_tqdm=False)
torch.cuda.synchronize(); torch.cuda.profiler.stop()
print("PROFILE_DONE")
