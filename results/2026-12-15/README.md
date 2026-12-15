# 2026-12-15 实测原始输出

模型:Qwen2.5-7B-Instruct。5090 = RTX 5090(vLLM 0.34.0,torch 2.14.0+cu130);Thor = Jetson Thor(vLLM 0.35.0,FA4,GPU 1575 MHz / EMC 4266 MHz 锁频)。

| 文件 | 内容 |
|---|---|
| `*/test_*.txt` | `tests/test_kernels.py` 最终版输出(两台全部 PASS) |
| `5090/bench_linear_5090.txt` | 单层基准:nvfp4(gemv / mma / cutlass / bf16)与 rtr3(当时的 GEMV 分发) |
| `5090/bench_linear_rtr3_final_5090.txt` | rtr3 最终分发(5090:M≤8 GEMV,9..16 mma) |
| `thor/bench_linear_nvfp4_thor.txt` | Thor nvfp4 单层基准(无干扰的那一轮;另一轮 BF16 被外部负载拖到 88 ms,已弃用) |
| `thor/bench_linear_rtr3_thor.txt` | Thor rtr3:原版 GEMV / 成对查表 GEMV / mma(成对查表)/ 反量化+cuBLAS |
| `*/e2e_*.json` | `benchmarks/bench_vllm_e2e.py` 输出;`*cutlass*` 为 `LAMQ_NVFP4_SMALL_M=0`(旧行为),`e2e_rtr3_5090_r3` / `e2e_rtr3_thor_r1` 为优化前的 rtr3 |
| `5090/ppl_*.json` | `eval_ppl_kl.py`:WikiText-2 test 全集 298,862 tokens |
| `5090/pack_nvfp4_ldlq_7b.txt` | `pack_hf_to_lamq.py --fmt nvfp4 --nvfp4-algo ldlq` 日志 |

Thor 上 nvfp4 端到端用的是 RTN 打包的模型(`e2e_nvfp4cutlass_thor_r3`)和 LDLQ 打包的模型(`e2e_nvfp4ldlq_thor_r4`),两者格式相同、速度相同。
