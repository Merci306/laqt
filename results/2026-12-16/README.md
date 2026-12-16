# 2026-12-16:按 AI 编译器六个阶段的一轮(5090 / Thor 原始输出)

分析与结论见 `docs/compiler_workflow.md`。文件名后缀 `_5090` / `_thor` 表示设备。

| 阶段 | 文件 | 内容 |
|---|---|---|
| 1 剖析 | `decode_profile_*.txt` / `bubbles_*.txt` | 改动前(int8 lm_head)的 nsys decode 拆解、按衔接类型拆空泡 |
| | `decode_profile_final_*.txt` / `bubbles_final_*.txt` | 最终默认下的同一组剖析(每步少 28 个 kernel) |
| | `roofline_off_*.txt` / `roofline_on_*.txt` | 带宽上限、每 kernel 固定开销、逐层 roofline(PDL 关 / 开);**Thor 的这两份受计时漂移影响,以 `roofline_final_thor.txt` 为准** |
| | `roofline_final_*.txt` | 最终版、按时间预热 1 s 后的 roofline |
| 2 图级 | `e2e_nobias_*`、`e2e_final_*` | bias 尾声融合的同一时段 A/B |
| 3 内存 | `startup_*.txt`、`startup_final_*.txt` | vLLM 显存水位(权重 / 激活峰值 / KV cache) |
| | `e2e_final_emb8_5090.json`、`ppl_nvfp4ldlq_int8_emb8.json` | int8 embedding 的速度与精度 |
| 4 Codegen | `tune_lm_head_*.txt` / `tune2_*.txt` / `tune3_*.txt` | lm_head 各格式单层对比(三次调参;**Thor 的前两次受干扰**,以 `tune3` 为准) |
| | `ppl_nvfp4ldlq_{int8,int4,int4r,nvfp4head}.json` | lm_head 各格式的全量 WikiText-2 精度 |
| | `e2e_final_nvfp4head_*.json`、`e2e_x_*_5090.json` | nvfp4 lm_head 的端到端(含 PDL 开关对照) |
| 5 微架构 | `resource_*.txt` | 改动前 `_C.so` 各 kernel 的寄存器 / 栈 / smem |
| | `pdl_nvfp4_*.txt` / `pdl_rtr3_*.txt` | PDL × 预取 4 种选项,交替 7 轮取中位数 |
| | `clk_*.csv`、`e2e_clk_*.json` | int8 / nvfp4 lm_head 运行时的 SM 时钟与功耗(排除降频) |
| 6 验证集成 | `test_kernels*_*.txt` / `test_ir*_*.txt` | 数值测试 8 节、IR 级回归(两台全过) |
| | `jit_startup_*.txt` | lm_head kernel 从权重就绪到 4 个 M 桶可用:autotune vs 调参库,冷 / 热缓存 |
| 端到端 | `e2e_base_*` / `e2e_final_*` / `e2e_nobias_*` | 原始 / 最终 / 只关 bias,ABC-CBA 顺序,`VLLM_DISABLE_COMPILE_CACHE=1` |
| | `e2e_nvfp4_{off,on}_*`、`e2e_rtr3_*` | 第三轮的 PDL+预取(强制开)对照;**5090 上预取是负收益,所以最终默认在 5090 上不开** |

`python benchmarks/e2e_table.py --avg a.json,b.json c.json,d.json` 可以把 ABBA 的两次平均后对比。
