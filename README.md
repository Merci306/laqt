# LAQT (vllm_lamq)

LookAtMyQuant 的 vLLM 插件:随机 Hadamard 旋转(RHT-128)+ 逐层真序列校准(True Sequential + QEP),
支持三种权重格式,注册为 `--quantization lookatmyquant`,按 `config.json` 里的 `format` 自动路由:

| 格式 | 位宽 | decode(小 M) | prefill(大 M) |
|---|---|---|---|
| `marlin4` | 4-bit 整数, g=128 | vLLM Marlin | vLLM Marlin |
| `rtr3` | 3-bit Trellis(12-bit 状态 + 4096 项高斯码本) | `rtr3_gemv` / `rtr3_mma` | 反量化 + cuBLAS |
| `nvfp4` | E2M1 + 每 16 元素 E4M3 scale(4.5 bit/权重) | `nvfp4_mma`(W4A16,张量核,M ≤ 8);5090 上 M = 9..16 用 `nvfp4_mma_rs` | RHT+激活 NVFP4 量化 + cutlass FP4 GEMM(W4A4) |

本次在 **RTX 5090(sm_120)** 和 **Jetson Thor(sm_110)** 上完成了编译、正确性测试、精度评测、
单层与端到端性能测试,并做了下面这些优化(数据见后文,全部可用 `tests/`、`benchmarks/` 复现):

* **NVFP4 decode 走张量核 W4A16(`nvfp4_mma`)**:5090 上 M=1..8 的 7B 全部线性层从 5.3~5.7 ms 降到 2.8~2.9 ms
  (98% 显存带宽),端到端 M=1 **156 → 254 tok/s**、M=8 **1265 → 1965 tok/s**;同时 decode 不再量化激活,精度更高。
* **NVFP4 打包加 LDLQ(Hessian 误差回传)**:KL 0.0477 → **0.0303**(W4A16)、0.102 → 0.0859(W4A4)。
* **rtr3 小 batch 走张量核(`rtr3_mma`)+ Thor 上的成对查表**:Thor 的 7B 线性层 M=1/8/16 从 32.8/98.1/165 ms
  降到 23.8/34.7/49.2 ms;5090 的 M=16 端到端 882 → 1122 tok/s。
* **lm_head 换成 Triton(MLIR)写的 W8A16 kernel(`vllm_lamq/dsl/w8a16.py`)**:nsys 显示 bf16 lm_head 占 decode
  每步 18%(5090)/ 27%(Thor)。加载时现场量化成 int8 逐行,单层 5090 快 2.0×、Thor 快 3.3×;
  端到端 Thor nvfp4 **48.9 → 55.5 tok/s**、5090 nvfp4 254.5 → 269.5;KL 只多 0.0012,PPL 不变。见 §5.6。
* **按 AI 编译器工程师的六个阶段走了一轮**(剖析 → 图级 → 内存 → Codegen → 微架构 → 验证集成,全文见
  [`docs/compiler_workflow.md`](docs/compiler_workflow.md)):PDL 衔接 `rht128 → mma` + 按设备的寄存器预取、
  qkv bias 融进 GEMM 尾声(每步少 28 个 kernel)、Triton kernel 的按设备调参库(模型加载 51 s → 2.7 s / 77 s → 5.6 s)、
  FileCheck 式 IR 回归测试;端到端 M=4/8 **5090 +2.6% / +2.3%、Thor +2.7% / +3.0%**。可选项:`LAMQ_EMBED=int8`
  (精度不变、KV cache +2.8%)、`LAMQ_LMHEAD=nvfp4`(batch ≤ 8 快 5–11%,但 KL 0.0315 → 0.0601)。
* **修复 5090 上 batch 9–16 的断崖**(`nvfp4_mma_rs`,§5.8):原 kernel 每个 CTA 都重读整段激活,M=16 时放不进 L1;
  换成"一个 CTA 128 行共用激活 + 小层切 K + 确定性跨 CTA 归约"后,M=12 / 16 的线性层快 1.47× / 1.36×,
  端到端 batch 12 / 16 **+21.8% / +21.2%**,而且这段 batch 从 W4A4 回到 W4A16(KL 0.0859 → 0.0303,§4)。
* 新增 `tests/test_kernels.py`(全部算子对 fp32 参考对拍)、`benchmarks/bench_linear.py`(不受 L2 污染的单层基准)、
  `benchmarks/bench_vllm_e2e.py`、`eval_ppl_kl.py`(rtr3 / nvfp4 通用)。

---

## 1. 编译安装

单文件 CUDA 扩展 `vllm_lamq/csrc/lamq_kernels.cu`,C++20。架构必须带 `a` 后缀(FP4/FP8 的硬件 `cvt` 指令只在 `sm_100a/110a/120a` 上可用)。

```bash
# RTX 5090(x86,conda 环境 vllm:vLLM 0.34.0 / torch 2.14.0+cu130)
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH
export CXX=g++-11                 # 系统默认 g++ 9 不支持 C++20 的 <compare>,PyTorch 头文件会报错
TORCH_CUDA_ARCH_LIST="12.0a" pip install -e . --no-build-isolation --no-deps

# Jetson Thor(aarch64,venv:vLLM 0.35.0 / torch 2.14.0+cu130,CUDA 13.2)
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
TORCH_CUDA_ARCH_LIST="11.0a" pip install -e . --no-build-isolation --no-deps
```

5090 上如果不设 `CUDA_HOME`,PATH 上的 `/usr/bin/nvcc` 是 CUDA 10.1,FlashInfer 会以为不支持 sm_120。

## 2. 使用

```bash
# 打包(WikiText-2 校准,True Sequential + QEP;7B 在 5090 上约 90 s,峰值显存 8.5 GB)
python pack_hf_to_lamq.py --model Qwen/Qwen2.5-7B-Instruct --out qwen25-7b-rtr3  --fmt rtr3
python pack_hf_to_lamq.py --model Qwen/Qwen2.5-7B-Instruct --out qwen25-7b-nvfp4 --fmt nvfp4   # 默认 --nvfp4-algo ldlq

# 推理(5090)
vllm serve qwen25-7b-nvfp4 --quantization lookatmyquant --dtype bfloat16
# 推理(Thor):vLLM 0.35 默认的 FA2 在 Thor 上启动即崩,必须显式选 FA4
vllm serve qwen25-7b-nvfp4 --quantization lookatmyquant --dtype bfloat16 \
  --attention-config '{"backend":"FLASH_ATTN","flash_attn_version":4}'
```

`nvfp4` 需要 Blackwell(sm_100/110/120);`rtr3`、`marlin4` 在 sm_80 及以上可用。

可调环境变量(默认值都是实测选出来的,一般不用动):

| 变量 | 作用 | 默认 |
|---|---|---|
| `LAMQ_NVFP4_SMALL_M` | M 不超过它走 W4A16(M ≤ 8 `nvfp4_mma`,9..16 `nvfp4_mma_rs`),否则走 cutlass W4A4 | 5090: 16,Thor: 8 |
| `LAMQ_NVFP4_RS=0` | 关闭 M = 9..16 的行切分 kernel(5090 退回旧拐点 12;Thor 本来就不用它) | 开 |
| `LAMQ_RS_DEPTH` / `LAMQ_RS_SPLITS` | 行切分 kernel 每个 warp 的权重预取深度(1/2)/ 强制切 K 段数(默认按 SM 数自动选) | 2 / 自动 |
| `LAMQ_RTR3_MMA=0` | 关闭 `rtr3_mma` | 开 |
| `LAMQ_RTR3_PAIR_LUT=0` | 关闭成对查表(仅 smem ≥ 128 KB/block 的卡会启用) | 开 |
| `LAMQ_RTR3_GEMV_MAX_M` | rtr3 GEMV 与 反量化+cuBLAS 的拐点 | 5090: 16,其余: 8 |
| `LAMQ_LMHEAD` | `int8`:lm_head 加载后量化成 int8 逐行,走 Triton W8A16;`nvfp4`:RHT + NVFP4,复用 `nvfp4_mma`(batch ≤ 8 时最快,精度见 `docs/compiler_workflow.md`);`int4` / `int4r`:Triton W4A16(对照用);`bf16`:保持原样 | `int8` |
| `LAMQ_EMBED` | `int8`:embedding 表加载后量化成 int8 逐行(省 0.55 GB 显存给 KV cache) | `bf16` |
| `LAMQ_PDL` | `rht128 → nvfp4_mma / rtr3_mma` 用 PDL 衔接(mma 先读权重 / 查找表,再等 rht128) | `1` |
| `LAMQ_MMA_PREFETCH` | `nvfp4_mma` 寄存器双缓冲预取;`auto` = 只在 SM ≤ 96(Thor)且 M ≥ 4 时开 | `auto` |
| `LAMQ_FUSE_BIAS` | qkv 的 bias 融进 `nvfp4_mma` 尾声(图里少一个 add kernel / 层) | `1` |
| `LAMQ_TRITON_AUTOTUNE=1` | 不查 `vllm_lamq/dsl/pretuned.json`,强制在线 autotune(换新卡后用 `benchmarks/tune_lm_head.py` 重新生成) | 关 |

注意:vLLM 的编译缓存键不含这些环境变量。会改变被追踪的计算图的开关(`LAMQ_EMBED`)插件已经记进缓存键;
自己加新开关做 A/B 时,用 `VLLM_DISABLE_COMPILE_CACHE=1`,否则会静默加载另一种图的编译产物。

## 3. 测试

```bash
python tests/test_kernels.py                                   # 正确性:5090 与 Thor 全部 PASS
python tests/test_ir.py                                        # IR 级回归:张量核指令 / cp.async / 无寄存器溢出
python benchmarks/roofline_decode.py                           # 带宽上限、每 kernel 固定开销、逐层 roofline
python benchmarks/bench_pdl.py --fmt nvfp4                     # PDL / 预取 A/B(112 对 rht128→mma,交替测)
python benchmarks/bench_linear.py --fmt all --ms 1,2,4,8,16     # 单层 / 7B 全部线性层
python benchmarks/bench_vllm_e2e.py --model qwen25-7b-nvfp4 [--attn-fa4]
python eval_ppl_kl.py --qdir qwen25-7b-nvfp4 --nvfp4-mode w4a16   # 或 w4a4;rtr3 不需要 mode
```

`test_kernels.py` 覆盖:Triton 写的 lm_head W8A16(`dsl/w8a16.py`)、`nvfp4_gemv`/`nvfp4_mma` 对 fp32 反量化参考(M=1..16、N 非 128 倍数、bf16/fp16)、
`nvfp4_linear` 两条分支、融合量化核与 vLLM `scaled_fp4_quant` 对拍(scale ≤1 ULP、填充行清零)、
`rtr3_gemv`/`rtr3_gemv_pair`/`rtr3_mma` 与 `rtr3_dequant + mm` 对拍、`rtr3_linear` 各分发分支(M=1..64)、
NVFP4 LDLQ(H=I 时必须与 RTN 逐元素相同;相关 H 下代理损失 0.81× RTN)、Triton W4A16 与 int4r / nvfp4 lm_head、
bias 尾声融合,以及 PDL / 预取的 4 种启动选项在 eager 与 CUDA Graph 回放下与基线**逐位**相同(链式 4 层,暴露读写竞争)。
`test_ir.py` 是 FileCheck 思路的编译产物断言:升级 Triton / CUDA 后张量核指令换了、软件流水没了、寄存器开始溢出,数值测试发现不了,它能。

## 4. 精度(Qwen2.5-7B-Instruct,WikiText-2 test,seq_len=2048,298,862 tokens,5090)

| 方案 | 体积 | PPL | ΔPPL | KL(BF16‖Q) | Top-1 一致 |
|---|---:|---:|---:|---:|---:|
| BF16 | 15.2 GB | 7.4598 | — | — | — |
| rtr3 3-bit | 4.64 GB | 7.8807 | +0.421 | 0.0815 | 88.03% |
| nvfp4 RTN,W4A16(decode 数值) | 5.86 GB | 7.6638 | +0.204 | 0.0477 | 89.87% |
| nvfp4 RTN,W4A4(prefill 数值) | 5.86 GB | 7.9820 | +0.522 | 0.1020 | 85.36% |
| **nvfp4 LDLQ,W4A16(decode 数值)** | 5.86 GB | **7.6076** | **+0.148** | **0.0303** | **92.50%** |
| nvfp4 LDLQ,W4A4(prefill 数值) | 5.86 GB | 7.9210 | +0.461 | 0.0859 | 86.84% |

* 体积里 embedding 与 lm_head 保持 bf16(共 2.2 GB)。
* nvfp4 的两条算法在插件里同时存在:prefill(M 大)把激活也量化成 NVFP4 走 cutlass FP4 GEMM,
  decode(M 小)激活保持 bf16。激活量化让 KL 大约翻 2.8 倍,所以 decode 改成 W4A16 既更快也更准。

## 5. 性能

### 5.1 端到端(vLLM,Qwen2.5-7B-Instruct,每流输出 256 token,同形状热身一次后取 3 次中位数)

**RTX 5090**(vLLM 0.34.0,FLASH_ATTN),单位 tok/s(聚合):

| M | rtr3 旧 | **rtr3 新** | nvfp4 旧(只有 cutlass) | **nvfp4 新** |
|---:|---:|---:|---:|---:|
| 1 | 222 | 232 | 156 | **254** |
| 2 | 369 | 371 | 310 | **481** |
| 4 | 632 | 634 | 622 | **972** |
| 8 | 793 | 797 | 1265 | **1965** |
| 16 | 882 | **1122** | 2513 | 2605 |
| 32 | 1643 | 1643 | 4985 | 5129 |

**Jetson Thor**(vLLM 0.35.0,FA4),单位 tok/s(聚合):

| M | rtr3 旧 | **rtr3 新** | nvfp4 旧(只有 cutlass) | nvfp4 新 |
|---:|---:|---:|---:|---:|
| 1 | 26.0 | **34.2** | 48.9 | 48.9 |
| 2 | — | **64.1** | 96.8 | 97.2 |
| 4 | 69.2 | **116.7** | 195.3 | 195.2 |
| 8 | 76.9 | **195.4** | 385.0 | 384.9 |
| 16 | 127.4 | **284.3** | 745.2 | 751.5 |

* Thor 上 rtr3 的瓶颈是 LUT 随机查表的 smem bank 冲突(原版 GEMV 只到 31% 带宽),不是带宽;
  成对查表 + 张量核后 decode 的单 token 代价几乎不随 M 增长(M=1→16 线性层只从 23.8 涨到 49.2 ms)。
* Thor 上 nvfp4 的 decode 仍比 rtr3 快(M=1 是 1.4×,M=16 是 2.6×),而且 W4A16 的精度更高;
  rtr3 的优势只剩体积(4.64 vs 5.86 GB)。

* 5090 上 rtr3 在 M ≤ 8 时代码路径没有变化,"旧/新"两列的差别(如 M=1 的 222 vs 232)是测量波动,幅度约 ±4%。
* 5090 的 nvfp4 在 M=12 时跑的是 M=16 的 CUDA Graph(vLLM 默认捕获 1,2,4,8,16,24,32,…),所以拐点设 12 和设 8 效果一样。
* Thor 上 nvfp4 的 cutlass FP4 GEMM 本来就接近带宽上限,`nvfp4_mma` 单层只快约 5%,端到端看不出差别。

### 5.2 7B 全部 28 层线性层合计(单位 ms,含 rht128;`benchmarks/bench_linear.py`)

**RTX 5090**(实测 DRAM 读带宽约 1530 GB/s):

| M | nvfp4 cutlass(旧) | **nvfp4_mma** | nvfp4_gemv(CUDA 核) | rtr3 | BF16 cuBLAS |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.71 | **2.78** | 3.17 | 2.94 | 8.23 |
| 2 | 5.36 | **2.79** | 3.96 | 3.98 | 8.50 |
| 4 | 5.34 | **2.81** | 5.66 | 4.76 | 8.52 |
| 8 | 5.59 | **2.92** | 8.72 | 8.51 | 8.55 |
| 16 | **5.35** | 6.32 | 15.00 | 12.18(旧 16.2) | 9.20 |

**Jetson Thor**(实测 DRAM 读带宽约 245 GB/s):

| M | nvfp4 cutlass(旧) | **nvfp4_mma** | nvfp4_gemv(CUDA 核) | rtr3 旧(GEMV) | **rtr3 新(mma + 成对查表)** | BF16 cuBLAS |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16.10 | **15.30** | 16.05 | 32.79 | **23.82** | 53.28 |
| 2 | 16.00 | **15.27** | 30.19 | 37.33 | **25.21** | 52.39 |
| 4 | 15.98 | **15.31** | 46.16 | 51.90 | **28.15** | 52.56 |
| 8 | 16.00 | **15.55** | 80.06 | 98.05 | **34.71** | 52.64 |
| 16 | **16.11** | 19.10 | 154.06 | 165.46 | **49.23** | 53.56 |

nvfp4 在 Thor 上 M ≤ 8 时 cutlass 和 `nvfp4_mma` 都在 95%~98% 带宽(gate_up 单层 305~315 µs ≈ 76 MB / 247 GB/s)。

### 5.3 内核说明

* **`nvfp4_mma`(W4A16,M ≤ 16)**:e2m1 × E4M3 块 scale 最多 6 个有效位,在 f16/bf16 里都精确,
  所以先解码成精确的反量化权重当 mma 的 A 操作数,激活原样当 B,fp32 累加。利用点积对 K 维置换不变,
  把 m16n8k16 里 lane(g,t) 的逻辑列 {2t,2t+1,2t+8,2t+9} 映射到物理列 {t·32+4j..+3},于是每个 lane
  每 128 列只需一个连续 16 字节的权重读取,**不需要离线重排权重**,直接读 cutlass 的 128×4 swizzle scale
  (CTA 选 4 个 r_sub × 4 个相邻 r_inner 共 16 行,它们的 scale 在 swizzle 布局里正好连续 64 字节)。
  权重与 scale 用 `ld.global.nc.L1::no_allocate`,把 L1 留给被复用的 x。
* **`nvfp4_mma_rs`(W4A16,5090 上 M = 9..16)**:同样的解码与 K 维置换,换一种分块 —— 一个 CTA 负责一个 128 行
  swizzle tile,8 个 warp 各算 16 行、共用同一段 x(x 的读取量降到 `nvfp4_mma` 的 1/8);K 再切成 S 段给多个 CTA
  (tile 数少于 SM 数的小层才切),各段 fp32 部分和写进加载时预留的工作区,最后到达的 CTA 按固定顺序求和后写回并清零计数,
  结果确定、CUDA Graph 回放安全。见 §5.8。
* **`rtr3_mma`(M ≤ 16,K%256==0)**:LUT 查出的权重直接组成 A 片段,行 scale 乘在 fp32 累加器上。
  lane(g,t) 负责每个 256 列 tile 中第 g/g+8 行的 [64t, 64t+64) 列,对应码字从 tile 内第 6(3-t) 个字开始共 7 个字,
  8 组的 24-bit 窗口偏移都是编译期常数。
* **成对查表(Thor)**:rtr3 相邻两个权重的 12-bit 状态重叠 9 bit,并起来 15 bit:
  `T2[i] = (LUT[i>>3], LUT[i&4095])`,32768 项 half2 = 128 KB 常驻 smem,一次 LDS 取两个权重。
  只在每 block 可用 smem ≥ 128 KB 的卡上启用(Thor 227 KB;5090 只有 99 KB)。
* **NVFP4 LDLQ**:`nvfp4_ldlq_block128` 每 warp 一行、每 128 列一块做 GPTQ 式误差回传;每 16 列的 E4M3 块 scale
  在走到该块第一列时按"已被误差回传更新过"的当前权重求 amax,量化用硬件 RNE `cvt`(与 vLLM 同口径)。

### 5.4 测量方法学与坑

* **旧版单层表(反复读同一份权重)测的是 L2 带宽**:5090 的 L2 有 96 MiB,7B 的 qkv/o_proj 3-bit 只有 5~6 MB、
  gate_up 也只有 50 MB,整份驻留 L2。`bench_linear.py` 轮转多份权重(总量 ≥ 3×L2)后,7B qkv 的 rtr3 从
  "960 GB/s" 变成约 500 GB/s;本 README 的数字全部来自新方法。
* **Thor 上 vLLM 的显存探测会断言失败**("current free memory ... > initial"):统一内存下页缓存回收会让"空闲显存"
  在探测期间变多。`bench_vllm_e2e` 的运行脚本在每次启动前 `drop_caches` 并重试。
* **Thor 上的干扰**:同一份 BF16 GEMV 有一次测成 1955 µs(正常 1105 µs),是机器上同时有别的负载;
  Thor 的 GPU 频率和 EMC 都已锁死(1575 MHz / 4266 MHz),测前务必确认没有别的 GPU/内存负载。
* **CUDA 核 `nvfp4_gemv` 在 Thor 端到端里比单层基准慢得多**(M=1 端到端 39.7 tok/s,换 `nvfp4_mma` 后 49.0),
  原因没查清;它已不在默认分发里,只作为参考实现保留在测试和基准中。
* 5090 上 M=16 时 `nvfp4_mma` 要两个 n8 tile,反而不如 cutlass(6.32 vs 5.35 ms);Thor 上同样的 M=16 也输(19.1 vs 16.1 ms)。
  原因**不是**张量核吞吐:cuBLAS 用同一条 `mma.sync` bf16/fp32 累加指令(`s16816gemm`)在 5090 上跑到 214 TFLOPS,
  而 M=16 时 7B 一步只需约 0.2 TFLOP。**已查清并修复(2026-12-16,§5.8)**:每个 CTA 只算 16 行、都要读整段 x,
  M=16 时 x 放不进 L1,每个 CTA 都从 L2 重读。

### 5.5 Thor 的 tcgen05 / 2-SM / 原生 FP4

Thor(sm_110)有第五代张量核(tcgen05 / UMMA)、2-SM 协作(cta_group::2)和原生的块缩放 FP4,prefill 已经全部用上了
(`benchmarks/bench_prefill_gemm.py`,输出在 `results/2026-12-15/*/prefill_gemm_*.txt`;Qwen2.5-7B gate_up,N=37888,K=3584):

| M | FP4(vLLM cutlass) | FP8(vLLM cutlass) | BF16(cuBLAS) | 实际 kernel |
|---:|---:|---:|---:|---|
| 256 | 146 TFLOPS | 99 | 48 | FP4:`SM100_MMA_MXF4_2x1SM_SS` 256×128;BF16:`nvjet_sm110_…_2cta` |
| 1024 | 335 | 223 | 111 | |
| 4096 | 399 | 225 | 105 | FP4:`SM100_MMA_MXF4_2x1SM_SS` 256×256 + `TMA_2SM_LOAD_MULTICAST` |

FP4 比 FP8 快 1.5~1.8 倍,说明走的是原生 FP4 数据通路,不是 FP8 套壳。**但 decode(M ≤ 8)用不上这些**:
7B 全部线性层每步要读 3.67 GB 权重,按 247 GB/s 是 14.9 ms,`nvfp4_mma` 已经 15.3 ms(97%)——再快的张量核也省不掉读权重。
所以 decode 选了 W4A16(激活不量化,精度更高),prefill 才用原生 FP4。rtr3 是 Trellis 码本值,不是 e2m1,用不了 FP4 张量核;
它在 Thor 上的瓶颈是 smem 查表,也不是 MMA。

### 5.6 编译器 / DSL 层面的优化

**先量再改。** nsys(`--cuda-graph-trace=node`,追进 CUDA Graph 内部)看 Qwen2.5-7B nvfp4 一个 decode step:

| 组成 | 5090(µs/步,占比) | Thor(占比;nsys 下绝对值偏大约 1.3×) |
|---|---|---|
| `nvfp4_mma` 线性层 | 2412(63%) | 68% |
| **lm_head(cuBLAS bf16,1.09 GB)** | **704(18%)** | **27%** |
| attention + KV 写入 | 354(9.2%) | 1.7% |
| RMSNorm / rht128 / rope / bias / SiLU / 采样等约 340 个小 kernel | 约 287(7.5%) | 约 1.7% |

(原始输出:`results/2026-12-15/*/decode_profile_*.txt`,工具:`benchmarks/profile_decode.py`、`nsys_kernel_summary.py`。)
所以纯"融合小 kernel"一类的编译器优化,上限在 5090 约 4%、Thor 约 2%;真正的大头是唯一还走 bf16 库调用的 lm_head。

**lm_head → Triton(MLIR)W8A16**(`vllm_lamq/dsl/w8a16.py`,插件默认开,`LAMQ_LMHEAD=bf16` 关闭):
* 加载时把 bf16 checkpoint 里的 lm_head 现场量化成 int8 逐行(不用重新打包),释放原 bf16 权重(省 0.55 GB);
* kernel 用 `tl.dot` 走张量核,int8 → bf16 转换精确,fp32 累加,按 (M 档, N, K) 自动调优;
* 包成 `torch.library` 自定义算子 `lamq::w8a16_linear`,和 CUDA C++ 后端共用同一套接口与测试。

单层(`benchmarks/bench_lm_head.py`,N=152064,K=3584):

| M | 5090 cuBLAS bf16 → Triton int8 | Thor cuBLAS bf16 → Triton int8 |
|---:|---|---|
| 1 | 698 → 330 µs(**2.11×**,1651 GB/s) | 7562 → 2271 µs(**3.33×**,240 GB/s) |
| 16 | 658 → 333 µs(1.97×) | 7441 → 2269 µs(3.28×) |
| 256 | 1328 → 1463 µs(0.91×,两者都到了算力上限) | 5918 → 6362 µs(0.93×) |

**更正(2026-12-16)**:Thor 那一列是在 GPU 受干扰时测的。干净环境下 cuBLAS bf16 是 4640 µs(235 GB/s,上限的 89%)、
int8 是 2171 µs,单层快 **2.1×** 而不是 3.3×;下面的端到端数据不受影响(它和 ~4.6 ms 的 bf16 lm_head 正好对得上)。
怎么发现的、以及调参脚本为此加的"测量环境体检",见 `docs/compiler_workflow.md` §4.2。

端到端(同一时段 A/B,`LAMQ_LMHEAD=bf16` vs `int8`,tok/s 聚合):

| | M=1 | M=4 | M=8 | M=16 | M=32 |
|---|---|---|---|---|---|
| Thor nvfp4 | 48.9 → **55.5(+13.5%)** | 195.2 → 221.4 | 387.0 → 435.0 | 748.2 → 836.8 | — |
| Thor rtr3 | 34.2 → **37.2(+8.8%)** | 115.1 → 125.5 | 195.4 → 206.8 | 284.5 → 296.2 | — |
| 5090 nvfp4 | 254.5 → **269.5(+5.9%)** | 972.6 → 1056.9 | 1889.9 → 2054.5 | 2528.6 → 2668.7 | 4997 → 5363 |
| 5090 rtr3 | 221.9 → **240.7(+8.5%)** | 615.2 → 645.2 | 793.5 → 805.3 | 1146.0 → 1117.1 | 1639.5 → 1651.2 |

精度(WikiText-2 全集):nvfp4-LDLQ W4A16 的 KL 0.0303 → 0.0315、PPL 7.6076 → 7.6059;rtr3 的 KL 0.0815 → 0.0828、PPL 7.8807 → 7.8803。
5090 rtr3 在 M ≥ 8 时的变化(−2.5%~+1.5%)在测量波动内:5090 不同时段之间同一配置能差约 4%,所以只比同一时段的 A/B。

**5090 上新暴露的瓶颈是主机侧。** lm_head kernel 在端到端里同样是 326 µs(bf16 是 693 µs),前后没有空泡,
但 GPU 每步的空闲时间多了约 86 µs —— GPU 一步缩到约 3.5 ms 后,vLLM 的每步 CPU 开销加上 eager 调用 lm_head 的
Python 发射开销开始露出来。所以 5090 M=1 只拿到 +5.9%,而不是 kernel 省下的约 10%。Thor 一步 15 ms 以上,主机开销完全藏得住。

**attention 后端(5090,短上下文,同一时段)**:`--attention-backend TRITON_ATTN`(Triton 写的)比默认 FLASH_ATTN
在 M=1 / 8 / 32 快 3.2% / 2.0% / 1.1%;FLASHINFER 在 M=32 快 5.5%。差距小且依赖上下文长度,没有改默认值,建议按实际负载实测。

**图级融合 pass 的接入点**:vLLM 的 `compilation_config={"inductor_passes": {"post_grad_custom_pre_pass": "<模块.函数>"}}`
可以把插件自己的 FX pass 挂进 Inductor 流水线,例如把 "add + RMSNorm → nvfp4_linear" 改写成一个 DSL 写的
"add + RMSNorm + RHT" 融合 kernel。按上表它最多换来 2%~4%,暂未实现(设计与成本模型见 `docs/compiler_workflow.md` §2.3)。

### 5.7 按 AI 编译器工程师的六个阶段走一轮

全文(每个阶段的问题、工具、实测、改动、没做的及原因):[`docs/compiler_workflow.md`](docs/compiler_workflow.md);原始输出在 `results/2026-12-16/`。

| 阶段 | 做了什么 | 结果 |
|---|---|---|
| 1 剖析 | Triton 流式读测带宽上限、CUDA Graph 里每 kernel 固定开销、逐层 roofline、nsys 按衔接类型拆空泡 | 5090:每 kernel 0.7 µs × 每步 ~500 个 → 8.4% 空泡;Thor:忙碌 99.4%,线性层到字节下限 89%;5090 batch 9–16 有 1.7× 断崖 |
| 2 图级 | 审计编译产物;qkv bias 融进 `nvfp4_mma` 尾声;RMSNorm+RHT 融合 pass 做了设计与成本模型 | 每步少 28 个 kernel;5090 e2e +1–2% |
| 3 内存 | vLLM 显存水位;`LAMQ_EMBED=int8`;编译缓存键陷阱 | int8 embedding 精度不变、KV cache +2.8% |
| 4 Codegen | Triton W4A16(布局协同设计、位模式反量化);NVFP4 lm_head 复用手写 kernel | Triton int4 只到 71–84% 带宽,NVFP4 头 95–98%;但 4 bit lm_head 的 KL 翻倍,只做可选项 |
| 5 微架构 | 寄存器 / 栈帧审计;PDL + 按设备的寄存器双缓冲 | 112 对链式 5090 +1.1–1.6%、Thor +0.7–2.6% |
| 6 验证集成 | 逐位一致的 PDL 测试、FileCheck 式 `tests/test_ir.py`、调参库 + 加载时 warmup、调参环境体检 | 模型加载 51 s → 2.7 s(5090)、77 s → 5.6 s(Thor) |

端到端(同一时段,原始 → 最终默认,tok/s):5090 M=1/4/8 261.4 → 265.6 / 1008.7 → 1035.4 / 1929.2 → 1973.4(+1.6% / +2.6% / +2.3%);
Thor 54.35 → 54.45 / 211.3 → 217.05 / 413.05 → 425.3(+0.2% / +2.7% / +3.0%)。

### 5.8 修复 5090 上 batch 9–16 的断崖(`nvfp4_mma_rs`)

**现象**:vLLM 把 batch 9–16 补齐到 CUDA Graph 的 16;5090 上 nvfp4 线性层从 M=8 的 2.72 ms 跳到 M=12 / 16 的 5.03 / 4.75 ms,
而且 M > 12 切到 cutlass W4A4(KL 0.0859,W4A16 是 0.0303,见 §4)。

**根因**:`nvfp4_mma` 一个 CTA 只算 16 行输出、8 个 warp 沿 K 切分,每个 CTA 都读整段 x。x 的读取量是权重字节的
2M / (16 × 0.5625) 倍(M=16 时 3.6 倍);M ≤ 8 时 x(K=3584 是 57 KB)放得进 L1、被同一 SM 上的 CTA 共享,
M=16 时 114 KB 放不进,每个 CTA 都从 L2 重读 —— gate_up 48 → 130 µs。

**修法**:见 §5.3 的 `nvfp4_mma_rs`(一个 CTA 128 行、8 个 warp 共用 x;小层切 K;确定性的跨 CTA 归约)。
只在 5090 上、M = 9..16 时用;M ≤ 8 仍是 `nvfp4_mma`(那时 x 在 L1 里,原 kernel 更快),
Thor 上 cutlass FP4 在 M=16 已到 87–94% 带宽、本来就没有断崖,新 kernel 反而更慢(28 层 18.3 vs 15.7 ms),不用。

| 5090,28 层线性层(含 rht128,`roofline_decode.py`) | M=8 | M=12 | M=16 | M=32 |
|---|---|---|---|---|
| 修复前 | 2.72 ms | 5.03 ms | 4.75 ms | 4.59 ms |
| 修复后 | 2.80 ms(同一路径,噪声) | **3.43 ms(1.47×)** | **3.50 ms(1.36×)** | 4.61 ms |

| 5090 端到端(tok/s,ABBA 两次平均,`LAMQ_NVFP4_RS` 0 → 1) | batch 4 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|
| 修复前 | 1030 | 1976 | 2027 | 2678 | 3732 | 5254 |
| 修复后 | 1033 | 1975 | **2468(+21.8%)** | **3247(+21.2%)** | 3908(噪声内) | 5259 |

batch 8 → 16 的吞吐从只涨 1.36 倍变成涨 1.64 倍,而且 batch 9–16 留在 W4A16。
还没到底:新分块下 gate_up 只到 ~70% 带宽(原 kernel 在 M=8 时 93%),预取深度 1/2/4、切 K 段数都改变不了,原因未查清
(扫描结果见 `results/2026-12-16/rs/`)。

## 6. 目录

```text
setup.py                      # CUDA 扩展(C++20)
pack_hf_to_lamq.py            # 打包:marlin4 / rtr3 / nvfp4(rtn | ldlq)
eval_ppl_kl.py                # WikiText-2 PPL / KL / Top-1(rtr3 与 nvfp4 两种数值;--lm-head / --embed 变体)
docs/compiler_workflow.md     # 按 AI 编译器六个阶段的分析与优化(2026-12-16)
tests/test_kernels.py         # 算子正确性(含 PDL 逐位一致、bias 融合、lm_head 变体)
tests/test_ir.py              # IR 级回归:张量核指令 / cp.async / 寄存器溢出
benchmarks/bench_linear.py    # 单层 / 7B 线性层合计(轮转权重,避开 L2)
benchmarks/roofline_decode.py # 带宽上限、每 kernel 固定开销、逐层 roofline
benchmarks/bench_pdl.py       # PDL / 预取 A/B(112 对 rht128→mma,交替测)
benchmarks/bench_rs.py        # nvfp4_mma vs nvfp4_mma_rs(预取深度 × 切 K 段数)vs cutlass,M = 8..16
benchmarks/tune_lm_head.py    # lm_head Triton kernel 调参(写回 dsl/pretuned.json)+ 各格式对比
benchmarks/jit_startup.py     # JIT 启动耗时:autotune vs 调参库,冷 / 热缓存
benchmarks/nsys_bubbles.py    # nsys sqlite → 按衔接类型拆 kernel 空泡
benchmarks/bench_vllm_e2e.py  # vLLM 端到端吞吐(e2e_table.py 汇总多个 JSON)
results/2026-12-15/           # 5090 / Thor 的原始输出(第一、二轮)
results/2026-12-16/           # 六阶段那一轮的原始输出
vllm_lamq/
  plugin.py                   # vLLM QuantizationConfig + 三种 LinearMethod + lm_head / embedding 量化方法
  ops.py                      # torch.library 自定义算子与按 M / 设备分发
  dsl/w8a16.py                # Triton(MLIR)写的 lm_head W8A16 kernel
  dsl/w4a16.py                # Triton W4A16(int4 g128,组内低 / 高半字节布局)
  dsl/lm_head.py              # lm_head 各量化变体(int8 / int4 / int4r / nvfp4)
  dsl/_tune.py, pretuned.json # 按设备 + M 桶的 Triton 配置调参库
  rtr3_codec.py               # rtr3 码本拟合、Viterbi 编码
  csrc/lamq_kernels.cu        # 全部 CUDA 内核
```

早期在 RTX 3080 Ti(sm_86)上的说明见 `lookatmyquant_vllm_plugin_readme.md`。
