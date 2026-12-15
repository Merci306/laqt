# vllm-lamq: LookAtMyQuant 4-bit Marlin & 3-bit Trellis (`rtr3`) Plugin for vLLM

本项目将 **LookAtMyQuant** 的随机 Hadamard 变换（RHT-128）、逐层真序列校准（True Sequential + QEP）以及 **4-bit Marlin / 3-bit `rtr3` Trellis 格型编码** 完整接入 **vLLM V1** 引擎，并针对 **NVIDIA Ampere（`sm_86`，RTX 3080 Ti 12 GB）** 进行了底层 CUDA 算子与显存深度优化。

---

## 1. 核心特性与架构

* **双引擎量化路由 (`vllm_lamq/plugin.py`)**：
  * 注册 `--quantization lookatmyquant`，根据权重 `config.json` 中的 `"format"` 字段自动路由至 **4-bit `marlin4`** 或 **3-bit `rtr3`**，原生支持融合分片加载（`qkv_proj` / `gate_up_proj`）与 `torch.compile(fullgraph=True)` / CUDA Graph 零断图捕获。
* **定制 Ampere (`sm_86`) CUDA 算子 (`vllm_lamq/csrc/`)**：
  * `rht128_forward`：Block-128 随机 Hadamard 变换，在线抑制通道离群值。
  * `ldlq_block128_forward`：Warp 级 Block-128 LDLQ 量化误差回传内核。
  * `rtr3_viterbi_forward`：40 KB SMEM 全驻留 12-bit/3-bit 格型 Viterbi 编码内核（零 DRAM 中转，单层 `1536x1536` 编码从 1.6s 加速至约 15 ms）。
  * `rtr3_gemv_forward`（v3 满载自适应）：基于 16 KB `float[4096]` SMEM LUT、纯 32-bit `SHF.R`（`__funnelshift_r`）位提取、软件流水预取与自适应 CTA 内 Split-K，覆盖小批量 Decode（$M \le 8$）。
  * `rtr3_dequant_forward` + cuBLAS：向量化 SMEM-LUT 解包配合原生 Tensor Core GEMM（64 MB 工作区上限自动分片），覆盖大批量 Prefill（$M \ge 16$，在 3080 Ti 上可达 29.14 TFLOPS）。
* **12 GB 显存安全离线打包 (`pack_hf_to_lamq.py`, `rtr3_codec.py`)**：
  * 集成 WikiText-2 真实语料校准、True Sequential 激活流传播与 QEP 跨层误差补偿（$\alpha = 0.5$）。
  * 内置 4096 项单位高斯 EMA 格型码本拟合（SQNR 达 **17.25 dB**，逼近 3-bit 高斯香农界）。
  * 支持局部 GPU 加载与零 `eye(K)` 原地 Cholesky 求解，12 GB 显存可安全打包 1.5B 及 7B 模型。

---

## 2. 目录结构

```text
~/lamq_vllm_lab/
├── setup.py                     # CUDA 扩展构建脚本 (sm_86)
├── pack_hf_to_lamq.py           # 4-bit / 3-bit 离线量化与打包脚本 (True Seq + QEP)
├── eval_kl_ppl.py               # 4-bit WikiText-2 PPL / KL / Top-1 评测脚本
├── eval_rtr3_kl_ppl.py          # 3-bit rtr3 WikiText-2 PPL / KL / Top-1 评测脚本
├── test_vllm_rtr3.py            # vLLM V1 3-bit 离线推理与吞吐基准脚本
├── bench_serve.py               # vllm serve OpenAI API 并发吞吐压测脚本
├── rtr3_lut_L12_k3_ema.pt       # 缓存的 4096 项 EMA 高斯格型码本 (fp16)
└── vllm_lamq/
    ├── __init__.py
    ├── ops.py                   # torch.library.custom_op 注册与双路径分发 (M<=8 / M>8)
    ├── plugin.py                # vLLM QuantizationConfig & LinearMethod 插件
    ├── rtr3_codec.py            # EMA 码本拟合、CUDA Viterbi 编码与小端位流打包
    └── csrc/
        ├── rht128_kernels.cu    # RHT-128 & Block-128 LDLQ 内核与 PyBind 导出
        └── rtr3_kernels.cu      # 3-bit rtr3 v3 GEMV / Dequant / SMEM Viterbi 内核
```

---

## 3. 环境要求与编译安装

* **验证环境**：NVIDIA RTX 3080 Ti（12 GB, `sm_86`），Python 3.10，CUDA 12.8，PyTorch（BF16），vLLM V1（`0.17.x`）。
* **编译 CUDA 扩展**：

```bash
cd ~/lamq_vllm_lab
export CUDA_HOME=$(ls -d /usr/local/cuda-12* | sort -V | tail -n 1)
export PATH="$CUDA_HOME/bin:$PATH"

TORCH_CUDA_ARCH_LIST="8.6" python3 setup.py build_ext --inplace
```

---

## 4. 快速上手（全链路命令）

### 4.1 离线量化打包（WikiText-2 + True Sequential + QEP）

**打包 4-bit `marlin4` 模型：**
```bash
python3 ~/lamq_vllm_lab/pack_hf_to_lamq.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --out ~/lamq_vllm_lab/qwen25-1.5b-lamq \
  --fmt marlin4 \
  --calib-windows 64 --calib-len 512 --cross-alpha 0.5
```

**打包 3-bit `rtr3` Trellis 模型：**
```bash
python3 ~/lamq_vllm_lab/pack_hf_to_lamq.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --out ~/lamq_vllm_lab/qwen25-1.5b-rtr3 \
  --fmt rtr3 \
  --calib-windows 64 --calib-len 512 --cross-alpha 0.5
```

### 4.2 WikiText-2 精度评测（对比原版 BF16 教师模型）

```bash
# 评测 4-bit Marlin
python3 ~/lamq_vllm_lab/eval_kl_ppl.py

# 评测 3-bit rtr3 Trellis
python3 ~/lamq_vllm_lab/eval_rtr3_kl_ppl.py
```

### 4.3 vLLM V1 离线推理与吞吐测试

```bash
python3 ~/lamq_vllm_lab/test_vllm_rtr3.py
```

### 4.4 启动 OpenAI 兼容在线服务 (`vllm serve`)

```bash
# 启动 3-bit rtr3 服务（将路径替换为 qwen25-1.5b-lamq 即可启动 4-bit 服务）
vllm serve ~/lamq_vllm_lab/qwen25-1.5b-rtr3 \
  --served-model-name qwen25-1.5b-rtr3 \
  --quantization lookatmyquant \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 8192 \
  --max-num-seqs 16 \
  --host 127.0.0.1 \
  --port 8000
```

使用 `curl` 快速验证：
```bash
curl --noproxy 127.0.0.1 -sS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen25-1.5b-rtr3",
    "messages": [{"role": "user", "content": "What is 17 * 23? Show the arithmetic steps briefly."}],
    "temperature": 0.0,
    "max_tokens": 200
  }' | python3 -m json.tool
```

---

## 5. RTX 3080 Ti (`sm_86`) 实测基准

### 5.1 精度对比（`Qwen2.5-1.5B-Instruct`，WikiText-2 Test，64 × 511 = 32,704 tokens）

| 量化方案 | 权重体积 | PPL | PPL 增量 | KL 均值 / 中位数 (nats) | Top-1 一致率 |
|---|---:|---:|---:|---:|---:|
| **BF16 教师模型** | ~3.09 GB | 12.4308 | — | — | 100.00% |
| **LAMQ 4-bit (`marlin4`, g=128)** | 1.14 GB | **12.7320** | +0.3012 | **0.04012 / 0.01934** | **90.15%** |
| **LAMQ 3-bit (`rtr3`, per-row)** | **0.96 GB** | **13.2966** | +0.8658 | **0.09167 / 0.04355** | **85.55%** |

> 注：`Qwen2.5-1.5B` 未量化的共享词表占约 0.47 GB，196 个线性层实际已从 2.62 GB 压缩至 0.49 GB（压缩率 5.3×）。

### 5.2 3-bit `rtr3` 算子与端到端吞吐

* **单层大矩阵（`8192 × 4096`）**：
  * **Decode (`M=1`, v3 满载 GEMV)**：`56.4 us`（等效 BF16 带宽 **1,190 GB/s**）。
  * **Prefill (`M=512`, `rtr3_dequant + cuBLAS`)**：`1,179 us`（**29.14 TFLOPS**，相比初版 Triton 融合内核提速 **5.3×**）。
* **vLLM V1 端到端吞吐（`Qwen2.5-1.5B-Instruct`，3-bit `rtr3`，权重显存 0.91 GiB）**：

| 引擎版本 | 单流 Decode (`M=1`) | 8 并发总吞吐 (`M=8`) | 提升幅度 |
|---|---:|---:|---|
| 3-bit `rtr3` v2 基线 | 123.6 tok/s | 612.8 tok/s | — |
| **3-bit `rtr3` v3 满载自适应** | **202.3 tok/s** | **766.3 tok/s** | **1.64× (`M=1`) / 1.25× (`M=8`)** |

---

## 6. 关键工程排坑记录

1. **旋转空间海森矩阵正定性**：必须在 forward hook 中直接对激活 `x` 做 `rht128` 后再累加 $H_{\text{rot}} = X_{\text{rot}}^T X_{\text{rot}}$；若先收集未旋转的 $H$ 再转 `bf16` 旋转，会破坏正定性导致 `down_proj` Cholesky 失败并产生 `NaN`。
2. **Viterbi 分块状态连续性**：Block-LDLQ 传入 CUDA Viterbi 内核的 `cur_state = path[:, -1]` 必须调用 `.contiguous()`，否则非连续 stride 视图会导致内核越界读取邻行状态，破坏 12-bit 移位格型约束。
3. **`sm_86` 查表与融合消融结论**：
   * 32 路随机查表在 `sm_86` 上 **16 KB `float[4096]` SMEM LUT** 显著快于 L1 `__ldg` 查表及 128 KB 双权重表；通过 16-Warp 满载占用率（48 warps/SM）+ 软件流水预取可有效掩盖 bank conflict。
   * 将 `rht128` 强行融合进 GEMV 会导致单个 token 的旋转被重复计算 $N$ 遍并堵死 MIO 管线，保持 `rht128` 在 GEMV 外部独立执行一次才是全局最优。