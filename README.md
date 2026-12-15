# LAQT (vllm_lamq)

## Blackwell (RTX 5090 / sm_120) 适配与实测

* **测试环境**：NVIDIA GeForce RTX 5090（`sm_120`，170 SMs，32 GiB GDDR7）、CUDA 13.0、PyTorch `2.14.0+cu130`（C++20）、vLLM `0.34.0`。
* **核心适配**：
  * 统一单文件内核 `vllm_lamq/csrc/lamq_kernels.cu`（`cudaDeviceGetAttribute` 兼容 CUDA 13.0，C++20 编译）。
  * `rht128` 升级为零 SMEM 寄存器蝶形实现（单次发射底噪 `2.1 us`，28 层合计 `0.24 ms`）。
  * 针对 `sm_count > 96` 启用 170-SM 自适应 Split-K、`BM=8` 流式读 `X` 防寄存器溢出，并将 `rtr3_gemv / rtr3_matmul` 拐点自动设为 `M <= 16`（24 GB+ 显卡解包缓冲提升至 128 MB）。

### 1. M=1 单层微基准（CUDA Graph）

| 模型 | 代表层型 | `rht128` | `rtr3_gemv` | BF16 cuBLAS | 加速比 | 3-bit 真实带宽 | 等效 BF16 带宽 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B (28L) | `gate_up` (`37888×3584`) | 2.2 us | 53.0 us | 153.6 us | **2.78×** | 960.7 GB/s | **4.92 TB/s** |
| Qwen2.5-7B (28L) | `down_proj` (`3584×18944`) | 2.1 us | 33.5 us | 70.2 us | **1.97×** | 759.1 GB/s | **3.81 TB/s** |
| Qwen2.5-7B (28L) | **全 28 层线性合计** | 0.24 ms | 3.02 ms | 7.13 ms | **2.19×** | — | — |
| Qwen2.5-14B (48L) | `gate_up` (`27648×5120`) | 2.2 us | 51.4 us | 160.6 us | **3.00×** | **1,033.1 GB/s** | **5.29 TB/s** |
| Qwen2.5-14B (48L) | `down_proj` (`5120×13824`) | 2.1 us | 28.7 us | 73.2 us | **2.38×** | 924.5 GB/s | **4.60 TB/s** |
| Qwen2.5-14B (48L) | **全 48 层线性合计** | 0.41 ms | 5.48 ms | 12.87 ms | **2.19×** | — | — |

### 2. Qwen2.5-7B-Instruct 3-bit `rtr3` 端到端实测（vLLM 0.34.0）

* **权重体积**：`4.64 GB`（BF16 约 `15.2 GB`，打包峰值显存 `8.72 GB`）
* **WikiText-2 Test（`seq_len=2048`，298,862 tokens）**：
  * BF16 Reference PPL：`7.4598`
  * 3-bit `rtr3` PPL：**`7.8807`**（`+0.4209`）
  * Exact KL(`BF16 || 3-bit`)：**`0.08150 nats/token`**

| Batch `M` | 耗时（256 tok/流） | 单流吞吐 | 聚合吞吐 | 路由内核 |
|---:|---:|---:|---:|---|
| 1 | 1.10 s | **233.6 tok/s** | **233.6 tok/s** | `rtr3_gemv` (170-SM Split-K) |
| 4 | 1.64 s | 156.6 tok/s | 626.3 tok/s | `rtr3_gemv` (`BM=4`) |
| 8 | 2.37 s | 107.9 tok/s | 863.5 tok/s | `rtr3_gemv` (`BM=8`) |
| 16 | 4.22 s | 60.7 tok/s | 971.4 tok/s | `rtr3_gemv` (`BM=8`) |
| 32 | 4.98 s | 51.4 tok/s | **1,644.8 tok/s** | `rtr3_matmul` (Deq + cuBLAS) |
