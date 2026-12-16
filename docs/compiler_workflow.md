# 按 AI 编译器工程师的六个阶段优化 laqt(Qwen2.5-7B nvfp4-ldlq,RTX 5090 + Jetson Thor)

| 阶段 | 核心问题 | 本仓库里的工具 / 产出 |
|---|---|---|
| 1 瓶颈剖析 | 时间花在哪、离上限多远、动态 shape 怎么分布 | `benchmarks/roofline_decode.py`、`profile_decode.py` + `nsys_kernel_summary.py` + `nsys_bubbles.py` |
| 2 图级优化 | 图捕获、融合、分布式切分 | vLLM 编译产物审计、bias 尾声融合(已做)、RMSNorm+RHT 融合 pass(设计 + 成本模型) |
| 3 内存规划 | 峰值显存、权重压缩、片上 SRAM | vLLM 显存水位、lm_head / embedding 量化 |
| 4 多级 Codegen | tiling、流水、张量核 / 量化映射 | Triton W4A16(布局协同设计)、NVFP4 lm_head 复用手写 kernel |
| 5 微架构调优 | 寄存器、调度、kernel 间衔接 | `cuobjdump` 资源表、PDL + 寄存器双缓冲(`benchmarks/bench_pdl.py`) |
| 6 验证与集成 | 数值、CUDA Graph、JIT/AOT 缓存、回归 | `tests/test_kernels.py`(8 节)、`tests/test_ir.py`(FileCheck 式)、`dsl/pretuned.json`、`eval_ppl_kl.py` |

所有数字都是同一时段内的实测(5090 同一配置跨时段能漂 ~4%,只比同一时段的 A/B);原始输出在 `results/2026-12-16/`。

---

## 1. 瓶颈剖析

### 1.1 roofline 的两个分母

| | RTX 5090(sm_120,170 SM) | Jetson Thor(sm_110,20 SM) |
|---|---|---|
| 显存读带宽上限(Triton 流式读 2 GiB) | **1691 GB/s** | **263–269 GB/s** |
| 张量核峰值(bf16,之前 cuBLAS 实测) | 214 TFLOPS | 105 TFLOPS |
| roofline 拐点 | 127 FLOP/B | 400 FLOP/B |
| CUDA Graph 里每个 kernel 的固定开销(空 kernel) | 0.70 µs | 0.6 µs |

W4A16 每个权重 0.5625 B:M=1 时算术强度 3.6 FLOP/B,M=16 时 57 FLOP/B,**decode 在所有 batch 下都远在带宽墙这一侧**;
prefill(M=4096,~15 k FLOP/B)才是算力墙(Thor 上已经是 tcgen05 + 2-SM + 原生块缩放 FP4,见 README §5.5)。

### 1.2 一步 decode 的时间去哪了(nsys,`--cuda-graph-trace=node`,int8 lm_head)

| | 5090 | Thor(nsys 自身把时间拉长约 1.26×) |
|---|---|---|
| 每步 kernel 数 | 500 | 529 |
| nvfp4_mma(线性层) | 2414 µs(68.9%) | 84.5% |
| attention(FA2 splitkv + combine + KV 写入) | 358 µs(10.2%) | 2.1% |
| lm_head(Triton W8A16) | 331 µs(9.5%) | 9.9% |
| rht128 | 115 µs(3.3%) | 0.9% |
| Inductor 生成的融合核(RMSNorm / RoPE / SiLU / bias) | 186 µs(5.3%) | 1.1% |
| **GPU 忙碌 / graph 内衔接空泡 / 主机侧空闲** | **91.0% / 8.4% / 0.6%** | **99.4% / 0.4% / 0.2%** |
| 每个 kernel 衔接的空泡(p50) | 0.51 µs | 0.03 µs |

两台机器的瓶颈不一样:
* **5090**:kernel 衔接空泡占 8.4%(317 µs/步),和 roofline 测出的"每个 kernel 0.7 µs × 每步 ~500 个"对得上 ——
  小 kernel 太多。线性层整体到 85% 字节下限,但小层效率低(M=1:qkv 63–67%、o_proj 55–57%,gate_up 94%、down 85%)。
* **Thor**:kernel 首尾相接(忙碌 99.4%),线性层整串到字节下限的 89%(M=1:qkv 85%、o_proj 82%、gate_up 93%、down 82%),
  lm_head 95%。**剩下唯一的大杠杆是字节数**。

(Thor 的逐层数字要按时间预热 ≥1 s 再测:第一版只回放 3 次就计时,同一层先测的 M 比后测的慢,down_proj 测成 50%。)

### 1.3 动态 shape:三层分桶

1. vLLM 按 51 个 batch 大小(1、2、4、8、16、24、32…)各录一个 CUDA Graph,实际 batch 向上补齐到最近的桶;
2. 插件在 nvfp4 线性层里按 M 分发:M ≤ 12(5090)/ 8(Thor)走 W4A16 张量核 mma,否则走 RHT + 激活 FP4 量化 + cutlass(W4A4);
3. lm_head 的 Triton kernel 按 M 分成 BLOCK_M = 16/32/64/128 四个桶。

叠在一起的结果:**batch 1–8 走 W4A16;batch 9–16 被补齐到 16,切到 W4A4**,数值也从 W4A16 变成 W4A4(KL 约 2.8 倍)。
* **5090 有断崖**:线性层时间 M=8 → M=16 从 2.74 ms 跳到 4.73 ms(1.7×),端到端 M=8 → 16 吞吐只涨 1.34×。
  mma 自己在 M=16 更慢(gate_up 121 µs vs M=8 的 48 µs),所以拐点只能设在 12。更可能的原因:nvfp4_mma 每个 CTA
  只算 16 行输出,M=16 时每个 CTA 都要把 16×K 的 x 从 L2 重读一遍(gate_up 2368 个 CTA → ~270 MB 的 L2 读,
  与 76 MB 的权重读同量级),而且 N 越大(CTA 越多)掉得越狠。
  **后续已修(README §5.8)**:`nvfp4_mma_rs` 一个 CTA 算 128 行、8 个 warp 共用 x,小层切 K、跨 CTA 确定性归约;
  5090 上 M=12 / 16 的线性层 5.03 / 4.75 → 3.43 / 3.50 ms,端到端 batch 12 / 16 +21.8% / +21.2%,这段 batch 留在 W4A16。
* **Thor 没有断崖**:cutlass W4A4 在 Thor 上也到字节下限的 89%(M=16 的线性层 15.3 ms,和 M=1 一样)。

---

## 2. 图级优化

### 2.1 图捕获审计(vLLM 0.34 + torch 2.14)

* Dynamo 把整个 backbone 抓成**一张图、0 个 graph break**(fullgraph),batch 维是符号 `s72`,只编译一次(compile range 1..8192);
* 在 28 个注意力算子处切成 29 段(piecewise),每段一个 CUDA Graph;decode 还有 FULL graph;
* vLLM 默认已开 Inductor 的 `combo_kernels`(横向融合)和异步调度;
* `lamq.nvfp4_linear` / `lamq.rht128` 在图里是**黑盒** custom op,编译器只从 `register_fake` 知道输出形状。

Inductor 把每层几十个小节点融成 6 个 Triton kernel(2×add+RMSNorm、2×RoPE、1×qkv bias、1×SiLU·mul)。
Inductor 写的 add+RMSNorm:两遍循环,第一遍求 (x+res)² 的和,第二遍归一化乘权重,中间值不回显存。

### 2.2 已做:qkv bias 的尾声融合(epilogue fusion)

`triton_poi_fused_add_4` 是 qkv 的 bias 加法(把 [4608] 原地加到整个 GEMM 输出上;RoPE kernel 里又为 q/k 各加一遍)。
把 bias 传进 `lamq::nvfp4_linear`,在 nvfp4_mma 的尾声里 fp32 加完再取整一次:图里不再有 add 节点 →
每层少一个 kernel(每步少 28 个),RoPE kernel 也不用再读 bias。

* 每步 kernel 数:5090 500 → **472**、Thor 529 → **501**;5090 上 Inductor 融合核每步 67 → 48 µs(RoPE kernel 也不再读 bias)。
* 端到端(同一时段,只切 `LAMQ_FUSE_BIAS`,其余都是最终默认):5090 M=1 / 4 **+1.1% / +2.1%**(M=8 那组对照两次差 4.6%,不下结论);
  Thor +0.0% / +0.4% / +0.4%(Thor 的 kernel 本来就首尾相接,少一个 kernel 只省它自己那 ~1 µs)。
* 数值:bias 在 fp32 里加完只取整一次(原来是 GEMM 先取整到 bf16、再加 bias 再取整),测试对 fp32 参考仍在 bf16 取整误差内。
* 实现上的坑:开关不能放在插件的 `apply()` 里 —— 它会被 Dynamo 追踪,而 vLLM 的编译缓存键不含我们的环境变量,
  切换开关会加载另一种图。现在 bias 总是传进 custom op,开关在 op 内部读。

### 2.3 设计但没做:RMSNorm / SiLU·mul + RHT 融合 pass

| | 内容 |
|---|---|
| 模式 | `vllm_ir.fused_add_rms_norm → getitem[0] → (view/contiguous)* → lamq.nvfp4_linear(x, signs, …)`;`mul(silu(slice), slice) → lamq.nvfp4_linear` |
| 替换 | `lamq.fused_add_rms_norm_rht(x, res, γ, eps, signs)`(Triton:行切成 [28,128],与 128×128 Hadamard 做 `tl.dot`)+ 跳过 RHT 的 linear |
| 挂接点 | `compilation_config.inductor_passes["post_grad_custom_pre_pass"]`,它在 vLLM 的 `VllmIRLoweringPass` 之前跑,能看到未降级的 `vllm_ir` 算子 |
| 难点 | prefill 分支要的是"未旋转、再量化"的输入(融合 kernel 与 linear 用同一个 M 拐点函数决定输出哪种);插件无法自动注册 pass,需要用户配 compilation_config;vLLM 编译缓存键不含 pass 的开关 |
| 收益上限 | 消掉每步 112 个 rht128 中的 84 个:5090 ≈ 84×(1.0 µs kernel + 0.5 µs 衔接) ≈ 130 µs(**≤3.4%**);Thor **<1%** |

按成本模型,先做了更便宜的 PDL(§5)和 bias 融合;这个 pass 留作 5090 小 batch 延迟的下一步。

### 2.4 分布式切分

单卡,不适用(多卡 TP 的实测结论见 memory:只有撞带宽墙时才赚)。

---

## 3. 内存规划

vLLM 启动时先用 `max_num_batched_tokens` 跑一次假的前向量出激活峰值,剩下的显存全给 KV cache。所以**权重每省 1 GiB,
KV cache 就多 1 GiB**(Qwen2.5-7B 每个 token 的 KV 是 28 层 × 2 × 4 头 × 128 × 2 B = 56 KiB)。

| 配置(5090,`gpu_memory_utilization=0.85`) | 权重(vLLM "Model loading took") | KV cache 容量 | 精度(KL) | 速度 |
|---|---|---|---|---|
| lm_head bf16(上一轮之前) | 5.54 GiB(推算) | ~352k token(推算) | 0.0303 | — |
| **默认:lm_head int8** | **5.03 GiB** | **361,472 token** | 0.0315 | 基准 |
| lm_head nvfp4(可选) | 4.81 GiB | 365,568 | 0.0601 | M≤8 快 ~10% |
| lm_head int4r(对照) | 4.79 GiB | 366,592 | 0.0708 | M=1 快 2.7% |
| **lm_head int8 + `LAMQ_EMBED=int8`** | **4.53 GiB** | **371,712(+10,240,+2.8%)** | **0.0315(不变)** | **不变** |

* **int8 embedding 是白送的**:PPL 7.6059 → 7.6066、KL 和 top-1 到第 4 位不变,e2e 速度不变,省 0.5 GiB 给 KV cache。
  取行 + 反量化写成普通 torch 运算,在编译图里被 Inductor 融成一个 gather kernel。为保守起见默认没开,建议开。
* **激活峰值**:5090(max_num_batched_tokens 8192)1.06 GiB,Thor(16384)2.15 GiB;我们的算子在 prefill 分支里的临时张量
  (激活 FP4 量化结果、rtr3 的分块反量化缓冲 ≤128 MB)都算在这里面。
* **片上 SRAM**:rtr3 的成对查找表每 CTA 128 KB,只在 Thor(每 block 可用 227 KB)上用;5090 每 block 只有 99 KB,用 16 KB 的 float 表。
  nvfp4_mma 只用 5–9 KB 静态 smem 做 8 个 warp 的跨 warp 归约;Triton W8A16 是 3 级流水 × (16×128 bf16 + 128×128 int8) ≈ 60 KB。

* **配置陷阱**:vLLM 的编译缓存键只含 `VLLM_*` 环境变量和被追踪源码的内容,不含插件的环境变量。
  第一次测 `LAMQ_EMBED=int8` 时,vLLM 加载了 bf16 embedding 版的编译产物,去读已经清空的 bf16 表,直接 illegal memory access。
  现在插件在 `from_config` 里把它记进 `quantization_config`(它是 hf_config 的一部分,属于缓存键);
  `LAMQ_FUSE_BIAS` 放在 custom op 内部读,图结构不随开关变。

---

## 4. 多级 Codegen

### 4.1 Triton 把 30 行 Python 变成机器码:94 个 MLIR pass

(上一轮 `ir_probe` 抓的 lm_head W8A16 kernel,TTIR 177 行 → TTGIR 268 → LLVM IR 981 → PTX 1718 → SASS)

| pass | 做了什么 |
|---|---|
| ConvertTritonToTritonGPU / Coalesce | 定布局:每线程一次连续读 16 B(int8 16 个、bf16 8 个) |
| RemoveLayoutConversions | 布局转换 37 → 5 |
| AccelerateMatmul | `tt.dot` → `mma.sync.m16n8k16`;**同一份源码 BLOCK_M=128 时 Thor 选 tcgen05(累加器在 TMEM),5090 仍是 mma.sync** |
| ScheduleLoops + Pipeline | 软件流水:`cp.async` 进共享内存环形缓冲,算第 i 块时在读第 i+2 块 |

这些选择现在由 `tests/test_ir.py` 锁住(见 §6)。

### 4.2 lm_head 再降字节:Triton 的 int4

int8 lm_head 之后,Thor 上 lm_head 仍占每步 ~12%,decode 又是带宽墙,所以先试 int4(`vllm_lamq/dsl/w4a16.py`):
* **布局协同设计**:每 128 个权重一组,组内第 j 个字节的低 4 位存第 j 个、高 4 位存第 j+64 个。kernel 把 [BN, 64] 字节
  拆成低 / 高两块,分别与 x 的前 64 / 后 64 列 `tl.dot`,不需要任何 nibble 交错;组 scale 乘在 fp32 部分和上。
* **第二版**:nibble 直接拼成浮点位模式(bf16 `0x4300|v` = 128+v),偏置每组减一次 `136·Σx`(零点折叠),每个权重只剩 3 条整数指令。
  在 5090 上没有变快(221 → 227–234 µs),说明瓶颈不在整数→浮点转换。

| lm_head,M=1(单位 µs,括号里是带宽 / 占流式读上限) | 5090 | Thor |
|---|---|---|
| bf16 cuBLAS | 694 | 4640 |
| int8 Triton W8A16 | 328(1662 GB/s,98%) | 2171(251 GB/s,95%) |
| int4 Triton W4A16(第二版) | 234(1199 GB/s,**71%**) | 1270(221 GB/s,**84%**) |
| **nvfp4(手写 `nvfp4_mma`,§4.3)** | **186(1652 GB/s,98%)** | **1230(249 GB/s,95%)** |

字节减半后,Triton 的 int4 只吃到 71% / 84% 带宽,而同样 4 bit 的手写 NVFP4 路径吃到 98% / 95%。差别在
"反量化后的权重怎么变成张量核的操作数":Triton 的 `tl.dot` 要先把解出来的 bf16 权重换成操作数布局,
手写 kernel 用 Blackwell 的 `cvt e2m1x2→f16x2` 指令解码,K 维置换让解出的寄存器直接就是 mma 的 A 片段。

**测量教训(Thor)**:前两次在 Thor 上调参时,cuBLAS bf16 测出 7.5 ms、int4 测出 2.9 ms(98 GB/s,比 int8 还慢),
autotune 每个桶要 10–23 s;第三次 bf16 4.6 ms、int4 1.27 ms,autotune 每桶 1.5–4 s。不受我们改动影响的 cuBLAS
都差了 1.6×,说明前两次整段时间 GPU 受了干扰 —— 而那时选出的 int4 配置已经写进了调参库,第三轮的 e2e(int4r 头不提速)
用的就是它。所以 `tune_lm_head.py` 现在先做"测量环境体检":int8 在 M=1 达不到流式读上限的 85% 就不写回。

精度上 int4 不划算(全量 WikiText-2,见 §6):int4 lm_head 的 KL 0.0913、加 RHT 也有 0.0708,是 int8(0.0315)的 2–3 倍。

### 4.3 把格式映射到硬件:NVFP4 lm_head 复用手写 kernel

`LAMQ_LMHEAD=nvfp4`:加载时对 lm_head 做 RHT,再用 vLLM 的 `scaled_fp4_quant` 打成 NVFP4(和线性层同一种格式),
运行时 `rht128 + nvfp4_mma`;M > 8 按 8 行切片(NT=2 的 9..16 版本在 5090 上慢 2.6×,不用)。

| | 5090 | Thor |
|---|---|---|
| 单层 M=1 | **186 µs(98%)**,int8 是 328 | **1230 µs(95%)**,int8 是 2171 |
| 单层 M=16(两片) | 376 µs,int8 是 332 | 2450 µs,int8 是 2166 |
| 端到端 M=1 / 4 / 8 | **+11.1% / +10.1% / +9.6%** | **+6.2% / +5.6% / +5.2%** |
| 端到端 M=16 / 32 | +2.2% / −4.9% | −0.8% |
| 精度(全量 WikiText-2) | PPL 7.8290(+0.369),KL **0.0601**,top-1 86.95% | 同 |

* Thor 上 e2e 提升和 kernel 省下的 941 µs/步完全对得上。
* 5090 上 e2e 每步省 375 µs,比 kernel 本身省的 143 µs 多。nsys 时间线显示多出来的 222 µs 在 CUDA Graph 内部:
  每个 kernel 衔接都快了 ~0.2 µs、rht128 短了 ~0.6 µs,访存型的 mma 不变。不是降频(运行时 SM 时钟中位数两边都是 2902 MHz),
  也不是主机侧发射开销(两条路径每次调用都是 ~20 µs)。PDL 对 nvfp4 头这对 kernel 也有效(PDL 关时 +8.4%、开时 +11.2%)。
  剩下的原因没有查清。
* 结论:速度最好,但 KL 几乎翻倍(0.0315 → 0.0601)。只建议 batch ≤ 8、延迟优先且能接受这个精度损失时打开;默认仍 int8。

---

## 5. 微架构调优

### 5.1 资源占用与一次被测试抓住的回归

| kernel | 寄存器 | 栈 / 本地内存 | smem |
|---|---|---|---|
| nvfp4_mma(8 个实例化) | 48–64 | 0 | 5–9 KB(静态) |
| rht128 | 16–18 | 0 | 0 |
| rtr3_mma(8 个实例化) | 48–70 | 一个实例化 8 B 栈帧(原有) | 动态,LUT 16 KB / 128 KB |

给 nvfp4_mma 加寄存器双缓冲预取时,第一版写成了 `const uint32_t* w = reinterpret_cast<...>(&wa)` 再按下标读,
而 `wa` 在循环里被重新赋值 —— 取了地址的变量被 nvcc 放进本地内存栈帧(`STACK:8`)。`tests/test_ir.py` 当场报出,
改成按值返回结构体 + 按分量取字后回到 `STACK:0`。

### 5.2 kernel 间调度:PDL + 寄存器双缓冲

每个线性层是 `rht128 → nvfp4_mma` 两个紧挨的 kernel,mma 要读的权重与 rht128 无关:
* rht128 一开始就 `griddepcontrol.launch_dependents`,允许 mma 提前上 SM;
* mma 先发出第一块权重 / scale 的读(rtr3_mma 先灌 128 KB 查找表),再 `griddepcontrol.wait`,之后才读 x;
* 寄存器双缓冲:每个 warp 算第 ch 块时已发出第 ch+8 块的读。

正确性:`tests/test_kernels.py` 第 8 节把 4 层链式调用在 eager 与 CUDA Graph 回放下(每种选项回放 5 次)与基线**逐位比较**。

112 对 `rht128→mma`(28 层真实顺序,每层不同权重)录成一个 graph,4 种选项**交替**测 7 轮取中位数:

| M | 5090 原来 | 5090 PDL | 5090 PDL+预取 | Thor 原来 | Thor PDL | Thor PDL+预取 |
|---|---|---|---|---|---|---|
| 1 | 2.555 ms | **2.526(+1.1%)** | 2.545 | 15.418 ms | **15.309(+0.7%)** | 15.410 |
| 4 | 2.623 | **2.588(+1.4%)** | 2.624 | 15.759 | 15.676 | **15.438(+2.1%)** |
| 8 | 2.794 | **2.749(+1.6%)** | 2.800 | 15.998 | 15.908 | **15.598(+2.6%)** |

预取在 5090 上反而慢(170 个 SM 已经有足够的在途读),在 Thor 上 M≥4 时有用(访存延迟高)→
默认 `LAMQ_MMA_PREFETCH=auto`:SM ≤ 96 且 M ≥ 4 才开。

方法学教训:
* 第一版顺序测量时,Thor 上同一组选项先测的慢 30%(刚分配完大块内存后的已知现象),
  测出了"M=4 快 45%"这种矛盾数字;改成按时间预热 1–3 s + 交替多轮取中位数后才稳定。
* **nsys 衡量不了 PDL**:最终默认下 5090 的 graph 内衔接空泡从 8.4% 降到 5.5%(317 → 208 µs/步),但 PDL 让 kernel
  提前上 SM、在 `griddepcontrol.wait` 上等,nsys 记到的 kernel 时长随之变长(rht128 每步 115 → 154 µs),每步跨度几乎不变。
  PDL 的净收益只能看 graph 回放计时和端到端。

---

## 6. 验证与集成

* **数值**:`tests/test_kernels.py` 8 节(新增 int4/nvfp4 lm_head、bias 融合、PDL 逐位一致)两台全过;
  `eval_ppl_kl.py` 全量 WikiText-2(298,862 token)对 bf16 教师(PPL 7.4598):

  | 配置(线性层都是 nvfp4-ldlq W4A16) | PPL | KL | top-1 |
  |---|---|---|---|
  | **默认:int8 lm_head** | 7.6059 | 0.03151 | 92.06% |
  | + int8 embedding | 7.6066 | 0.03151 | 92.06% |
  | nvfp4 lm_head | 7.8290 | 0.06007 | 86.95% |
  | int4r lm_head(RHT + int4 g128) | 7.8777 | 0.07084 | 85.58% |
  | int4 lm_head | 8.0979 | 0.09125 | 84.10% |

  int8 头的数和上一轮逐位相同,说明 lm_head 代码的重构没有改数值;RHT 让 int4 头的 KL 从 0.091 降到 0.071,但 4 bit 的 lm_head 都太伤。
* **IR 级回归(FileCheck 思路)**:`tests/test_ir.py` 断言 Triton kernel 的 TTGIR 是 nvidia_mma v2、PTX 有
  `mma.sync.m16n8k16` + `cp.async`、无 `ld.local`;BLOCK_M=128 时 Thor 必须出 `tcgen05.mma`;
  `_C.so` 里 nvfp4_mma / rht128 无栈帧。两台全过。
* **CUDA Graph**:所有新算子都可捕获;PDL 在 graph 里生成 programmatic 依赖边,逐位一致。
* **JIT / AOT 缓存**:`@triton.autotune` 在每个进程、每个新 M 桶第一次调用时把全部候选编译一遍再逐个计时,
  vLLM 日志里表现为 "Model loading took 51 s(5090)/ 77 s(Thor)"(权重本身只读 1–3 s),而且改动前这段停顿
  会落在服务过程中(某个 batch 大小第一次出现时)。现在:按设备 + M 桶查调参库 `vllm_lamq/dsl/pretuned.json`
  (`benchmarks/tune_lm_head.py` 生成,`setup.py` 打进包里),加载权重后 `warmup()` 把 4 个桶先编好。
  `benchmarks/jit_startup.py`(每种情况一个新进程,int8 lm_head 4 个桶):

  | | autotune 冷缓存 | autotune 热缓存 | 调参库 冷缓存 | 调参库 热缓存 |
  |---|---|---|---|---|
  | 5090 | 46.0 s | 6.6 s | **1.8 s** | **0.8 s** |
  | Thor | 71.1 s | 11.3 s | **3.3 s** | **1.2 s** |

  vLLM 的 "Model loading took" 随之从 51 s → 2.7 s(5090)、77 s → 5.6–7.4 s(Thor)。
* **编译缓存键**:vLLM 0.34 的缓存键 = 配置(含整个 hf_config)+ 编译器 + 被追踪源码内容,不含插件环境变量。
  实测切换 `LAMQ_EMBED=int8` 会加载 bf16 embedding 版的编译产物,直接 illegal memory access。
  修法见 §3;对照实验一律 `VLLM_DISABLE_COMPILE_CACHE=1`。
* **最小复现 IR**:`MLIR_ENABLE_DUMP=1 TRITON_ALWAYS_COMPILE=1` + `kernel.asm[ttir/ttgir/llir/ptx/cubin]`(见 README §5.6)。

---

## 7. 端到端(vLLM 0.34 / 0.35,同一时段 A/B,聚合 tok/s)

"原始" = `LAMQ_PDL=0 LAMQ_MMA_PREFETCH=0 LAMQ_FUSE_BIAS=0`,"最终" = 默认;其余代码相同,lm_head 都是 int8。
按 原始 / 最终 / 只关 bias / 只关 bias / 最终 / 原始 的顺序跑(ABC-CBA),全程 `VLLM_DISABLE_COMPILE_CACHE=1`,表里是两次的平均。

| M | 5090 原始 | 5090 最终 | 变化 | 5090 nvfp4 头 | Thor 原始 | Thor 最终 | 变化 | Thor nvfp4 头 |
|---|---|---|---|---|---|---|---|---|
| 1 | 261.4 | 265.6 | **+1.6%** | 295.0 | 54.35 | 54.45 | +0.2% | 57.8 |
| 4 | 1008.7 | 1035.4 | **+2.6%** | 1140.2 | 211.3 | 217.05 | **+2.7%** | 229.3 |
| 8 | 1929.2 | 1973.4 | **+2.3%** | 2162.9 | 413.05 | 425.3 | **+3.0%** | 447.3 |
| 16 | 2641.2 | 2639.2 | ±0 | 2697.0 | 841.05 | 833.6 | −0.9% | 826.7 |
| 32 | 5205.3 | 5297.9 | +1.8%(噪声内) | 5036.3 | — | — | — | — |

* 两次"原始"在 M≤8 时几乎一样(5090 261.4/261.3、Thor 54.3/54.4),所以 M≤8 的提升是实的;M≥16 走 cutlass,PDL 不经过那条路,差别在噪声里。
* Thor M=16 的 −0.9% 两次都复现,但这条路径上没有 PDL / 预取的 kernel,原因没有查清。
* 拆开看(同一时段):5090 上 bias 融合 +1–2%、PDL +0.5–0.8%;Thor 上 PDL+预取 +2.4–2.6%(M=4/8)、bias 融合 +0.4%。
* rtr3 模型:PDL 在两台上都 ±0.5% 以内(rtr3_mma 是查表瓶颈,不是带宽 / 衔接瓶颈)。
* 加上本轮之前的工作,同一台 5090 上 nvfp4 M=1 从最初的 156 tok/s 到现在 266(默认)/ 295(nvfp4 头)。

---

## 8. 没做的、以及为什么

| 项目 | 上限(实测推算) | 原因 |
|---|---|---|
| RMSNorm/SiLU + RHT 融合 pass | 5090 ≤3.4%,Thor <1% | 见 §2.3;插件无法自动注册 pass |
| ~~5090 的 M=16 断崖(batch 9–16)~~ | **已修**:线性层 4.75 → 3.50 ms,e2e +21% | 剩余:新分块下 gate_up 只到 ~70% 带宽(原 kernel M=8 时 93%),原因未查清 |
| 5090 换 nvfp4 头后图内也变快的原因 | 每步 ~220 µs | 不是降频、不是主机侧发射;需要更细的 nsys / ncu |
| Thor M=16 的 −0.9% | — | 这条路径上没有本轮改过的 kernel,原因未查 |
| 注意力后端 | 5090 上 TRITON_ATTN 比默认快 2–3%(M ≤ 8) | 与上下文长度有关,没改默认 |
| 小层(qkv / o_proj)效率 55–66% | 5090 ~170 µs/步 | 固定开销 + 爬坡;要么并 kernel 要么 PDL 跨更多 kernel |
