from __future__ import annotations
import inspect
import os
import typing
from typing import Any, Optional
import torch

import vllm.model_executor.layers.quantization as qmod
from vllm.model_executor.layers.quantization import (
    QUANTIZATION_METHODS,
    register_quantization_config,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

_WORKSPACE_CACHE: dict[torch.device, torch.Tensor] = {}
_LAMQ_METHODS_CACHE = None


def _make_lamq_loader(part_sizes: list[int], is_shared_input: bool = False):
    shard_map = {"q": 0, "k": 1, "v": 2, 0: 0, 1: 1, 2: 2}

    def loader(param: torch.nn.Parameter, loaded_weight: torch.Tensor, *args, **kwargs):
        if is_shared_input:
            param.data.copy_(loaded_weight.to(param.dtype))
            return
        shard_id = args[0] if args else kwargs.get("loaded_shard_id", None)
        if shard_id is None:
            param.data.copy_(loaded_weight.to(param.dtype))
        else:
            idx = shard_map[shard_id]
            offset = sum(part_sizes[:idx])
            size = part_sizes[idx]
            param.data.narrow(0, offset, size).copy_(loaded_weight.to(param.dtype))

    return loader


def _get_lamq_linear_methods():
    global _LAMQ_METHODS_CACHE
    if _LAMQ_METHODS_CACHE is not None:
        return _LAMQ_METHODS_CACHE

    from vllm.model_executor.layers.linear import LinearMethodBase
    from vllm.model_executor.utils import set_weight_attrs
    import vllm_lamq.ops  # noqa: F401

    class LAMQLinearMethod(LinearMethodBase):
        def __init__(self, quant_config: LookAtMyQuantConfig):
            from vllm import _custom_ops as ops
            from vllm.model_executor.layers.quantization.utils import marlin_utils as mu
            from vllm.scalar_type import scalar_types

            self.cfg = quant_config
            self._ops = ops
            self._mu = mu
            self._uint4b8 = scalar_types.uint4b8
            self._marlin_params = list(inspect.signature(ops.marlin_gemm).parameters.items())
            self._repack_sig = set(inspect.signature(ops.gptq_marlin_repack).parameters.keys())
            self.workspace: Optional[torch.Tensor] = None

        def _get_workspace(self, dev: torch.device) -> torch.Tensor:
            if dev not in _WORKSPACE_CACHE:
                if hasattr(self._mu, "marlin_make_workspace_new"):
                    _WORKSPACE_CACHE[dev] = self._mu.marlin_make_workspace_new(dev)
                else:
                    sms = torch.cuda.get_device_properties(dev).multi_processor_count
                    _WORKSPACE_CACHE[dev] = torch.zeros(sms * 4, dtype=torch.int32, device=dev)
            return _WORKSPACE_CACHE[dev]

        def create_weights(
            self,
            layer: torch.nn.Module,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs,
        ):
            N = sum(output_partition_sizes)
            K = input_size_per_partition
            if K % 128 != 0 or N % 64 != 0:
                raise ValueError(f"LAMQ Marlin4 requires K%128==0 and N%64==0, got N={N}, K={K}")
            layer.N = N
            layer.K = K
            layer.params_dtype = params_dtype

            qweight = torch.nn.Parameter(torch.empty((N, K // 2), dtype=torch.uint8), requires_grad=False)
            scales = torch.nn.Parameter(
                torch.empty((N, K // self.cfg.group_size), dtype=params_dtype), requires_grad=False
            )
            rht_signs = torch.nn.Parameter(torch.ones((K,), dtype=torch.float32), requires_grad=False)

            row_loader = _make_lamq_loader(output_partition_sizes, is_shared_input=False)
            sign_loader = _make_lamq_loader(output_partition_sizes, is_shared_input=True)
            set_weight_attrs(qweight, {"weight_loader": row_loader})
            set_weight_attrs(scales, {"weight_loader": row_loader})
            set_weight_attrs(rht_signs, {"weight_loader": sign_loader})

            layer.register_parameter("qweight", qweight)
            layer.register_parameter("scales", scales)
            layer.register_parameter("rht_signs", rht_signs)

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            dev = layer.qweight.device
            self.workspace = self._get_workspace(dev)
            N, K = layer.N, layer.K

            q_u8 = torch.empty((N, K), dtype=torch.uint8, device=dev)
            q_u8[:, 0::2] = layer.qweight.data & 0xF
            q_u8[:, 1::2] = (layer.qweight.data >> 4) & 0xF
            q_kn = q_u8.t().contiguous().to(torch.int32).reshape(K // 8, 8, N)
            qw = torch.zeros((K // 8, N), dtype=torch.int32, device=dev)
            for b in range(8):
                qw |= (q_kn[:, b, :] & 0xF) << (4 * b)

            perm = torch.empty(0, dtype=torch.int32, device=dev)
            marlin_q = (
                self._ops.gptq_marlin_repack(qw.contiguous(), K, N, 4)
                if "perm" not in self._repack_sig
                else self._ops.gptq_marlin_repack(qw.contiguous(), perm, K, N, 4)
            )
            marlin_s = self._mu.marlin_permute_scales(
                layer.scales.data.t().contiguous(),
                size_k=K,
                size_n=N,
                group_size=self.cfg.group_size,
            )

            layer.qweight = torch.nn.Parameter(marlin_q, requires_grad=False)
            layer.scales = torch.nn.Parameter(marlin_s, requires_grad=False)
            layer.rht_signs = torch.nn.Parameter(layer.rht_signs.data.contiguous(), requires_grad=False)
            del q_u8, q_kn, qw

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            orig_shape = x.shape
            x_2d = x.reshape(-1, layer.K).contiguous()
            x_rot = torch.empty_like(x_2d)
            torch.ops.lamq.rht128(x_2d, layer.rht_signs, x_rot)

            mapping = {
                "a": x_rot,
                "c": None,
                "b_q_weight": layer.qweight,
                "b_bias": None,
                "b_scales": layer.scales,
                "a_scales": None,
                "global_scale": None,
                "b_zeros": None,
                "g_idx": None,
                "perm": None,
                "workspace": self.workspace,
                "b_q_type": self._uint4b8,
                "size_m": x_rot.shape[0],
                "size_n": layer.N,
                "size_k": layer.K,
                "is_k_full": True,
                "use_atomic_add": False,
                "use_fp32_reduce": True,
                "is_zp_float": False,
            }
            kwargs = {
                name: mapping[name] if name in mapping else None
                for name, param in self._marlin_params
                if name in mapping or param.default is inspect.Parameter.empty
            }
            out = self._ops.marlin_gemm(**kwargs)
            if bias is not None:
                out = out + bias
            return out.reshape(*orig_shape[:-1], layer.N)

    class LAMQRTR3LinearMethod(LinearMethodBase):
        def __init__(self, quant_config: LookAtMyQuantConfig):
            self.cfg = quant_config

        def create_weights(
            self,
            layer: torch.nn.Module,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs,
        ):
            N = sum(output_partition_sizes)
            K = input_size_per_partition
            if K % 128 != 0:
                raise ValueError(f"LAMQ rtr3 requires K%128==0, got N={N}, K={K}")
            wpr = (K * 3) // 32
            layer.N = N
            layer.K = K
            layer.params_dtype = params_dtype

            qweight = torch.nn.Parameter(torch.empty((N, wpr), dtype=torch.int32), requires_grad=False)
            scales = torch.nn.Parameter(torch.empty((N,), dtype=torch.float16), requires_grad=False)
            rht_signs = torch.nn.Parameter(torch.ones((K,), dtype=torch.float32), requires_grad=False)
            rtr3_lut = torch.nn.Parameter(torch.zeros((4096,), dtype=torch.float16), requires_grad=False)

            row_loader = _make_lamq_loader(output_partition_sizes, is_shared_input=False)
            shared_loader = _make_lamq_loader(output_partition_sizes, is_shared_input=True)
            set_weight_attrs(qweight, {"weight_loader": row_loader})
            set_weight_attrs(scales, {"weight_loader": row_loader})
            set_weight_attrs(rht_signs, {"weight_loader": shared_loader})
            set_weight_attrs(rtr3_lut, {"weight_loader": shared_loader})

            layer.register_parameter("qweight", qweight)
            layer.register_parameter("scales", scales)
            layer.register_parameter("rht_signs", rht_signs)
            layer.register_parameter("rtr3_lut", rtr3_lut)

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            layer.qweight = torch.nn.Parameter(layer.qweight.data.contiguous(), requires_grad=False)
            layer.scales = torch.nn.Parameter(layer.scales.data.to(torch.float16).contiguous(), requires_grad=False)
            layer.rht_signs = torch.nn.Parameter(layer.rht_signs.data.to(torch.float32).contiguous(), requires_grad=False)
            layer.rtr3_lut = torch.nn.Parameter(layer.rtr3_lut.data.to(torch.float16).contiguous(), requires_grad=False)
            # Thor 这类 smem ≥ 128 KB/block 的卡:预先展开成对查表(每层 128 KB),decode(rtr3_mma / GEMV)的查表次数减半
            layer.rtr3_lut2 = None
            if vllm_lamq.ops.rtr3_pair_lut_supported(layer.qweight.device):
                layer.rtr3_lut2 = torch.nn.Parameter(
                    vllm_lamq.ops.rtr3_make_lut2(layer.rtr3_lut.data), requires_grad=False
                )

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            orig_shape = x.shape
            x_2d = x.reshape(-1, layer.K).contiguous()
            x_rot = torch.empty_like(x_2d)
            torch.ops.lamq.rht128(x_2d, layer.rht_signs, x_rot)

            out = torch.empty((x_rot.shape[0], layer.N), device=x_rot.device, dtype=x_rot.dtype)
            torch.ops.lamq.rtr3_linear(x_rot, layer.qweight, layer.scales, layer.rtr3_lut, out, layer.rtr3_lut2)
            if bias is not None:
                out = out + bias
            return out.reshape(*orig_shape[:-1], layer.N)


    class LAMQNVFP4LinearMethod(LinearMethodBase):
        def __init__(self, quant_config: LookAtMyQuantConfig):
            major, minor = torch.cuda.get_device_capability()
            if major < 10:
                raise ValueError(
                    f"LAMQ nvfp4 needs a Blackwell GPU (sm_100/sm_110/sm_120), got sm_{major}{minor}"
                )
            self.cfg = quant_config

        def create_weights(
            self,
            layer: torch.nn.Module,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs,
        ):
            N = sum(output_partition_sizes)
            K = input_size_per_partition
            if K % 128 != 0 or N % 16 != 0:
                raise ValueError(f"LAMQ NVFP4 requires K%128==0 and N%16==0, got N={N}, K={K}")
            layer.N = N
            layer.K = K
            layer.params_dtype = params_dtype

            qweight = torch.nn.Parameter(torch.empty((N, K // 2), dtype=torch.uint8), requires_grad=False)
            scales = torch.nn.Parameter(torch.empty((N, K // 16), dtype=torch.uint8), requires_grad=False)
            rht_signs = torch.nn.Parameter(torch.ones((K,), dtype=torch.float32), requires_grad=False)
            input_global_scale = torch.nn.Parameter(torch.ones((1,), dtype=torch.float32), requires_grad=False)
            weight_global_scale = torch.nn.Parameter(torch.ones((1,), dtype=torch.float32), requires_grad=False)

            row_loader = _make_lamq_loader(output_partition_sizes, is_shared_input=False)
            shared_loader = _make_lamq_loader(output_partition_sizes, is_shared_input=True)
            set_weight_attrs(qweight, {"weight_loader": row_loader})
            set_weight_attrs(scales, {"weight_loader": row_loader})
            set_weight_attrs(rht_signs, {"weight_loader": shared_loader})
            set_weight_attrs(input_global_scale, {"weight_loader": shared_loader})
            set_weight_attrs(weight_global_scale, {"weight_loader": shared_loader})

            layer.register_parameter("qweight", qweight)
            layer.register_parameter("scales", scales)
            layer.register_parameter("rht_signs", rht_signs)
            layer.register_parameter("input_global_scale", input_global_scale)
            layer.register_parameter("weight_global_scale", weight_global_scale)

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            N, K = layer.N, layer.K
            N_pad = ((N + 127) // 128) * 128
            s_lin = layer.scales.data.contiguous()
            if N_pad > N:
                s_pad = torch.zeros((N_pad, K // 16), dtype=torch.uint8, device=s_lin.device)
                s_pad[:N].copy_(s_lin)
            else:
                s_pad = s_lin
            s_swz = (
                s_pad.reshape(N_pad // 128, 4, 32, K // 64, 4)
                .permute(0, 3, 2, 1, 4)
                .contiguous()
                .reshape(N_pad, K // 16)
                .view(torch.float8_e4m3fn)
            )

            a_gs = layer.input_global_scale.data.to(torch.float32).contiguous()
            b_gs = layer.weight_global_scale.data.to(torch.float32).contiguous()
            alpha = (1.0 / (a_gs * b_gs)).contiguous()

            layer.qweight = torch.nn.Parameter(layer.qweight.data.contiguous(), requires_grad=False)
            layer.scales = torch.nn.Parameter(s_swz, requires_grad=False)
            layer.rht_signs = torch.nn.Parameter(layer.rht_signs.data.to(torch.float32).contiguous(), requires_grad=False)
            layer.input_global_scale = torch.nn.Parameter(a_gs, requires_grad=False)
            layer.weight_global_scale = torch.nn.Parameter(b_gs, requires_grad=False)
            layer.alpha = torch.nn.Parameter(alpha, requires_grad=False)
            # decode 的 W4A16 mma 只需要权重这一侧的全局 scale
            layer.w_inv_gs = torch.nn.Parameter((1.0 / b_gs).contiguous(), requires_grad=False)
            # M = 9..16 的行切分 kernel(只在 5090 这类 SM 多的卡上用)要一块切 K 的工作区;
            # CUDA Graph 捕获期间不能分配,所以加载时就按本层预留
            if vllm_lamq.ops._use_nvfp4_rs(layer.qweight.device):
                vllm_lamq.ops.nvfp4_rs_reserve(layer.qweight.device, N, K)

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            orig_shape = x.shape
            x_2d = x.reshape(-1, layer.K).contiguous()
            # M <= 拐点:RHT + W4A16 mma(张量核);否则 RHT+NVFP4 激活量化 + cutlass FP4 GEMM(分支在 op 内部)
            # bias 交给 op:mma 分支融进 GEMM 尾声,图里不再有单独的 add 节点(开关 LAMQ_FUSE_BIAS 在 op 里读)
            out = torch.ops.lamq.nvfp4_linear(
                x_2d, layer.rht_signs, layer.input_global_scale, layer.qweight,
                layer.scales, layer.alpha, layer.w_inv_gs, bias,
            )
            return out.reshape(*orig_shape[:-1], layer.N)

    _LAMQ_METHODS_CACHE = (LAMQLinearMethod, LAMQRTR3LinearMethod, LAMQNVFP4LinearMethod)
    return _LAMQ_METHODS_CACHE


class LookAtMyQuantConfig(QuantizationConfig):
    def __init__(
        self,
        group_size: int = 128,
        ignored_layers: Optional[list[str]] = None,
        fmt: str = "marlin4",
    ):
        super().__init__()
        self.group_size = group_size
        self.ignored_layers = ignored_layers or []
        self.fmt = fmt

    @classmethod
    def get_name(cls) -> str:
        return "lookatmyquant"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "LookAtMyQuantConfig":
        # 会改变被 torch.compile 追踪的图的运行时开关,记进 checkpoint 的 quantization_config 字典:
        # vLLM 的编译缓存键包含整个 hf_config(这个字典就是 hf_config.quantization_config 本身),
        # 不含非 VLLM_* 的环境变量 —— 不记的话,切换 LAMQ_EMBED 会静默加载另一种图的编译产物。
        config["_lamq_runtime"] = {"embed": os.environ.get("LAMQ_EMBED", "bf16").lower()}
        return cls(
            group_size=int(config.get("group_size", 128)),
            ignored_layers=list(config.get("ignored_layers", [])),
            fmt=str(config.get("format", "marlin4")).lower(),
        )

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

        try:
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                ParallelLMHead,
                UnquantizedEmbeddingMethod,
                VocabParallelEmbedding,
            )
            if isinstance(layer, ParallelLMHead) and _lm_head_mode() != "bf16":
                return _get_lm_head_method_cls()(_lm_head_mode())
            if (isinstance(layer, VocabParallelEmbedding) and not isinstance(layer, ParallelLMHead)
                    and os.environ.get("LAMQ_EMBED", "bf16").lower() == "int8"):
                return _get_embed_method_cls()()
            if isinstance(layer, (VocabParallelEmbedding, ParallelLMHead)):
                return UnquantizedEmbeddingMethod()
        except ImportError:
            pass

        if isinstance(layer, LinearBase):
            if any(
                prefix == ign or prefix.endswith("." + ign) or ign in prefix
                for ign in self.ignored_layers
            ):
                return UnquantizedLinearMethod()
            marlin4_cls, rtr3_cls, nvfp4_cls = _get_lamq_linear_methods()
            if self.fmt == "rtr3":
                return rtr3_cls(self)
            if self.fmt == "nvfp4":
                return nvfp4_cls(self)
            if self.fmt in ("marlin4", "int4", "w4a16"):
                return marlin4_cls(self)
            raise ValueError(f"Unsupported LookAtMyQuant format: {self.fmt!r}")
        return None


def _lm_head_mode() -> str:
    """LAMQ_LMHEAD=int8(默认)/ int4 / int4r / nvfp4 / bf16,见 vllm_lamq/dsl/lm_head.py。"""
    m = os.environ.get("LAMQ_LMHEAD", "int8").lower()
    return m if m in ("int8", "int4", "int4r", "nvfp4") else "bf16"


_LMHEAD_CLS = None


def _get_lm_head_method_cls():
    global _LMHEAD_CLS
    if _LMHEAD_CLS is not None:
        return _LMHEAD_CLS
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm_lamq.dsl import lm_head as lmh  # 同时注册 lamq::w8a16_linear / lamq::w4a16_linear

    class LAMQLMHeadMethod(UnquantizedEmbeddingMethod):
        """lm_head(bf16 checkpoint)→ 加载后现场量化(int8 逐行 / int4 g128 / RHT+int4)+ Triton skinny GEMM。

        nsys 实测 decode 每步里 bf16 lm_head 在 5090 占 18%、Thor 占约 27%;
        int8 后单层 5090 快 2.1×、Thor 快 2.1×(4640 → 2171 µs)。
        加载后把 4 个 M 桶的 Triton kernel 先编译好(warmup),服务中不再出现 JIT / autotune 停顿。
        与 embedding 共享权重(tie_word_embeddings)时不量化,退回原实现。
        """

        def __init__(self, mode: str):
            super().__init__()
            self.tied = False
            self.mode = mode

        def tie_weights(self, layer, embed_tokens):
            self.tied = True
            return super().tie_weights(layer, embed_tokens)

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            if self.tied:
                return super().process_weights_after_loading(layer)
            w = layer.weight.data
            dtype = w.dtype
            # 量化后的张量(q / s / signs / inv_gs,视 mode 而定)挂成 lamq_* 参数,apply 时按名字取
            t = lmh.quantize(w, self.mode)
            for k, v in t.items():
                setattr(layer, f"lamq_{k}", torch.nn.Parameter(v, requires_grad=False))
            self.keys = tuple(t)
            # 释放 bf16 原权重(7B 是 1.09 GB);保留一个 0 行的占位,形状元数据不变
            layer.weight = torch.nn.Parameter(w.new_empty((0, w.shape[1])), requires_grad=False)
            del w, t
            torch.cuda.empty_cache()
            lmh.warmup({k: getattr(layer, f"lamq_{k}") for k in self.keys}, self.mode, dtype)

        def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
            if self.tied:
                return super().apply(layer, x, bias)
            out = lmh.apply(x, {k: getattr(layer, f"lamq_{k}") for k in self.keys}, self.mode)
            if bias is not None:
                out = out + bias
            return out

    _LMHEAD_CLS = LAMQLMHeadMethod
    return _LMHEAD_CLS


_EMBED_CLS = None


def _get_embed_method_cls():
    """LAMQ_EMBED=int8(可选,阶段 3 内存规划):embedding 表加载后量化成 int8 逐行。

    7B 的 embed_tokens 是 152064×3584 bf16 = 1.09 GB,每步只按 token id 取 M 行;int8 后省 0.55 GB 显存,
    vLLM 会把它算进 KV cache(5090 上约多 9.5k 个 token 的 KV)。取行 + 反量化写成普通 torch 运算,
    它在 torch.compile 的图里,Inductor 自动融成一个 gather kernel。
    模型把 lm_head 绑到 embedding 上(tie_word_embeddings)时,本模块也会被当作 lm_head 调 apply(),
    所以 apply() 同样用 int8 权重(Triton W8A16)。
    """
    global _EMBED_CLS
    if _EMBED_CLS is not None:
        return _EMBED_CLS
    import torch.nn.functional as F
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm_lamq.dsl.w8a16 import quantize_int8_per_row  # 同时注册 lamq::w8a16_linear

    class LAMQInt8EmbeddingMethod(UnquantizedEmbeddingMethod):
        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            w = layer.weight.data
            q, s = quantize_int8_per_row(w)
            layer.lamq_eq = torch.nn.Parameter(q, requires_grad=False)
            layer.lamq_es = torch.nn.Parameter(s, requires_grad=False)
            layer.lamq_dtype = w.dtype
            layer.weight = torch.nn.Parameter(w.new_empty((0, w.shape[1])), requires_grad=False)
            del w
            torch.cuda.empty_cache()

        def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
            rows = F.embedding(input_, layer.lamq_eq).float() * layer.lamq_es[input_].unsqueeze(-1)
            return rows.to(layer.lamq_dtype)

        def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
            out = torch.ops.lamq.w8a16_linear(x, layer.lamq_eq, layer.lamq_es)
            return out + bias if bias is not None else out

    _EMBED_CLS = LAMQInt8EmbeddingMethod
    return _EMBED_CLS


def __getattr__(name: str):
    if name == "LAMQLinearMethod":
        return _get_lamq_linear_methods()[0]
    if name == "LAMQRTR3LinearMethod":
        return _get_lamq_linear_methods()[1]
    if name == "LAMQNVFP4LinearMethod":
        return _get_lamq_linear_methods()[2]
    raise AttributeError(name)


def register():
    if "lookatmyquant" not in QUANTIZATION_METHODS:
        register_quantization_config("lookatmyquant")(LookAtMyQuantConfig)
    qm_lit = getattr(qmod, "QuantizationMethods", None)
    args = typing.get_args(qm_lit) if qm_lit is not None else ()
    if args and "lookatmyquant" not in args:
        try:
            qmod.QuantizationMethods = typing.Literal[(*args, "lookatmyquant")]
        except Exception:
            pass


register()
