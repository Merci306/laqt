import os
import torch
from . import _C

_ENV_MAX_M = os.environ.get("LAMQ_RTR3_GEMV_MAX_M")
_MAX_M_CACHE: dict[int, int] = {}


def _get_rtr3_gemv_max_m(device: torch.device) -> int:
    if _ENV_MAX_M is not None:
        return int(_ENV_MAX_M)
    idx = device.index or 0
    if idx not in _MAX_M_CACHE:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        _MAX_M_CACHE[idx] = 16 if sms > 96 else 8
    return _MAX_M_CACHE[idx]
_DEQUANT_CAP_CACHE: dict[int, int] = {}


def _get_dequant_max_elems(device: torch.device) -> int:
    idx = device.index or 0
    if idx not in _DEQUANT_CAP_CACHE:
        total_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        _DEQUANT_CAP_CACHE[idx] = 67_108_864 if total_gb >= 20.0 else 33_554_432
    return _DEQUANT_CAP_CACHE[idx]


@torch.library.custom_op("lamq::rht128", mutates_args=("out",))
def rht128(x: torch.Tensor, signs: torch.Tensor, out: torch.Tensor) -> None:
    _C.rht128_forward(x, signs, out)


@rht128.register_fake
def _(x: torch.Tensor, signs: torch.Tensor, out: torch.Tensor) -> None:
    return None


@torch.library.custom_op("lamq::rtr3_gemv", mutates_args=("out",))
def rtr3_gemv(
    x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, out: torch.Tensor
) -> None:
    _C.rtr3_gemv_forward(x, codes, scales, lut, out)


@rtr3_gemv.register_fake
def _(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, out: torch.Tensor) -> None:
    return None


@torch.library.custom_op("lamq::rtr3_dequant", mutates_args=("w_out",))
def rtr3_dequant(codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, w_out: torch.Tensor) -> None:
    _C.rtr3_dequant_forward(codes, scales, lut, w_out)


@rtr3_dequant.register_fake
def _(codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, w_out: torch.Tensor) -> None:
    return None


@torch.library.custom_op("lamq::rtr3_matmul", mutates_args=("out",))
def rtr3_matmul(
    x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, out: torch.Tensor
) -> None:
    N = codes.shape[0]
    K = x.shape[1]
    if x.shape[0] == 0 or N == 0:
        return
    max_elems = _get_dequant_max_elems(x.device)
    if N * K <= max_elems:
        w_deq = torch.empty((N, K), device=x.device, dtype=x.dtype)
        _C.rtr3_dequant_forward(codes, scales, lut, w_deq)
        torch.mm(x, w_deq.t(), out=out)
    else:
        chunk_n = max(64, (max_elems // K // 64) * 64)
        w_buf = torch.empty((chunk_n, K), device=x.device, dtype=x.dtype)
        for n0 in range(0, N, chunk_n):
            n1 = min(n0 + chunk_n, N)
            w_view = w_buf[: n1 - n0]
            _C.rtr3_dequant_forward(codes[n0:n1], scales[n0:n1], lut, w_view)
            torch.mm(x, w_view.t(), out=out[:, n0:n1])


@rtr3_matmul.register_fake
def _(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, out: torch.Tensor) -> None:
    return None


@torch.library.custom_op("lamq::rtr3_linear", mutates_args=("out",))
def rtr3_linear(
    x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, out: torch.Tensor
) -> None:
    if x.shape[0] <= _get_rtr3_gemv_max_m(x.device):
        _C.rtr3_gemv_forward(x, codes, scales, lut, out)
    else:
        rtr3_matmul(x, codes, scales, lut, out)


@rtr3_linear.register_fake
def _(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, out: torch.Tensor) -> None:
    return None


@torch.library.custom_op("lamq::rht128_nvfp4_quant", mutates_args=("out_fp4", "out_sf"))
def rht128_nvfp4_quant(
    x: torch.Tensor,
    signs: torch.Tensor,
    global_scale: torch.Tensor,
    out_fp4: torch.Tensor,
    out_sf: torch.Tensor,
) -> None:
    _C.rht128_nvfp4_quant_forward(x, signs, global_scale, out_fp4, out_sf)


@rht128_nvfp4_quant.register_fake
def _(
    x: torch.Tensor,
    signs: torch.Tensor,
    global_scale: torch.Tensor,
    out_fp4: torch.Tensor,
    out_sf: torch.Tensor,
) -> None:
    return None
