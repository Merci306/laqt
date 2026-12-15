import torch
from . import _C

RTR3_GEMV_MAX_M = 8
RTR3_DEQUANT_MAX_ELEMS = 33_554_432  # 64 MB BF16/FP16 workspace cap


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
    if N * K <= RTR3_DEQUANT_MAX_ELEMS:
        w_deq = torch.empty((N, K), device=x.device, dtype=x.dtype)
        _C.rtr3_dequant_forward(codes, scales, lut, w_deq)
        torch.mm(x, w_deq.t(), out=out)
    else:
        chunk_n = max(64, (RTR3_DEQUANT_MAX_ELEMS // K // 64) * 64)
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
    if x.shape[0] <= RTR3_GEMV_MAX_M:
        _C.rtr3_gemv_forward(x, codes, scales, lut, out)
    else:
        rtr3_matmul(x, codes, scales, lut, out)


@rtr3_linear.register_fake
def _(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, out: torch.Tensor) -> None:
    return None
