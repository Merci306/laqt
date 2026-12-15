from __future__ import annotations
import math
from pathlib import Path
import torch
from . import _C

DEFAULT_LUT_PATH = Path("~/lamq_vllm_lab/rtr3_lut_L12_k3_ema.pt").expanduser()


@torch.no_grad()
def viterbi_rtr3(
    X: torch.Tensor,
    lut_f32: torch.Tensor,
    start: torch.Tensor | None = None,
    chunk: int = 1024,
) -> torch.Tensor:
    """GPU 批并行 12-bit/3-bit 移位格型 Viterbi 搜索，返回 states [B, T] (int32)。"""
    dev = lut_f32.device
    N, T = X.shape
    if X.is_cuda and 1 <= T <= 32:
        lut_h = lut_f32.to(torch.float16).contiguous()
        st_in = start.to(dev, torch.int32).contiguous() if start is not None else torch.empty(0, dtype=torch.int32, device=dev)
        out_cu = torch.empty((N, T), dtype=torch.int32, device=dev)
        _C.rtr3_viterbi_forward(X.to(dev, torch.float32).contiguous(), lut_h, st_in, out_cu)
        return out_cu
    C_512_8 = lut_f32.view(512, 8)
    out = torch.empty((N, T), dtype=torch.int32, device=X.device)
    nb_range = torch.arange(8, device=dev, dtype=torch.int64)

    for b0 in range(0, N, chunk):
        x = X[b0 : b0 + chunk].to(dev, torch.float32)
        B = x.shape[0]
        if start is None:
            cost = (x[:, :1] - lut_f32[None, :]).square()
        else:
            st0 = start[b0 : b0 + chunk].to(dev, torch.int64)
            first = ((st0[:, None] << 3) | nb_range[None, :]) & 4095
            cost = torch.full((B, 4096), float("inf"), device=dev, dtype=torch.float32)
            cost.scatter_(1, first, (x[:, :1] - lut_f32[first]).square())

        back = torch.empty((T, B, 512), dtype=torch.uint8, device=dev)
        for t in range(1, T):
            best, arg = cost.view(B, 8, 512).min(dim=1)
            back[t] = arg.to(torch.uint8)
            diff = x[:, t : t + 1, None] - C_512_8[None, :, :]
            cost = (best.unsqueeze(2) + diff * diff).view(B, 4096)

        s = cost.argmin(dim=-1)
        path = torch.empty((B, T), dtype=torch.int32, device=dev)
        path[:, -1] = s.to(torch.int32)
        for t in range(T - 1, 0, -1):
            r = s >> 3
            h = back[t].gather(1, r[:, None]).squeeze(1).to(torch.int64)
            s = r + (h << 9)
            path[:, t - 1] = s.to(torch.int32)

        out[b0 : b0 + chunk] = path.to(X.device)
    return out


@torch.no_grad()
def fit_rtr3_lut(
    cache_path: Path | str = DEFAULT_LUT_PATH,
    steps: int = 1024,
    batch_rows: int = 256,
    seq_len: int = 256,
    seed: int = 0,
    device: str | torch.device = "cuda:0",
) -> torch.Tensor:
    """拟合或加载 LookAtMyQuant 同源 4096 项 EMA 单位高斯格型码本 (fp16 [4096])。"""
    p = Path(cache_path)
    if p.exists():
        return torch.load(p, map_location=device, weights_only=True).to(torch.float16).contiguous()

    dev = torch.device(device)
    g_cpu = torch.Generator(device="cpu").manual_seed(seed)
    S = 4096
    v = torch.special.ndtri((torch.randperm(S, generator=g_cpu).double() + 0.5) / S).to(dev)
    g_gpu = torch.Generator(device=dev).manual_seed(seed + 1)

    sums = torch.zeros(S, dtype=torch.float64, device=dev)
    cnt = torch.zeros(S, dtype=torch.float64, device=dev)
    for j in range(steps):
        a = 0.01 + 0.245 * (1.0 + math.cos(math.pi * j / max(steps - 1, 1)))
        X = torch.randn((batch_rows, seq_len), generator=g_gpu, device=dev, dtype=torch.float32)
        st = viterbi_rtr3(X, v.float(), start=None, chunk=batch_rows).reshape(-1).to(torch.int64)
        flat_x = X.reshape(-1).double()
        b_sum = torch.zeros(S, dtype=torch.float64, device=dev).index_add_(0, st, flat_x)
        b_cnt = torch.bincount(st, minlength=S).double()
        sums = (1.0 - a) * sums + a * b_sum
        cnt = (1.0 - a) * cnt + a * b_cnt
        v = torch.where(cnt > 0, sums / cnt.clamp(min=1e-300), v)

    lut_f16 = v.to(torch.float16).contiguous()
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(lut_f16.cpu(), p)
    return lut_f16


@torch.no_grad()
def pack_rtr3_states(states: torch.Tensor) -> torch.Tensor:
    """将起点为 0 的 12-bit 格型路径 states [N, K] 打包为 rtr3 小端 int32[N, 3K/32]。"""
    N, K = states.shape
    if K % 32 != 0:
        raise ValueError(f"rtr3 packing requires K % 32 == 0, got K={K}")
    if not bool((states[:, 0] >> 3 == 0).all() and ((states[:, 1:] >> 3) == (states[:, :-1] & 511)).all()):
        raise RuntimeError("Invalid rtr3 trellis path detected before packing!")
    num_chunks = K // 32
    b_rev = (states & 7).to(torch.int64).view(N, num_chunks, 32).flip(1)
    w = torch.zeros((N, num_chunks, 3), dtype=torch.int64, device=states.device)
    for j in range(32):
        bit = (31 - j) * 3
        wi = bit >> 5
        off = bit & 31
        sym = b_rev[:, :, j]
        w[:, :, wi] |= (sym << off) & 0xFFFFFFFF
        if off + 3 > 32:
            w[:, :, wi + 1] |= sym >> (32 - off)
    w = w & 0xFFFFFFFF
    w_i32 = torch.where(w >= 0x80000000, w - 0x100000000, w).to(torch.int32)
    return w_i32.reshape(N, num_chunks * 3).contiguous()


@torch.no_grad()
def quantize_rot_rtr3(
    W_rot: torch.Tensor,
    hinv_pack: tuple[torch.Tensor, torch.Tensor] | None,
    lut_f16: torch.Tensor,
    width: int = 16,
    look: int = 8,
    chunk: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """对已做输入 RHT-128 旋转的矩阵 W_rot [N, K] 执行 3-bit rtr3 编码（支持 Block-LDLQ）。
    返回: (codes_i32 [N, 3K/32], scales_f16 [N], W_rot_q_bf16 [N, K])。
    """
    dev = W_rot.device
    N, K = W_rot.shape
    lut_f32 = lut_f16.to(dev, torch.float32)
    W_work = W_rot.float().contiguous()
    if hinv_pack is not None:
        Hinv, dead = hinv_pack
        W_work[:, dead] = 0.0
    else:
        Hinv = None

    scales_f16 = W_work.pow(2).mean(dim=1).sqrt().clamp(min=1e-6).to(torch.float16)
    scales_f32 = scales_f16.float()
    inv_s = (1.0 / scales_f32)[:, None]

    states = torch.empty((N, K), dtype=torch.int32, device=dev)
    cur_state = torch.zeros((N,), dtype=torch.int32, device=dev)

    if Hinv is None:
        states = viterbi_rtr3(W_work * inv_s, lut_f32, start=cur_state, chunk=chunk)
        W_rot_q = lut_f32[states.long()] * scales_f32[:, None]
    else:
        W_rot_q = torch.empty((N, K), dtype=torch.float32, device=dev)
        for j1 in range(0, K, width):
            j2 = min(j1 + width, K)
            j_end = min(j2 + look, K)
            w_blk = j2 - j1
            path = torch.empty((N, w_blk), dtype=torch.int32, device=dev)
            _C.rtr3_viterbi_forward((W_work[:, j1:j_end] * inv_s).contiguous(), lut_f16, cur_state, path)
            states[:, j1:j2] = path
            cur_state = path[:, -1].contiguous()
            q_blk = lut_f32[path.long()] * scales_f32[:, None]
            W_rot_q[:, j1:j2] = q_blk
            if j2 < K:
                delta = W_work[:, j1:j2] - q_blk
                U_bb = Hinv[j1:j2, j1:j2]
                err = torch.linalg.solve_triangular(U_bb.t(), delta.t(), upper=False).t()
                W_work[:, j2:] -= err @ Hinv[j1:j2, j2:]

    codes_i32 = pack_rtr3_states(states)
    return codes_i32, scales_f16, W_rot_q.to(torch.bfloat16)
