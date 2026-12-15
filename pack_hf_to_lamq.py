from __future__ import annotations
import argparse, copy, gc, importlib.util, inspect, json, time
from pathlib import Path
import torch
from datasets import load_dataset
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
import vllm_lamq  # noqa: F401
from vllm_lamq.rtr3_codec import fit_rtr3_lut, quantize_rot_rtr3


class _Stop(Exception):
    pass


def _clone_obj(v):
    if torch.is_tensor(v):
        return v.detach().clone()
    if isinstance(v, tuple):
        return tuple(_clone_obj(t) for t in v)
    if isinstance(v, list):
        return [_clone_obj(t) for t in v]
    if isinstance(v, dict):
        return {k: _clone_obj(val) for k, val in v.items()}
    return v


def make_signs(K: int, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randint(0, 2, (K,), generator=g) * 2 - 1).to(device=device, dtype=torch.float32)


@torch.no_grad()
def compute_qep_sol(H_sym: torch.Tensor, H_rq: torch.Tensor, lam: float = 0.1) -> torch.Tensor | None:
    H_rq.sub_(H_sym)
    A = H_sym.clone()
    reg = lam * float(A.diagonal().mean().clamp(min=1e-6))
    A.diagonal().add_(reg)
    L, info = torch.linalg.cholesky_ex(A)
    del A
    if int(info) != 0:
        del L
        return None
    sol = torch.cholesky_solve(H_rq.t(), L).t()
    del L
    if not torch.isfinite(sol).all():
        del sol
        return None
    return sol


@torch.no_grad()
def build_hinv_psd(H_sym: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    K = H_sym.shape[0]
    dead = H_sym.diagonal() <= 0
    if dead.any():
        H_sym[dead, dead] = 1.0
    mean_diag = float(H_sym.diagonal().mean().clamp(min=1e-6))
    for ratio in (0.01, 0.05, 0.1, 0.5):
        A = H_sym.clone()
        A.diagonal().add_(ratio * mean_diag)
        L, info1 = torch.linalg.cholesky_ex(A)
        del A
        if int(info1) != 0:
            del L
            continue
        Hi = torch.cholesky_inverse(L)
        del L
        Hi_sym = 0.5 * (Hi + Hi.t())
        del Hi
        U, info2 = torch.linalg.cholesky_ex(Hi_sym, upper=True)
        del Hi_sym
        if int(info2) == 0 and torch.isfinite(U).all():
            return U, dead
        del U

    Hd = H_sym.cpu().double()
    for ratio in (0.05, 0.2, 1.0):
        A = Hd.clone()
        A.diagonal().add_(ratio * mean_diag)
        L, info1 = torch.linalg.cholesky_ex(A)
        del A
        if int(info1) != 0:
            continue
        Hi = torch.cholesky_inverse(L)
        del L
        Hi = 0.5 * (Hi + Hi.t())
        U, info2 = torch.linalg.cholesky_ex(Hi, upper=True)
        if int(info2) == 0 and torch.isfinite(U).all():
            return U.float().to(H_sym.device), dead
    raise RuntimeError(f"Cholesky failed for K={K}")


@torch.no_grad()
def quantize_rot_ldlq(
    W_rot: torch.Tensor,
    hinv_pack: tuple[torch.Tensor, torch.Tensor],
    store_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, K = W_rot.shape
    Hinv, dead = hinv_pack
    W_work = W_rot.float().contiguous()
    W_work[:, dead] = 0.0
    q_u8 = torch.empty((N, K), dtype=torch.uint8, device=W_rot.device)
    scales = torch.empty((N, K // 128), dtype=store_dtype, device=W_rot.device)
    err_blk = torch.empty((N, 128), dtype=torch.float32, device=W_rot.device)
    for i1 in range(0, K, 128):
        i2 = i1 + 128
        hinv_blk = Hinv[i1:i2, i1:i2].contiguous()
        vllm_lamq._C.ldlq_block128_forward(W_work, hinv_blk, q_u8, scales, err_blk, i1)
        if i2 < K:
            W_work[:, i2:] -= err_blk @ Hinv[i1:i2, i2:]
    q_pack2 = (q_u8[:, 0::2] & 0xF) | ((q_u8[:, 1::2] & 0xF) << 4)
    w_rot_q = ((q_u8.float() - 8.0) * scales.float().repeat_interleave(128, dim=1)).to(store_dtype).contiguous()
    return q_pack2, scales, w_rot_q



_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


@torch.no_grad()
def quantize_rot_nvfp4(
    W_rot: torch.Tensor,
    b_gs: torch.Tensor,
    store_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from vllm import _custom_ops as vops

    N, K = W_rot.shape
    w_in = W_rot.to(store_dtype).contiguous()
    w_fp4, w_sf_swz = vops.scaled_fp4_quant(w_in, b_gs)
    N_pad = w_sf_swz.shape[0]
    w_sf_lin = (
        w_sf_swz.view(torch.uint8)
        .reshape(N_pad // 128, K // 64, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(N_pad, K // 16)[:N]
        .contiguous()
    )
    lut = _E2M1_LUT.to(W_rot.device)
    lo = lut[(w_fp4 & 0x0F).to(torch.int64)]
    hi = lut[((w_fp4 >> 4) & 0x0F).to(torch.int64)]
    w_vals = torch.stack((lo, hi), dim=-1).reshape(N, K)
    sf_f32 = w_sf_lin.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)
    w_rot_q = (w_vals * (sf_f32 / b_gs)).to(store_dtype).contiguous()
    del w_in, w_sf_swz, lo, hi, w_vals, sf_f32
    return w_fp4, w_sf_lin, w_rot_q


@torch.no_grad()
def quantize_rot_nvfp4_ldlq(
    W_rot: torch.Tensor,
    hinv_pack: tuple[torch.Tensor, torch.Tensor],
    b_gs: torch.Tensor,
    store_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """NVFP4 + LDLQ(GPTQ 式误差回传)。输出格式与 quantize_rot_nvfp4 完全相同。"""
    N, K = W_rot.shape
    Hinv, dead = hinv_pack
    W_work = W_rot.float().contiguous()
    W_work[:, dead] = 0.0
    q_u8 = torch.empty((N, K), dtype=torch.uint8, device=W_rot.device)
    sf_u8 = torch.empty((N, K // 16), dtype=torch.uint8, device=W_rot.device)
    err_blk = torch.empty((N, 128), dtype=torch.float32, device=W_rot.device)
    gs = b_gs.float().contiguous()
    for i1 in range(0, K, 128):
        i2 = i1 + 128
        hinv_blk = Hinv[i1:i2, i1:i2].contiguous()
        vllm_lamq._C.nvfp4_ldlq_block128_forward(W_work, hinv_blk, q_u8, sf_u8, err_blk, gs, i1)
        if i2 < K:
            W_work[:, i2:] -= err_blk @ Hinv[i1:i2, i2:]
    del W_work, err_blk
    w_fp4 = ((q_u8[:, 0::2] & 0xF) | ((q_u8[:, 1::2] & 0xF) << 4)).contiguous()
    lut = _E2M1_LUT.to(W_rot.device)
    sf_f32 = sf_u8.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)
    w_rot_q = (lut[q_u8.long()] * (sf_f32 / gs)).to(store_dtype).contiguous()
    del q_u8, sf_f32
    return w_fp4, sf_u8, w_rot_q


def run_layer(layer, h, a_rest, k_rest):
    out = layer(h, *a_rest, **k_rest)
    return out[0] if isinstance(out, tuple) else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-windows", type=int, default=64)
    ap.add_argument("--calib-len", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--cross-alpha", type=float, default=0.5)
    ap.add_argument("--fmt", choices=["marlin4", "rtr3", "nvfp4"], default="rtr3")
    ap.add_argument("--nvfp4-algo", choices=["ldlq", "rtn"], default="ldlq",
                    help="nvfp4 权重量化:ldlq = Hessian 误差回传(默认);rtn = 逐块就近取整")
    args = ap.parse_args()

    t_all = time.perf_counter()
    dev = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.cuda.set_device(dev)
    _ = torch.empty(1, device=dev)
    torch.cuda.reset_peak_memory_stats(dev)

    print(f"[1/4] Loading {args.model} (CPU) & WikiText-2 train ({args.calib_windows} x {args.calib_len}) ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    sig_params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    load_kw = {"dtype": dtype} if "dtype" in sig_params else {"torch_dtype": dtype}
    if importlib.util.find_spec("accelerate") is not None:
        load_kw["low_cpu_mem_usage"] = True
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw).eval()

    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    starts = torch.randint(0, len(ids) - args.calib_len - 1, (args.calib_windows,), generator=torch.Generator().manual_seed(0))
    calib = torch.stack([ids[s : s + args.calib_len] for s in starts])
    chunks = [calib[i : i + args.chunk] for i in range(0, len(calib), args.chunk)]

    print("[2/4] Capturing layer-0 inputs (partial GPU placement) ...")
    model.model.embed_tokens.to(dev)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to(dev)
    model.model.layers[0].to(dev)

    hq, cap = [], {}

    def grab_l0(m, a, kw):
        cap["h"] = (a[0] if a else kw["hidden_states"]).detach().cpu().clone()
        if "a" not in cap:
            cap["a"] = _clone_obj(a[1:])
            cap["kw"] = {k: _clone_obj(v) for k, v in kw.items() if k != "hidden_states"}
        raise _Stop()

    hk = model.model.layers[0].register_forward_pre_hook(grab_l0, with_kwargs=True)
    with torch.no_grad():
        for ch in chunks:
            try:
                model(ch.to(dev), use_cache=False)
            except _Stop:
                hq.append(cap["h"])
    hk.remove()
    layer_a, layer_kw = cap["a"], cap["kw"]
    hr = [h.clone() for h in hq]

    model.model.embed_tokens.to("cpu")
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to("cpu")
    model.model.layers[0].to("cpu")
    torch.cuda.empty_cache()

    lut_f16 = fit_rtr3_lut(device=dev) if args.fmt == "rtr3" else None
    print(f"[3/4] True-Sequential + QEP (fmt={args.fmt}, alpha={args.cross_alpha}) across {len(model.model.layers)} layers ...")
    out_tensors: dict[str, torch.Tensor] = {}
    ignored_layers = ["lm_head"]
    quantized_names: set[str] = set()
    ones_cache: dict[int, torch.Tensor] = {}

    stages_spec = [
        (["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], 101),
        (["self_attn.o_proj"], 201),
        (["mlp.gate_proj", "mlp.up_proj"], 301),
        (["mlp.down_proj"], 401),
    ]

    for li, layer in enumerate(model.model.layers):
        t_l = time.perf_counter()
        L_ref = copy.deepcopy(layer).to(dev).eval()
        L_q = layer.to(dev).eval()

        for subnames, seed_off in stages_spec:
            mods = [(sn, L_q.get_submodule(sn)) for sn in subnames]
            valid = [(sn, m) for sn, m in mods if m.in_features % 128 == 0 and m.out_features % 64 == 0]
            for sn, m in mods:
                if (sn, m) not in valid:
                    ignored_layers.append(f"model.layers.{li}.{sn}")
            if not valid:
                continue

            K = valid[0][1].in_features
            signs = make_signs(K, 1000 * li + seed_off, dev)
            ones = ones_cache.setdefault(K, torch.ones((K,), device=dev, dtype=torch.float32))
            rep_sn, rep_mod = valid[0]
            ref_mod = L_ref.get_submodule(rep_sn)

            H_qq = torch.zeros((K, K), dtype=torch.float32, device=dev)
            H_rq = torch.zeros((K, K), dtype=torch.float32, device=dev)
            n_tok = 0
            act_amax = 0.0

            with torch.no_grad():
                for c in range(len(chunks)):
                    grab = {}
                    def make_cap(tag):
                        def fn(m, a):
                            grab[tag] = a[0].detach().reshape(-1, K).to(dtype).contiguous()
                            raise _Stop()
                        return fn

                    h1 = rep_mod.register_forward_pre_hook(make_cap("q"))
                    try:
                        run_layer(L_q, hq[c].to(dev), layer_a, layer_kw)
                    except _Stop:
                        pass
                    h1.remove()

                    h2 = ref_mod.register_forward_pre_hook(make_cap("r"))
                    try:
                        run_layer(L_ref, hr[c].to(dev), layer_a, layer_kw)
                    except _Stop:
                        pass
                    h2.remove()

                    xq_rot = torch.empty_like(grab["q"])
                    xr_rot = torch.empty_like(grab["r"])
                    torch.ops.lamq.rht128(grab["q"], signs, xq_rot)
                    torch.ops.lamq.rht128(grab["r"], signs, xr_rot)
                    xq_f, xr_f = xq_rot.float(), xr_rot.float()
                    act_amax = max(act_amax, float(xq_f.abs().max().item()))
                    H_qq.addmm_(xq_f.t(), xq_f)
                    H_rq.addmm_(xr_f.t(), xq_f)
                    n_tok += xq_f.shape[0]
                    del grab, xq_rot, xr_rot, xq_f, xr_f

            H_qq.div_(n_tok)
            H_rq.div_(n_tok)
            H_sym = 0.5 * (H_qq + H_qq.t())
            del H_qq

            sol = compute_qep_sol(H_sym, H_rq, lam=0.1) if args.cross_alpha > 0 else None
            del H_rq

            W_targets: dict[str, torch.Tensor] = {}
            with torch.no_grad():
                for sn, mod in valid:
                    W_bf = mod.weight.data.to(dtype).contiguous()
                    W_rot_bf = torch.empty_like(W_bf)
                    torch.ops.lamq.rht128(W_bf, signs, W_rot_bf)
                    W_f = W_rot_bf.float()
                    W_targets[sn] = (W_f + args.cross_alpha * (W_f @ sol)) if sol is not None else W_f
                    del W_bf, W_rot_bf
            del sol
            torch.cuda.empty_cache()

            need_hinv = not (args.fmt == "nvfp4" and args.nvfp4_algo == "rtn")
            hinv_pack = build_hinv_psd(H_sym) if need_hinv else None
            del H_sym
            torch.cuda.empty_cache()

            if args.fmt == "nvfp4":
                w_amax = max(float(wt.abs().max().clamp(min=1e-6).item()) for wt in W_targets.values())
                a_gs_t = torch.tensor([0.5 * (448.0 * 6.0) / max(act_amax, 1e-6)], device=dev, dtype=torch.float32)
                b_gs_t = torch.tensor([(448.0 * 6.0) / w_amax], device=dev, dtype=torch.float32)

            with torch.no_grad():
                for sn, mod in valid:
                    full_name = f"model.layers.{li}.{sn}"
                    W_target = W_targets.pop(sn)
                    if args.fmt == "marlin4":
                        q_pack2, scales, w_rot_q = quantize_rot_ldlq(W_target, hinv_pack, dtype)
                        out_tensors[f"{full_name}.qweight"] = q_pack2.cpu().contiguous()
                        out_tensors[f"{full_name}.scales"] = scales.cpu().contiguous()
                        out_tensors[f"{full_name}.rht_signs"] = signs.cpu().contiguous()
                    elif args.fmt == "nvfp4":
                        if args.nvfp4_algo == "ldlq":
                            w_fp4, w_sf_lin, w_rot_q = quantize_rot_nvfp4_ldlq(W_target, hinv_pack, b_gs_t, dtype)
                        else:
                            w_fp4, w_sf_lin, w_rot_q = quantize_rot_nvfp4(W_target, b_gs_t, dtype)
                        out_tensors[f"{full_name}.qweight"] = w_fp4.cpu().contiguous()
                        out_tensors[f"{full_name}.scales"] = w_sf_lin.cpu().contiguous()
                        out_tensors[f"{full_name}.rht_signs"] = signs.cpu().contiguous()
                        out_tensors[f"{full_name}.input_global_scale"] = a_gs_t.cpu().contiguous()
                        out_tensors[f"{full_name}.weight_global_scale"] = b_gs_t.cpu().contiguous()
                    else:
                        codes_i32, scales_f16, w_rot_q = quantize_rot_rtr3(W_target, hinv_pack, lut_f16, width=16, look=8)
                        out_tensors[f"{full_name}.qweight"] = codes_i32.cpu().contiguous()
                        out_tensors[f"{full_name}.scales"] = scales_f16.cpu().contiguous()
                        out_tensors[f"{full_name}.rht_signs"] = signs.cpu().contiguous()
                        out_tensors[f"{full_name}.rtr3_lut"] = lut_f16.cpu().contiguous()
                    quantized_names.add(full_name)

                    w_rec = torch.empty_like(w_rot_q)
                    torch.ops.lamq.rht128(w_rot_q, ones, w_rec)
                    mod.weight.data.copy_((w_rec.float() * signs).to(dtype))
                    del W_target, w_rot_q, w_rec

            del hinv_pack, W_targets, signs
            torch.cuda.empty_cache()

        with torch.no_grad():
            for c in range(len(chunks)):
                hq[c] = run_layer(L_q, hq[c].to(dev), layer_a, layer_kw).cpu()
                hr[c] = run_layer(L_ref, hr[c].to(dev), layer_a, layer_kw).cpu()

        layer.to("cpu")
        for subnames, _ in stages_spec:
            for sn in subnames:
                if f"model.layers.{li}.{sn}" in quantized_names:
                    layer.get_submodule(sn).weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)
        del L_ref
        torch.cuda.empty_cache()
        if (li + 1) % 4 == 0 or li == len(model.model.layers) - 1:
            peak_gb = torch.cuda.max_memory_allocated(dev) / 1e9
            print(
                f"  -> layer {li + 1:2d}/{len(model.model.layers)} done "
                f"({time.perf_counter() - t_l:.1f}s/layer, peak VRAM {peak_gb:.2f} GB)",
                flush=True,
            )

    del hq, hr, layer_a, layer_kw, ones_cache
    gc.collect()
    torch.cuda.empty_cache()

    print("[4/4] Saving checkpoint ...")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    for name, param in model.named_parameters():
        if tied and name == "lm_head.weight":
            continue
        if name.endswith(".weight") and name[:-7] in quantized_names:
            continue
        out_tensors[name] = param.data.detach().cpu().contiguous().clone()

    save_file(out_tensors, str(out_dir / "model.safetensors"))
    tok.save_pretrained(str(out_dir))
    cfg_dict = model.config.to_dict()
    cfg_dict["quantization_config"] = {
        "quant_method": "lookatmyquant",
        "format": args.fmt,
        "group_size": 128,
        "ignored_layers": sorted(set(ignored_layers)),
    }
    if args.fmt == "nvfp4":
        cfg_dict["quantization_config"]["nvfp4_algo"] = args.nvfp4_algo
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2))
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        gen_cfg.save_pretrained(str(out_dir))
    size_gb = (out_dir / "model.safetensors").stat().st_size / 1e9
    print(f"[DONE] Saved {out_dir}/model.safetensors ({size_gb:.2f} GB) in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
