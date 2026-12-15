from __future__ import annotations
import argparse, copy, inspect, json, time
from pathlib import Path
import torch
from datasets import load_dataset
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
import vllm_lamq  # noqa: F401
from vllm_lamq.rtr3_codec import fit_rtr3_lut, quantize_rot_rtr3


class _Stop(Exception):
    pass


def make_signs(K: int, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randint(0, 2, (K,), generator=g) * 2 - 1).to(device=device, dtype=torch.float32)


@torch.no_grad()
def build_hinv_psd(H_rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    K = H_rot.shape[0]
    Hf = 0.5 * (H_rot.float() + H_rot.float().t())
    dead = torch.diag(Hf) <= 0
    Hf[dead, dead] = 1.0
    mean_diag = float(torch.diag(Hf).mean().clamp(min=1e-6))
    eye = torch.eye(K, dtype=torch.float32, device=H_rot.device)
    for ratio in (0.01, 0.05, 0.1, 0.5):
        L, info1 = torch.linalg.cholesky_ex(Hf + (ratio * mean_diag) * eye)
        if int(info1) != 0:
            continue
        Hi = torch.cholesky_inverse(L)
        Hi = 0.5 * (Hi + Hi.t())
        U, info2 = torch.linalg.cholesky_ex(Hi, upper=True)
        if int(info2) == 0 and torch.isfinite(U).all():
            return U, dead
    Hd = Hf.cpu().double()
    eye_d = torch.eye(K, dtype=torch.float64)
    for ratio in (0.05, 0.2, 1.0):
        L, info1 = torch.linalg.cholesky_ex(Hd + (ratio * mean_diag) * eye_d)
        if int(info1) != 0:
            continue
        Hi = torch.cholesky_inverse(L)
        Hi = 0.5 * (Hi + Hi.t())
        U, info2 = torch.linalg.cholesky_ex(Hi, upper=True)
        if int(info2) == 0 and torch.isfinite(U).all():
            return U.float().to(H_rot.device), dead
    raise RuntimeError(f"Cholesky failed for K={K}")


@torch.no_grad()
def build_qep_matrix(H_qq: torch.Tensor, H_rq: torch.Tensor, alpha: float = 0.5, lam: float = 0.1) -> torch.Tensor:
    K = H_qq.shape[0]
    Hf = 0.5 * (H_qq.float() + H_qq.float().t())
    D = H_rq.float() - Hf  # (X_r - X_q)^T X_q / n_tok
    eye = torch.eye(K, dtype=torch.float32, device=Hf.device)
    reg = lam * float(torch.diag(Hf).mean().clamp(min=1e-6))
    try:
        sol = torch.linalg.solve(Hf + reg * eye, D.t()).t()
        if not torch.isfinite(sol).all():
            return eye
        return eye + alpha * sol
    except RuntimeError:
        return eye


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


def run_layer(layer, h, a_rest, k_rest):
    out = layer(h, *a_rest, **k_rest)
    return out[0] if isinstance(out, tuple) else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-windows", type=int, default=64)
    ap.add_argument("--calib-len", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--cross-alpha", type=float, default=0.5)
    ap.add_argument("--fmt", choices=["marlin4", "rtr3"], default="marlin4")
    args = ap.parse_args()

    t_all = time.perf_counter()
    dev = torch.device("cuda:0")
    dtype = torch.bfloat16
    print(f"[1/4] Loading {args.model} & WikiText-2 train ({args.calib_windows} x {args.calib_len}) ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    load_kw = (
        {"dtype": dtype}
        if "dtype" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
        else {"torch_dtype": dtype}
    )
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="cpu", **load_kw).eval()

    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    starts = torch.randint(0, len(ids) - args.calib_len - 1, (args.calib_windows,), generator=torch.Generator().manual_seed(0))
    calib = torch.stack([ids[s : s + args.calib_len] for s in starts])
    chunks = [calib[i : i + args.chunk] for i in range(0, len(calib), args.chunk)]

    print("[2/4] Capturing layer-0 inputs & rotary metadata ...")
    model.to(dev)
    hq, layer_a, layer_kw = [], None, None
    cap = {}

    def grab_l0(m, a, kw):
        cap["h"] = (a[0] if a else kw["hidden_states"]).detach().cpu().clone()
        if "a" not in cap:
            cap["a"] = tuple(v.detach().clone() if torch.is_tensor(v) else v for v in a[1:])
            cap["kw"] = {
                k: (tuple(t.detach().clone() for t in v) if isinstance(v, tuple) else (v.detach().clone() if torch.is_tensor(v) else v))
                for k, v in kw.items() if k != "hidden_states"
            }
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
    model.to("cpu")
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
                    H_qq += xq_f.t() @ xq_f
                    H_rq += xr_f.t() @ xq_f
                    n_tok += xq_f.shape[0]

            H_qq /= n_tok
            H_rq /= n_tok
            hinv_pack = build_hinv_psd(H_qq)
            M_qep = build_qep_matrix(H_qq, H_rq, alpha=args.cross_alpha, lam=0.1) if args.cross_alpha > 0 else None

            with torch.no_grad():
                for sn, mod in valid:
                    full_name = f"model.layers.{li}.{sn}"
                    W_bf = mod.weight.data.to(dtype).contiguous()
                    W_rot_bf = torch.empty_like(W_bf)
                    torch.ops.lamq.rht128(W_bf, signs, W_rot_bf)
                    W_target = W_rot_bf.float() @ M_qep if M_qep is not None else W_rot_bf.float()

                    if args.fmt == "marlin4":
                        q_pack2, scales, w_rot_q = quantize_rot_ldlq(W_target, hinv_pack, dtype)
                        out_tensors[f"{full_name}.qweight"] = q_pack2.cpu().contiguous()
                        out_tensors[f"{full_name}.scales"] = scales.cpu().contiguous()
                        out_tensors[f"{full_name}.rht_signs"] = signs.cpu().contiguous()
                    else:
                        codes_i32, scales_f16, w_rot_q = quantize_rot_rtr3(W_target, hinv_pack, lut_f16, width=16, look=8)
                        out_tensors[f"{full_name}.qweight"] = codes_i32.cpu().contiguous()
                        out_tensors[f"{full_name}.scales"] = scales_f16.cpu().contiguous()
                        out_tensors[f"{full_name}.rht_signs"] = signs.cpu().contiguous()
                        out_tensors[f"{full_name}.rtr3_lut"] = lut_f16.cpu().contiguous()
                    quantized_names.add(full_name)

                    # 写回反量化权重，让后续子层与下一层看到真实量化激活流
                    w_rec = torch.empty_like(w_rot_q)
                    torch.ops.lamq.rht128(w_rot_q, ones, w_rec)
                    mod.weight.data.copy_((w_rec.float() * signs).to(dtype))

            del H_qq, H_rq, hinv_pack, M_qep

        with torch.no_grad():
            for c in range(len(chunks)):
                hq[c] = run_layer(L_q, hq[c].to(dev), layer_a, layer_kw).cpu()
                hr[c] = run_layer(L_ref, hr[c].to(dev), layer_a, layer_kw).cpu()

        layer.to("cpu")
        del L_ref
        torch.cuda.empty_cache()
        if (li + 1) % 7 == 0 or li == len(model.model.layers) - 1:
            print(f"  -> layer {li + 1}/{len(model.model.layers)} done ({time.perf_counter() - t_l:.1f}s/layer)", flush=True)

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
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2))
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        gen_cfg.save_pretrained(str(out_dir))
    size_gb = (out_dir / "model.safetensors").stat().st_size / 1e9
    print(f"[DONE] Saved {out_dir}/model.safetensors ({size_gb:.2f} GB) in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
