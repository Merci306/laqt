"""WikiText-2 PPL / KL / Top-1 评测(rtr3 与 nvfp4 通用),对照 BF16 教师模型。

  python eval_ppl_kl.py --qdir ~/laqt/qwen25-7b-nvfp4 [--ref Qwen/Qwen2.5-7B-Instruct] [--nvfp4-mode w4a4|w4a16]

nvfp4 有两种算法,和 vLLM 插件里的两条分支一一对应:
  w4a4  : RHT + 激活 NVFP4 量化 + cutlass FP4 GEMM(prefill / M 大于拐点时)
  w4a16 : 激活保持 bf16,权重 e2m1×E4M3 反量化(在 bf16 里精确)后做 GEMM,
          输出再乘 1/weight_global_scale —— 与 decode GEMV(M 小于等于拐点时)数值等价。
"""
import argparse
import gc
import inspect
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import vllm_lamq  # noqa: F401

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


class RTR3Linear(nn.Module):
    def __init__(self, t, bias):
        super().__init__()
        self.register_buffer("qweight", t["qweight"].contiguous())
        self.register_buffer("scales", t["scales"].half().contiguous())
        self.register_buffer("rht_signs", t["rht_signs"].float().contiguous())
        self.register_buffer("lut", t["rtr3_lut"].half().contiguous())
        self.bias = bias
        self.N, self.K = int(t["qweight"].shape[0]), int(t["rht_signs"].shape[0])

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, self.K).contiguous()
        xr = torch.empty_like(x2)
        torch.ops.lamq.rht128(x2, self.rht_signs, xr)
        out = torch.empty((x2.shape[0], self.N), device=x.device, dtype=x.dtype)
        torch.ops.lamq.rtr3_linear(xr, self.qweight, self.scales, self.lut, out)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*shp[:-1], self.N)


class NVFP4Linear(nn.Module):
    def __init__(self, t, bias, mode):
        super().__init__()
        q = t["qweight"].contiguous()
        N, K = q.shape[0], q.shape[1] * 2
        self.N, self.K, self.mode = N, K, mode
        self.register_buffer("rht_signs", t["rht_signs"].float().contiguous())
        b_gs = t["weight_global_scale"].float().reshape(1)
        a_gs = t["input_global_scale"].float().reshape(1)
        self.register_buffer("a_gs", a_gs)
        self.register_buffer("alpha", 1.0 / (a_gs * b_gs))
        self.register_buffer("w_inv_gs", 1.0 / b_gs)
        sf_lin = t["scales"].contiguous()  # [N, K/16] E4M3(线性布局,打包脚本的存储格式)
        self.bias = bias
        if mode == "w4a16":
            # 反量化放到 forward 里现算,不常驻 bf16 权重(否则 7B 和教师模型一起放不进 32 GB)
            self.register_buffer("qweight", q)
            self.register_buffer("sf_lin", sf_lin.view(torch.float8_e4m3fn).to(torch.bfloat16))
            self.register_buffer("lut", torch.tensor(E2M1, dtype=torch.bfloat16))
        else:
            N_pad = (N + 127) // 128 * 128
            s = torch.zeros((N_pad, K // 16), dtype=torch.uint8)
            s[:N] = sf_lin.view(torch.uint8)
            s_swz = s.reshape(N_pad // 128, 4, 32, K // 64, 4).permute(0, 3, 2, 1, 4).reshape(N_pad, K // 16)
            self.register_buffer("qweight", q)
            self.register_buffer("scales", s_swz.contiguous().view(torch.float8_e4m3fn))

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, self.K).contiguous()
        if self.mode == "w4a16":
            xr = torch.empty_like(x2)
            torch.ops.lamq.rht128(x2, self.rht_signs, xr)
            q = self.qweight
            vals = torch.stack((self.lut[(q & 0xF).long()], self.lut[(q >> 4).long()]), -1).reshape(self.N, self.K)
            w_es = vals * self.sf_lin.repeat_interleave(16, dim=1)  # e2m1×E4M3 最多 6 个有效位,bf16 精确
            out = (xr @ w_es.t()).float().mul_(self.w_inv_gs).to(x.dtype)
            del vals, w_es
        else:
            from vllm import _custom_ops as vops
            M = x2.shape[0]
            M_pad = (M + 127) // 128 * 128
            a = torch.empty((M, self.K // 2), device=x.device, dtype=torch.uint8)
            a_sf = torch.empty((M_pad, self.K // 16), device=x.device, dtype=torch.float8_e4m3fn)
            torch.ops.lamq.rht128_nvfp4_quant(x2, self.rht_signs, self.a_gs, a, a_sf)
            out = vops.cutlass_scaled_fp4_mm(a, self.qweight, a_sf, self.scales, self.alpha, x.dtype)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*shp[:-1], self.N)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qdir", required=True)
    ap.add_argument("--ref", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--max-windows", type=int, default=0, help="0 = 全部测试集")
    ap.add_argument("--nvfp4-mode", default="w4a4", choices=["w4a4", "w4a16"])
    ap.add_argument("--lm-head", default="bf16", choices=["bf16", "int8", "int4", "int4r", "nvfp4"],
                    help="int8 = 与插件默认一致:lm_head 加载后量化成 int8 逐行,走 Triton W8A16;"
                         "int4 / int4r = int4 g128(r:先做 RHT),走 Triton W4A16")
    ap.add_argument("--embed", default="bf16", choices=["bf16", "int8"],
                    help="int8 = 与插件 LAMQ_EMBED=int8 一致:embedding 表 int8 逐行")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda:0")

    qcfg = json.loads((Path(args.qdir) / "config.json").read_text())["quantization_config"]
    fmt = qcfg["format"]
    tag = f"{fmt}-{args.nvfp4_mode}" if fmt == "nvfp4" else fmt
    print(f"=== {args.qdir} | fmt={tag} | ref={args.ref} ===")

    tok = AutoTokenizer.from_pretrained(args.ref)
    sig = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    kw = {"dtype": torch.bfloat16} if "dtype" in sig else {"torch_dtype": torch.bfloat16}
    model_ref = AutoModelForCausalLM.from_pretrained(args.ref, **kw).to(dev).eval()

    cfg = AutoConfig.from_pretrained(args.qdir)
    sd = load_file(f"{args.qdir}/model.safetensors", device="cpu")
    prefixes = sorted({k[: -len(".qweight")] for k in sd if k.endswith(".qweight")})
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    model_q = AutoModelForCausalLM.from_config(cfg)
    torch.set_default_dtype(prev)
    suffixes = ("qweight", "scales", "rht_signs", "rtr3_lut", "input_global_scale", "weight_global_scale")
    for p in prefixes:
        t = {s: sd.pop(f"{p}.{s}") for s in suffixes if f"{p}.{s}" in sd}
        b = sd.pop(f"{p}.bias", None)
        b = b.to(torch.bfloat16).to(dev) if b is not None else None
        parent, _, attr = p.rpartition(".")
        mod = RTR3Linear(t, b) if fmt == "rtr3" else NVFP4Linear(t, b, args.nvfp4_mode)
        setattr(model_q.get_submodule(parent), attr, mod)
    missing, unexpected = model_q.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not any(k.startswith(p + ".") for p in prefixes)]
    if getattr(cfg, "tie_word_embeddings", False) and "lm_head.weight" in bad:
        model_q.tie_weights()
        bad.remove("lm_head.weight")
    assert not bad and not unexpected, f"state mismatch: missing={bad} unexpected={unexpected}"
    del sd
    gc.collect()
    model_q = model_q.to(dev).eval()
    if args.lm_head != "bf16":
        from vllm_lamq.dsl import lm_head as lmh

        class QHead(nn.Module):
            """与插件同一套实现(vllm_lamq/dsl/lm_head.py)。"""

            def __init__(self, w, mode):
                super().__init__()
                self.mode = mode
                self.t = lmh.quantize(w, mode)

            def forward(self, h):
                shp = h.shape
                y = lmh.apply(h.reshape(-1, shp[-1]).contiguous(), self.t, self.mode)
                return y.reshape(*shp[:-1], -1)

        model_q.lm_head = QHead(model_q.lm_head.weight.data, args.lm_head)
        tag += f"+{args.lm_head}head"
        torch.cuda.empty_cache()
    if args.embed == "int8":
        from vllm_lamq.dsl.w8a16 import quantize_int8_per_row

        class Int8Embedding(nn.Module):
            """与插件 LAMQ_EMBED=int8 同一套实现。"""

            def __init__(self, w):
                super().__init__()
                q, s = quantize_int8_per_row(w)
                self.register_buffer("q", q)
                self.register_buffer("s", s)
                self.dtype = w.dtype

            def forward(self, ids):
                return (nn.functional.embedding(ids, self.q).float() * self.s[ids].unsqueeze(-1)).to(self.dtype)

        emb = model_q.get_input_embeddings()
        model_q.set_input_embeddings(Int8Embedding(emb.weight.data))
        tag += "+int8embed"
        torch.cuda.empty_cache()
    print(f"{len(prefixes)} quantized linears | VRAM {torch.cuda.memory_allocated(dev) / 1e9:.2f} GB")

    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    n_win = len(ids) // args.seq_len
    if args.max_windows:
        n_win = min(n_win, args.max_windows)
    t0 = time.perf_counter()
    nll_r = nll_q = kl = 0.0
    top1 = n = 0
    for w in range(n_win):
        inp = ids[w * args.seq_len: (w + 1) * args.seq_len].unsqueeze(0).to(dev)
        lr = model_ref(inp, use_cache=False).logits[0, :-1]
        lq = model_q(inp, use_cache=False).logits[0, :-1]
        tgt = inp[0, 1:]
        for s0 in range(0, lr.shape[0], 256):
            s1 = min(s0 + 256, lr.shape[0])
            pr = F.log_softmax(lr[s0:s1].float(), -1)
            pq = F.log_softmax(lq[s0:s1].float(), -1)
            nll_r += F.nll_loss(pr, tgt[s0:s1], reduction="sum").item()
            nll_q += F.nll_loss(pq, tgt[s0:s1], reduction="sum").item()
            kl += (pr.exp() * (pr - pq)).sum().item()
            top1 += (pr.argmax(-1) == pq.argmax(-1)).sum().item()
            n += s1 - s0
    res = {"fmt": tag, "ppl_ref": math.exp(nll_r / n), "ppl_q": math.exp(nll_q / n),
           "kl": kl / n, "top1": top1 / n, "tokens": n}
    print(f"BF16 PPL {res['ppl_ref']:.4f} | {tag} PPL {res['ppl_q']:.4f} "
          f"(+{res['ppl_q'] - res['ppl_ref']:.4f}) | KL {res['kl']:.5f} | top-1 {res['top1'] * 100:.2f}% "
          f"| {n:,d} tokens, {time.perf_counter() - t0:.0f}s")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
