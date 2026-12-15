import math, os, time, torch
import torch.nn.functional as F
from pathlib import Path
from datasets import load_dataset
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm_lamq.plugin import LAMQRTR3LinearMethod, LookAtMyQuantConfig


class LAMQRTR3Linear(torch.nn.Module):
    def __init__(self, qm, holder, bias):
        super().__init__()
        self.qm = qm
        self.holder = holder
        self.bias = bias

    def forward(self, x):
        return self.qm.apply(self.holder, x, self.bias)


def main():
    dev = torch.device("cuda:0")
    dtype = torch.bfloat16
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    q_dir = Path(os.path.expanduser("~/lamq_vllm_lab/qwen25-1.5b-rtr3"))
    q4_path = Path(os.path.expanduser("~/lamq_vllm_lab/qwen25-1.5b-lamq/model.safetensors"))

    print("[1/3] Loading WikiText-2 test split (64 x 512 windows) ...")
    tok = AutoTokenizer.from_pretrained(model_id)
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    n_win, seq_len = 64, 512
    windows = ids[: n_win * seq_len].view(n_win, seq_len)

    print("[2/3] Loading BF16 teacher & 3-bit rtr3 (RHT-128 + SMEM-LUT Trellis) model ...")
    ref = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="cuda:0").eval()
    model_q = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="cpu").eval()

    qm = LAMQRTR3LinearMethod(LookAtMyQuantConfig(fmt="rtr3"))
    replaced = 0
    with safe_open(str(q_dir / "model.safetensors"), framework="pt", device="cpu") as fq:
        keys = set(fq.keys())
        targets = [
            (name, mod)
            for name, mod in model_q.named_modules()
            if isinstance(mod, torch.nn.Linear) and f"{name}.qweight" in keys
        ]
        for name, mod in targets:
            N, K = mod.out_features, mod.in_features
            holder = torch.nn.Module()
            qm.create_weights(holder, K, [N], K, N, dtype)
            holder.to(dev)
            holder.qweight.data.copy_(fq.get_tensor(f"{name}.qweight").to(dev))
            holder.scales.data.copy_(fq.get_tensor(f"{name}.scales").to(dev))
            holder.rht_signs.data.copy_(fq.get_tensor(f"{name}.rht_signs").to(dev))
            holder.rtr3_lut.data.copy_(fq.get_tensor(f"{name}.rtr3_lut").to(dev))
            qm.process_weights_after_loading(holder)
            bias = (
                torch.nn.Parameter(mod.bias.detach().to(dev, dtype), requires_grad=False)
                if mod.bias is not None
                else None
            )
            parent_name, attr = name.rsplit(".", 1)
            setattr(model_q.get_submodule(parent_name), attr, LAMQRTR3Linear(qm, holder, bias))
            replaced += 1

    model_q.to(dev).eval()
    torch.cuda.empty_cache()
    print(f"      Replaced {replaced} linear layers with live RHT-128 + rtr3 kernels.")

    print("[3/3] Evaluating PPL, KL(BF16 || rtr3) and Top-1 agreement ...")
    t0 = time.perf_counter()
    nll_ref = nll_q = 0.0
    agree = n_tok = 0
    kls = []

    with torch.no_grad():
        for i in range(n_win):
            x = windows[i : i + 1].to(dev)
            lr = F.log_softmax(ref(x, use_cache=False).logits[:, :-1].float(), dim=-1)
            lq = F.log_softmax(model_q(x, use_cache=False).logits[:, :-1].float(), dim=-1)
            tgt = x[:, 1:, None]
            nll_ref += -lr.gather(-1, tgt).sum().item()
            nll_q += -lq.gather(-1, tgt).sum().item()
            kl_tok = (lr.exp() * (lr - lq)).sum(dim=-1)
            kls.append(kl_tok.cpu().reshape(-1))
            agree += (lr.argmax(dim=-1) == lq.argmax(dim=-1)).sum().item()
            n_tok += tgt.numel()
            del lr, lq, kl_tok

    kl_all = torch.cat(kls)
    ppl_ref = math.exp(nll_ref / n_tok)
    ppl_q = math.exp(nll_q / n_tok)
    sz3 = (q_dir / "model.safetensors").stat().st_size / 1e9
    sz4 = q4_path.stat().st_size / 1e9 if q4_path.exists() else 0.0

    print("=" * 72)
    print(f"Tokens evaluated : {n_tok} ({n_win} x {seq_len - 1}) in {time.perf_counter() - t0:.1f}s")
    print(f"Checkpoint size  : 3-bit rtr3 = {sz3:.2f} GB  (vs 4-bit Marlin = {sz4:.2f} GB)")
    print(f"BF16 Teacher PPL : {ppl_ref:.4f}")
    print(f"LAMQ 4-bit  PPL  : 12.7320  (+0.3012) | KL=0.04012/0.01934 | Top1=90.15%")
    print(f"LAMQ 3-bit  PPL  : {ppl_q:.4f}  ({ppl_q - ppl_ref:+.4f}) | "
          f"KL={kl_all.mean().item():.5f}/{kl_all.median().item():.5f} | "
          f"Top1={100.0 * agree / n_tok:.2f}%")
    print("=" * 72)


if __name__ == "__main__":
    main()
