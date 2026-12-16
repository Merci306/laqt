"""IR 级回归测试(FileCheck 的思路):检查编译器在本机上为我们的 kernel 选了预期的指令。

  python tests/test_ir.py

数值测试(test_kernels.py)只能发现"算错",发现不了"算对了但变慢了"——比如升级 Triton / CUDA 后
张量核指令换了、软件流水没了、寄存器开始溢出。这里直接对编译产物做断言:
  * Triton W8A16 / W4A16(BLOCK_M=16,decode 形状):TTGIR 里 dot 的布局是 nvidia_mma v2,PTX 有
    mma.sync.m16n8k16 和 cp.async(软件流水),没有 ld.local / st.local(寄存器溢出);
  * 同一份源码 BLOCK_M=128:Thor(sm_110)必须出 tcgen05.mma,5090(sm_120)仍是 mma.sync;
  * CUDA 扩展(_C.so):nvfp4_mma / rht128 / rtr3_mma 的每个实例化都没有本地内存(LOCAL:0)。
"""
import os
import re
import shutil
import subprocess
import sys

import torch
import triton

import vllm_lamq  # noqa: F401
from vllm_lamq.dsl import w4a16, w8a16

dev = torch.device("cuda:0")
cap = torch.cuda.get_device_capability(dev)
FAILS = []


def check(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {msg}")
    if not ok:
        FAILS.append(name)


def filecheck(name, text, must=(), must_not=()):
    miss = [p for p in must if not re.search(p, text)]
    bad = [p for p in must_not if re.search(p, text)]
    check(name, not miss and not bad, (f"缺少 {miss} " if miss else "") + (f"不应出现 {bad}" if bad else ""))


N, K = 4096, 3584
print(f"=== {torch.cuda.get_device_name(dev)} sm_{cap[0]}{cap[1]} ===")
for name, mod in (("w8a16", w8a16), ("w4a16", w4a16)):
    for BM in (16, 128):
        x = torch.randn((BM, K), device=dev, dtype=torch.bfloat16)
        out = torch.empty((BM, N), device=dev, dtype=torch.bfloat16)
        if name == "w8a16":
            q, s = w8a16.quantize_int8_per_row(torch.randn((N, K), device=dev, dtype=torch.bfloat16))
            kern = w8a16._w8a16_kernel.fn[(triton.cdiv(N, 128), 1)](
                x, q, s, out, BM, N, K, BM, x.stride(0), q.stride(0), out.stride(0),
                BLOCK_M=BM, BLOCK_N=128, BLOCK_K=64 if BM == 128 else 128, num_warps=4, num_stages=3)
        else:
            q, s = w4a16.quantize_int4_g128(torch.randn((N, K), device=dev, dtype=torch.bfloat16))
            bits, bias = w4a16.magic(x.dtype)
            kern = w4a16._w4a16_kernel.fn[(triton.cdiv(N, 128), 1)](
                x, q, s, out, BM, N, K, BM, x.stride(0), q.stride(0), s.stride(0), out.stride(0),
                BLOCK_M=BM, BLOCK_N=128, BITS=bits, BIAS=bias, num_warps=4, num_stages=3)
        ptx, ttgir = kern.asm["ptx"], kern.asm["ttgir"]
        no_spill = (r"\bld\.local", r"\bst\.local")
        if BM == 16:
            filecheck(f"{name} BLOCK_M=16 → mma.sync + cp.async,无溢出", ptx,
                      must=(r"mma\.sync\.aligned\.m16n8k16", r"cp\.async"), must_not=no_spill)
            filecheck(f"{name} BLOCK_M=16 TTGIR → nvidia_mma v2 布局", ttgir, must=(r"nvidia_mma<\{versionMajor = 2",))
        elif cap == (11, 0) or cap[0] == 10:
            filecheck(f"{name} BLOCK_M=128 → tcgen05.mma(第五代张量核)", ptx, must=(r"tcgen05\.mma",), must_not=no_spill)
        else:
            filecheck(f"{name} BLOCK_M=128 → mma.sync(sm_{cap[0]}{cap[1]} 没有 tcgen05)", ptx,
                      must=(r"mma\.sync",), must_not=no_spill + (r"tcgen05\.mma",))

so = vllm_lamq._C.__file__
cuobj = shutil.which("cuobjdump") or os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "cuobjdump")
res = subprocess.run([cuobj, "--dump-resource-usage", so], capture_output=True, text=True).stdout
funcs = re.findall(r"Function (\S+):\s*\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", res)
for pat, strict in (("nvfp4_mma_kernel", True), ("nvfp4_mma_rs_kernel", True), ("rht128_warp_kernel", True),
                    ("rtr3_mma_kernel", False)):
    # 热路径(nvfp4_mma / rht128)要求连栈帧都没有;rtr3_mma 有个实例化带 8 字节栈帧(不是溢出),只要求 LOCAL=0
    hit = [(f, int(r), int(st), int(lc)) for f, r, st, sh, lc in funcs if pat in f]
    bad = [f for f, _, st, lc in hit if lc > 0 or (strict and st > 0)]
    regs = sorted({r for _, r, _, _ in hit})
    stacks = sorted({st for _, _, st, _ in hit})
    check(f"_C.so {pat}:{len(hit)} 个实例化无寄存器溢出", bool(hit) and not bad, f"REG={regs} STACK={stacks} 违规={bad}")

print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
sys.exit(1 if FAILS else 0)
