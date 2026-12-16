"""Triton kernel 的配置选择:已知设备查调参库(pretuned.json),未知设备才在线 autotune。

为什么(阶段 6,JIT / AOT 缓存):@triton.autotune 在每个进程里、每个新的 M 桶第一次被调用时,要把全部
候选配置各编译一遍再逐个计时。实测 lm_head 的 4 个桶:5090 要 44 s、Thor 要 70 s,vLLM 日志里表现为
"Model loading took … 51 s / 77 s"(权重本身只读 1~3 s);改动前这段停顿还会发生在服务过程中
(某个 batch 大小第一次出现时)。这里:
  * pretuned.json 按 {kernel: {设备: {M 桶: [BLOCK_N, BLOCK_K, num_warps, num_stages]}}} 存调好的配置,
    已知设备每个桶只编译 1 个配置;
  * 加载权重后 warmup() 把 4 个桶先编译好,服务时不再有 JIT 停顿;
  * LAMQ_TRITON_AUTOTUNE=1 强制在线 autotune;换新卡时跑 benchmarks/tune_lm_head.py,它会把结果写回调参库。
"""
from __future__ import annotations

import json
import os

import torch

_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pretuned.json")
_DB: dict | None = None
_KEY_CACHE: dict[int, str] = {}


def device_key(dev: torch.device) -> str:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if idx not in _KEY_CACHE:
        p = torch.cuda.get_device_properties(idx)
        _KEY_CACHE[idx] = f"sm{p.major}{p.minor}"
    return _KEY_CACHE[idx]


def _db() -> dict:
    global _DB
    if _DB is None:
        try:
            with open(_DB_PATH) as f:
                _DB = json.load(f)
        except FileNotFoundError:
            _DB = {}
    return _DB


def pick(kernel: str, dev: torch.device, bucket: int):
    """返回 (BLOCK_N, BLOCK_K, num_warps, num_stages) 或 None(→ 走 autotune)。"""
    if os.environ.get("LAMQ_TRITON_AUTOTUNE", "0") == "1":
        return None
    e = _db().get(kernel, {}).get(device_key(dev), {}).get(str(bucket))
    return tuple(e) if e else None


def save(kernel: str, dev: torch.device, table: dict[int, tuple]) -> str:
    """把本机调出的 {M 桶: 配置} 写回调参库(只覆盖本设备、本 kernel 的条目)。"""
    db = _db()
    db.setdefault(kernel, {})[device_key(dev)] = {str(k): list(v) for k, v in sorted(table.items())}
    with open(_DB_PATH, "w") as f:
        json.dump(db, f, indent=1, sort_keys=True)
        f.write("\n")
    return _DB_PATH


def block_m(M: int) -> int:
    return 16 if M <= 16 else 32 if M <= 32 else 64 if M <= 64 else 128


WARMUP_MS = (1, 17, 33, 65)  # 覆盖 BLOCK_M = 16 / 32 / 64 / 128 四个桶
