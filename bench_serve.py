import json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
URL = "http://127.0.0.1:8000/v1/chat/completions"

def call_once(prompt: str, max_tokens: int = 256) -> tuple[int, float, str]:
    payload = json.dumps({
        "model": "qwen25-1.5b-lamq",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(URL, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with OPENER.open(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    toks = data["usage"]["completion_tokens"]
    txt = data["choices"][0]["message"]["content"]
    return toks, dt, txt

# 1. 单并发测试 (同时确认 17 * 23 完整输出 391)
toks1, dt1, txt1 = call_once("What is 17 * 23? Give a concise step-by-step answer.", 256)
print(f"[Concurrency=1] {toks1} tokens in {dt1:.2f}s -> {toks1 / dt1:.1f} tok/s")
print("Answer tail:", txt1.strip()[-120:].replace("\n", " "))

# 2. 8 并发批处理吞吐测试
prompts = [
    f"Write a concise Python implementation of algorithm #{i}: quick sort, merge sort, binary search, and BFS."
    for i in range(8)
]
t0 = time.perf_counter()
with ThreadPoolExecutor(max_workers=8) as ex:
    results = list(ex.map(lambda p: call_once(p, 256), prompts))
dt8 = time.perf_counter() - t0
toks8 = sum(r[0] for r in results)
print(f"[Concurrency=8] {toks8} tokens in {dt8:.2f}s -> {toks8 / dt8:.1f} tok/s (total)")
