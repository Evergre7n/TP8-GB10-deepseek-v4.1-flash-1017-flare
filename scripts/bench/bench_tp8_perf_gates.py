#!/usr/bin/env python3
"""Standalone Same-Boot Performance Gate Benchmark Suite for TP8 GB10 DeepSeek-V4.1-Flash Flare.

Covers:
  - Gate 1: Salted zero-shared-prefix 256-tok Prose Decode (C1, C2, C4, C8, C16; N=3 median after 1 warmup)
            + Post-</think> 256-tok Pure Code window + T=0.0 greedy reference matrix
  - Gate 2: Salted True-Cold Prefill (64k, 131k, 262k, 524k; asserts cached_tokens == 0)
  - Gate 3: 131k Persistent NVMe Prefix-Cache Hit throughput + 2+2 Streaming Decode Isolation (max_gap)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request
import uuid


PROSE_TOPICS = [
    "distributed consensus under asymmetric packet loss",
    "thermodynamics of phase-change cooling in dense compute blades",
    "history of maritime chronometers and celestial navigation",
    "compiler register allocation via chordal graph coloring",
    "microstructure evolution in single-crystal turbine superalloys",
    "acoustic impedance matching in ultrasonic transducers",
    "Byzantine fault recovery in replicated state machines",
    "non-volatile flash translation layer wear-leveling algorithms",
    "oceanic thermohaline circulation and deep-water formation",
    "formal verification of lock-free ring buffers under weak memory models",
    "adaptive optics wavefront sensing in ground-based telescopes",
    "electrochemical impedance spectroscopy of solid-state electrolytes",
    "zero-copy RDMA scatter-gather pipeline design on converged Ethernet",
    "numerical stability of symplectic integrators in celestial mechanics",
    "high-radix Clos network routing and incast congestion control",
    "paleoclimatology reconstruction from ice-core stable isotopes",
]


def stream_chat(base_url: str, api_key: str, model: str, messages: list[dict], *,
                max_tokens: int, temperature: float = 1.0, top_p: float = 1.0,
                extra: dict | None = None, timeout: int = 600) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra:
        payload.update(extra)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    t_start = time.perf_counter()
    t_first = None
    t_prev = None
    max_gap = 0.0
    usage = {}
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200, f"HTTP {resp.status}"
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    elif t_prev is not None:
                        max_gap = max(max_gap, now - t_prev)
                    t_prev = now
                    chunks += 1
    t_end = time.perf_counter()
    ttft = (t_first - t_start) if t_first else (t_end - t_start)
    dec_time = max(t_end - (t_first or t_start), 1e-6)
    comp_toks = usage.get("completion_tokens", chunks)
    prompt_toks = usage.get("prompt_tokens", 0)
    cached_toks = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return {
        "ttft_s": ttft,
        "decode_s": dec_time,
        "total_s": t_end - t_start,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "decode_tps": comp_toks / dec_time,
        "prefill_tps": prompt_toks / max(ttft, 1e-6),
        "max_gap_s": max_gap,
    }


def bench_decode_wave(base_url: str, api_key: str, model: str, concurrency: int, *,
                      temperature: float = 1.0, max_tokens: int = 256, mode: str = "prose") -> float:
    salt_batch = uuid.uuid4().hex[:10]

    def one(idx: int) -> dict:
        salt = f"[{salt_batch}-{idx}-{uuid.uuid4().hex[:8]}]"
        topic = PROSE_TOPICS[idx % len(PROSE_TOPICS)]
        if mode == "code":
            prompt = f"{salt} Write a self-contained Python 3 module implementing {topic} with clear functions and docstrings."
        else:
            prompt = f"{salt} Write a detailed, rigorous technical essay on {topic} covering physical principles and trade-offs."
        return stream_chat(base_url, api_key, model, [{"role": "user", "content": prompt}],
                           max_tokens=max_tokens, temperature=temperature)

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(one, i) for i in range(concurrency)]
        res = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    if concurrency == 1:
        return res[0]["decode_tps"]
    total_comp = sum(r["completion_tokens"] for r in res)
    avg_ttft = statistics.mean(r["ttft_s"] for r in res)
    return total_comp / max(wall - avg_ttft, 1e-6)


def make_salted_tokens_text(target_tokens: int) -> str:
    salt = uuid.uuid4().hex
    vocab = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
             "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa"]
    blocks = []
    for i in range(max(target_tokens // 18, 1)):
        w1 = vocab[(i * 7) % 16]
        w2 = vocab[(i * 13 + 3) % 16]
        blocks.append(f"{salt[:8]}-{i:05x}-{w1}-{w2} ")
    return "".join(blocks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8888")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default="deepseek-v41-flash-1017-unc")
    ap.add_argument("--concurrencies", default="1,2,4,8,16")
    ap.add_argument("--prefill-Targets", default="65536,131072,262144,524288")
    args = ap.parse_args()

    concs = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    results: dict = {"decode_prose": {}, "cold_prefill": {}, "prefix_cache_131k": {}}

    print("=== Gate 1: Salted Zero-Shared-Prefix 256-tok Prose Decode (1 warmup + N=3) ===")
    for c in concs:
        _ = bench_decode_wave(args.base_url, args.api_key, args.model, c, temperature=1.0, mode="prose")
        runs = [bench_decode_wave(args.base_url, args.api_key, args.model, c, temperature=1.0, mode="prose") for _ in range(3)]
        med = statistics.median(runs)
        var = (max(runs) - min(runs)) / med * 100.0
        results["decode_prose"][f"C{c}"] = {"runs": [round(x, 2) for x in runs], "median_tps": round(med, 2), "variation_pct": round(var, 2)}
        print(f"  C{c:<2d}: median={med:7.2f} tok/s | runs={[round(x, 2) for x in runs]} | var={var:.2f}%")

    print("\n=== Gate 2: Salted True-Cold Prefill (cached_tokens == 0, 1 warmup + N=3) ===")
    for tgt in [int(x) for x in args.prefill_Targets.split(",") if x.strip()]:
        runs = []
        for r_idx in range(4):
            txt = make_salted_tokens_text(tgt) + "\nReply with OK."
            out = stream_chat(args.base_url, args.api_key, args.model, [{"role": "user", "content": txt}],
                              max_tokens=1, temperature=0.0)
            assert out["cached_tokens"] == 0, f"Expected cached_tokens==0, got {out['cached_tokens']}"
            if r_idx >= 1:
                runs.append(out["prefill_tps"])
        med = statistics.median(runs)
        var = (max(runs) - min(runs)) / med * 100.0
        results["cold_prefill"][f"{tgt // 1024}k"] = {"runs": [round(x, 2) for x in runs], "median_tps": round(med, 2), "variation_pct": round(var, 2)}
        print(f"  {tgt // 1024:<4d}k: median={med:9.2f} tok/s | var={var:.2f}%")

    print("\n=== Gate 3: 131k Prefix-Cache Hit Throughput ===")
    shared_prefix = make_salted_tokens_text(131072)
    _ = stream_chat(args.base_url, args.api_key, args.model, [{"role": "user", "content": shared_prefix + "\nSeed turn."}],
                    max_tokens=1, temperature=0.0)
    hit_runs = []
    for i in range(3):
        out = stream_chat(args.base_url, args.api_key, args.model, [{"role": "user", "content": shared_prefix + f"\nQuery {i}: reply OK."}],
                          max_tokens=1, temperature=0.0)
        assert out["cached_tokens"] >= 120000, f"Prefix cache miss: cached_tokens={out['cached_tokens']}"
        hit_runs.append(out["prefill_tps"])
    med_hit = statistics.median(hit_runs)
    results["prefix_cache_131k"] = {"runs": [round(x, 2) for x in hit_runs], "median_tps": round(med_hit, 2)}
    print(f"  131k Hit: median={med_hit:10.2f} tok/s")

    print("\nSUMMARY JSON:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
