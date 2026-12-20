# TP8 GB10 deepseek-v4.1-flash-1017 flare

> **Zero-to-One Production Deployment, Kernel/RoCEv2 Patches & Real Hardware Benchmarks for `DeepSeek-V4.1-Flash-1017` (1M Context) on TP8 GB10 (8× NVIDIA GB10, 2200 MHz Cap, Dual-Rail 200GbE RoCEv2)**
>
> 中文完整文档与复现指南：[README.md](./README.md)

This repository provides a complete, reproducible from-scratch guide, source patches, `systemd` hardware guardrails, export/serving automation, and verification suites for running **`DeepSeek-V4.1-Flash-1017`** across **8× NVIDIA GB10 (SM121 Blackwell UMA)** nodes using **HyperFlare (`flare` / `helios` + `ignition` + `b12x` RoCEnante)**.

---

## Real-World Benchmark Summary (Strict 2200 MHz Clock Cap, Same-Boot & Steady-State)

- **Hardware Testbed**: 8× NVIDIA GB10 (`4× DGX Spark 127.60 GB + 4× XF GB10 125.44 GB` LPDDR5X UMA), locked at **`300–2200 MHz`**, interconnected via **MikroTik CRS812 200GbE switch** (dual-rail ConnectX-7 RoCEv2 `10.100.24.1..8/24` + `10.100.25.1..8/24`).
- **Zero Target-Weight Tampering & Zero Quality Degradation**: Untouched 40-layer `MoonMath-ai/DeepSeek-V4.1-Flash-1017-uncensored` (`rev bec0742e`) backbone hardlinks + BF16-MLA-aligned 3-layer MTP head, `--mla-compute-mode bf16`, `FP32` target logits, `288 -> 320` (`UE8M0 scale=127`) 0-ULP symmetric zero-padding, and **100% RAM-resident 3-head/rank Engram (`23.7 GiB/rank`, `0` disk reads)**.
- **Pinned Pre-Regression Baseline**: Pinned to `hyperflare-inference@7b9d84df`, `hyperflare-recipes@3cb90ec9`, and `flashinfer@1a4ac8ba` (prior to recent `v0.7.x/main` frontend/tokenization/TrellisMX churn) plus a `sampling_ranges.temperature = [0.0, 2.0]` fix eliminating upstream Issue `#876` (silent `T=1.0` clamping on `T=0..0.3` requests).

### 1. Throughput, Latency & Capacity Matrix (`N=3` Median after 1 Warmup)

| Metric & Protocol | Target Gate | Stock SGLang TP8<br>(`2200 MHz`, Same Cluster) | JMNI WARMIND TP4<br>(`gb10-tp4-1201`, `2350 MHz`) | **This Repo (Same-Boot Gate)**<br>(`N=3` Median / Variation) | **This Repo (Champion Binary)**<br>(Steady Median / Wave Peak) |
| --- | --- | --- | --- | --- | --- |
| **C1 Prose** (`T=1.0, think=on`, salted) | `>= 125 tok/s` | `110.93 tok/s` | `78.9` (8K) / `106.1` (ab) | **`125.32 tok/s`** (`8.27%`) | **`134.81 tok/s`** (`2.70%`, peak **`135.91`**) |
| **C2 Prose** (`T=1.0, think=on`, salted) | Maximize DE | `167.83 tok/s` | `120.8 tok/s` | **`167.32 tok/s`** (`7.69%`) | **`182.92 – 183.81 tok/s`** (peak **`186.29`**) |
| **C4 Prose** (`T=1.0, think=on`, salted) | Maximize DE | `232.86 tok/s` | `177.6` (8K) / `239.3` (W4) | **`234.82 tok/s`** (`6.02%`) | **`239.26 – 241.12 tok/s`** (peak **`253.11`**) |
| **C8 Prose** (`T=1.0, think=on`, salted) | `>= 300 tok/s` | `330.70 tok/s` | `245.7 tok/s` | **`310.32 tok/s`** (`1.39%`) | **`328.56 tok/s`** (`2.59%`, peak **`332.40`**) |
| **C16 Prose** (`T=1.0, think=on`, salted) | `>= 400 tok/s` | `419.54 tok/s` | `352.0 tok/s` | **`411.54 tok/s`** (`1.69%`) | **`425.12 tok/s`** (`3.90%`, peak **`440.18`**) |
| **Post-`</think>` Pure Code C1..C16** | Reported | `C1=209~224 / C4=430~468`<br>`C8=539.01 / C16=830` | `C1=106.3` (max `112.2`) | `C1=225.34 / C2=318.79 / C4=567.42`<br>**`C8=954.48`** / `C16=819.18` | `C1=230.73 / C2=379.50 / C4=601.56`<br>**`C8=964.25`** / **`C16=910.04`** |
| **`T=0.0, think=off` Greedy (`width=1`)** | 0-ULP Reference | N/A | N/A | Prose: `71.67 / 120.49 / 180.77 / 250.67 / 332.79`<br>Code: `71.64 / 120.11 / 180.95 / 250.79 / 337.75` | Variation `0.1% – 2.8%` |
| **True-Cold Prefill `64k`** (`cached=0`) | `>= 15,000 tok/s` | `12,822.83 – 13,500 tok/s` | `11,453 tok/s` | **`16,075.16 tok/s`** (`5.75%`) | **`16,199.63 tok/s`** |
| **True-Cold Prefill `131k`** (`cached=0`) | `>= 15,000 tok/s` | `13,680.09 – 13,900 tok/s` | `11,385 tok/s` | **`16,056.14 tok/s`** (`1.80%`) | **`16,153.72 tok/s`** |
| **True-Cold Prefill `262k`** (`cached=0`) | `>= 15,000 tok/s` | `12,949.96 – 14,100 tok/s` | — | **`15,941.25 tok/s`** (`0.85%`) | **`16,065.78 tok/s`** |
| **True-Cold Prefill `524k`** (`cached=0`) | `>= 13,500 tok/s` | `13,596.46 – 13,900 tok/s` | — | **`15,443.13 tok/s`** (`0.73%`) | **`16,261.10 tok/s`** (`600k`: **`16,135.4`**) |
| **`131k` Prefix Cache Hit (Hot / Cold NVMe)** | `>= 200,000 tok/s` | RAM `322.2k` / NVMe `232.0k` | In-process RAM only | Same-Boot: **`359,295.55 tok/s`**<br>Post-Restart True NVMe: **`373,750.70 tok/s`** | Same-Boot: **`400,951.81`** (peak **`432,766.58`**)<br>True NVMe: **`388,694.89 tok/s`** |
| **Context / `max_tokens` / KV Pool per Rank** | `1M` / `100k` / `>=12M` | `1M` / `100k` / `10,092,544` | `1M` / `32.08M` (disk Engram) | **`1,048,576`** / **`100,000` (`200 OK`)** / **`16,405,760`** (`-16G`) | **`23,170,560` tok/rank** at `-14G` |
| **16-Way Stress Min `MemAvailable` (1Hz)** | `>= 12,000 MiB` | `12,828 – 16,078 MiB` | `~7,100 MiB` | **`14,622 MiB`** (on `125.4 GB` node), `Swap Δ=0`, `Xid=0` | Hot startup to `/health=200`: **`19.76 s`** |

### 2. Quality & Instruction-Following Redlines (`Q1..Q7` All Passed)

- **Q1 Determinism**: `SC1 == SC2` 100% byte-identical greedy output; `24/24` first-token `top-logprobs` `max_self_KL = 0.000000 nats`; `T0` `32/32` dual-run self-consistency `100%`.
- **Q2 Protocol & Instruction Following**: Default `reasoning_content` non-empty; `developer` role strict override + `response_format` JSON Schema `100%` compliant; native Rust DSML tool-calling streaming vs non-streaming **4-space indentation exact match**; `temperature` range `[0.0, 2.0]` verified; `0` `<｜deepseek_image｜>` (`129264`) token leaks.
- **Q3 Multimodal Vision**: `4/4` concurrent `image_url` queries `100%` accurate (`0.245–0.419 s`).
- **Q4/Q5 Sampling & Code**: Production `T=1.0` `LRUCache` generation passes `5/5` executable Python unit tests; `240,000`-trial Monte Carlo TP8 sharded speculative rejection check `TV = 0.002565 <= 0.01`.
- **Q6/Q7 Long-Context & Long-Horizon Tool Sessions**: `524k` & `600k` salted true-cold (`cached_tokens == 0`) 3-needle retrieval `3/3 (100%)`; `4×4` multi-turn DSML tool sessions generating `55,570–59,285` mixed CN/EN/Code/SHA256 tokens with **`0` JSON errors, `0` kana glitches, and `0` `U+FFFD` replacement characters**.

---

## Quickstart (Zero-to-One in 6 Scripts)

```bash
# 0. Configure your 8x GB10 hostnames, bind IP, and model path on Rank 0
cp scripts/cluster.env.example scripts/cluster.env
vim scripts/cluster.env

# 1. Arm 2200 MHz clock cap, 1024 MiB UMA floor sentinel, CPU deep-idle off, and mlx5 IRQ -> CPU 16
bash scripts/01_setup_host_guardrails.sh

# 2. Clone pinned commits, apply patches/01..03 + PyTorch 2.14.1 fix, compile flare, distribute to 8 hosts
bash scripts/02_build_and_distribute.sh

# 3. Assemble zero-copy hardlink model export directory across all 8 nodes
bash scripts/03_prepare_model_dir.sh

# 4. Generate local signing key, trust across 8 nodes, and pair Orbit cluster
bash scripts/04_init_orbit_cluster.sh

# 5. Drop page caches and export signed 135-Graph BF16-MLA TP8 Core
bash scripts/05_export_tp8_core.sh

# 6. Start production service (~19.8s hot ready) + 4s greedy prefill ladder warmup
bash scripts/06_start_prod_and_warmup.sh

# 7. Run quality redlines & same-boot performance gates
python3 scripts/bench/verify_quality_redlines.py --base-url "http://<SERVE_HOST>:8888" --api-key "$(cat ~/.v41-apikey)"
python3 scripts/bench/bench_tp8_perf_gates.py --base-url "http://<SERVE_HOST>:8888" --api-key "$(cat ~/.v41-apikey)"
```

See [README.md](./README.md) for deep-dive architectural explanations of all 7 kernel/RoCE/scheduler optimizations.

## License

The original deployment scripts, service units, benchmarks, documentation and original patch changes use [Banthropic 1.0](LICENSE). Upstream code in patch files retains its own terms. See [NOTICE.md](NOTICE.md).
