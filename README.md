# TP8 GB10 deepseek-v4.1-flash-1017 flare

> **TP8 GB10 (8× NVIDIA GB10 SM121 / Blackwell UMA) · 2200 MHz 严格锁频 · 200GbE 双轨 RoCEv2 · 原装无损 BF16-MLA + 100% RAM 常驻 Engram · 从 0 到 1 完整生产部署方案与实测基准**
>
> English version: [README_EN.md](./README_EN.md)

本仓库完整开源并记录了在 **8 台 NVIDIA GB10 节点（TP8 张量并行）** 上，基于纯 Rust 推理引擎 **HyperFlare (`flare` / `helios` + `ignition` + `b12x` RoCEnante)** 从零构建、调优并上线生产级 **`DeepSeek-V4.1-Flash-1017`**（`1M` 上下文窗口）的全套源码补丁、宿主机守护单元、一键导出/起服脚本以及同机实测基准数据。

---

## 核心工程亮点与实测摘要

1. **目标权重 0 比特改动 + 质量与指令遵循红线“只升不降”**：
   - 40 层主干权重 100% 硬链接复用原装 `MoonMath-ai/DeepSeek-V4.1-Flash-1017-uncensored`（rev `bec0742e10fec66d20436a78ffa22a193ec9021c`）；
   - 强制 **`--mla-compute-mode bf16`**（严禁有损 FP8 MLA）、**`FP32` 目标头累加与 `FP32` logits**、路由与共享专家 **`288 -> 320`（`UE8M0 scale=127`）0-ULP 对称零填充**；
   - 利用 TP8 天然几何红利（`24 / 8 = 3 heads/rank`），将每节点 **`23.7 GiB` Engram 外置记忆表 100% 常驻物理内存（RAM）**，全生命周期 `engram_disk_reads == 0`；
   - 锁定上游 **`2026-12-07` 黄金基线**（`hyperflare-inference@7b9d84df` + `hyperflare-recipes@3cb90ec9` + `flashinfer@1a4ac8ba`），并打入 `sampling_ranges.temperature = [0.0, 2.0]` 补丁，**彻底规避上游 `v0.7.x/main` 近期前端分词/量化变动及上游 Issue `#876`（原版配方锁死 `T=1.0` 静默吞掉 `T=0..0.3` 导致代码/JSON/指令遵循倒退）**。
2. **吞吐与延迟全面突破（全集群严格锁定 `2200 MHz` 生产频率实测）**：
   - **K2 无共享前缀散文解码（`T=1.0, top_p=1.0, thinking=on`）**：稳态中位数 **`C1 = 134.81 tok/s`**（单波峰值 `135.91`，较同机 SGLang TP8 `110.93` 提升 **`+21.5%`**）、**`C2 = 182.92–183.81 tok/s`**（峰 `186.29`）、**`C4 = 239.26–241.12 tok/s`**（峰 **`253.11`**）、**`C8 = 328.56 tok/s`**（峰 `332.40`）、**`C16 = 425.12 tok/s`**（峰 **`440.18`**）；
   - **Post-`</think>` 256-tok 纯代码解码**：**`C1 = 225.34 tok/s`**（峰 `230.73`）、**`C2 = 318.79 tok/s`**（峰 `379.50`）、**`C4 = 567.42 tok/s`**（峰 **`601.56`**）、**`C8 = 954.48 tok/s`**（峰 **`964.25`**，较同机 SGLang `539.01` 暴涨 **`+77.1%`**）、**`C16 = 819.18 tok/s`**（峰 **`910.04`**）；
   - **加盐真冷 Prefill（严格 `cached_tokens == 0`）**：根治交换机 Incast 丢包重传（从 `~190,000` 次压至 **`0`**），`64k = 16,075.16`、`131k = 16,056.14`、`262k = 15,941.25`、`524k = 15,443.13 tok/s`（峰值 `16,261.10`），`600k` 大海捞针真冷达 **`16,135.4 tok/s`**；
   - **跨重启持久化 NVMe 前缀缓存（每节点 `100 GiB` 本地盘）**：`131k` 前缀同 Boot 命中 **`359.3k–401.0k tok/s`**（峰值 **`432,766.58 tok/s`**）；完全停服重启并 `drop_caches=3` 清空页缓存后，**真 NVMe 盘读回高达 `373,750.70 tok/s`（峰值 `388,694.89 tok/s`）**；
   - **极速热启与海量常驻 KV**：全集群冷起至 `/health=200` 仅 **`19.76 s`**；`--memory-limit=-16G` 下单 rank 常驻 **`16,405,760` KV tokens**（`-14G` 档可达 `23,170,560` tokens/rank）。

---

## 一、真机实测成绩单（Real-World Benchmark Results）

### 1.1 测试床硬件与软件基线

| 项目 | 真实测试床规格 |
| --- | --- |
| **计算节点（8× GB10）** | 4× NVIDIA DGX Spark（`127.60 GB` LPDDR5X UMA）+ 4× 超聚变 XF GB10（`125.44 GB` LPDDR5X UMA），SM121 架构，每机 10× Cortex-X925（`3.90 GHz`）+ 10× Cortex-A725（`2.83 GHz`） |
| **GPU 频率策略** | 8/8 节点全程锁定 **`300–2200 MHz`**（`nvidia-smi -lgc 300,2200`，未超频） |
| **RoCEv2 交换网络** | MikroTik CRS812 200GbE 交换机；每机双口 ConnectX-7 双轨 RoCEv2（Rail 0: `10.100.24.1..8/24`，Rail 1: `10.100.25.1..8/24`） |
| **模型与草稿头** | 主干：`MoonMath-ai/DeepSeek-V4.1-Flash-1017-uncensored`（rev `bec0742e`，`0` 改动）+ BF16-MLA 对齐 3 层 MTP 草稿头（`--mtp-draft-tokens 5`） |
| **锁定代码基线** | `NVIDIA/hyperflare-inference@7b9d84df` + `local-inference-lab/hyperflare-recipes@3cb90ec9` + `local-inference-lab/flashinfer@1a4ac8ba` + 本仓 `patches/01..03` |

### 1.2 全链路吞吐、延迟与容量对照总表

> **统计口径**：每格先跑 1 轮暖机丢弃，取连续 `N=3` 轮实测**中位数**与波幅 `(max - min) / median`；所有散文/代码解码每条请求均前置独立随机 UUID 盐确保 **`0` 共享前缀**；所有真冷 Prefill 强制断言返回报文 `usage.prompt_tokens_details.cached_tokens == 0`。

| 评测维度与口径 | 目标硬门禁 | 同集群原 SGLang TP8<br>(`2200 MHz` 锁频实测) | 社区 JMNI WARMIND TP4<br>(`gb10-tp4-1201`, `2350 MHz`) | **本方案同 Boot 门禁验收**<br>(零重启 `N=3` 中位数 / 波幅) | **本方案稳态冠军成绩**<br>(自包含二进制中位数 / 单波峰值) |
| --- | --- | --- | --- | --- | --- |
| **C1 Prose** (`T=1.0, think=on`, 256-tok) | `>= 125 tok/s` | `110.93 tok/s` | `78.9` (8K) / `106.1` (ab) | **`125.32 tok/s`** (`var=8.27%`) | **`134.81 tok/s`** (`var=2.70%`, 峰 **`135.91`**) |
| **C2 Prose** (`T=1.0, think=on`, 256-tok) | 最大化 DE | `167.83 tok/s` | `120.8 tok/s` | **`167.32 tok/s`** (`var=7.69%`) | **`182.92 – 183.81 tok/s`** (峰 **`186.29`**) |
| **C4 Prose** (`T=1.0, think=on`, 256-tok) | 最大化 DE | `232.86 tok/s` | `177.6` (8K) / `239.3` (W4) | **`234.82 tok/s`** (`var=6.02%`) | **`239.26 – 241.12 tok/s`** (峰 **`253.11`**) |
| **C8 Prose** (`T=1.0, think=on`, 256-tok) | `>= 300 tok/s` | `330.70 tok/s` | `245.7 tok/s` | **`310.32 tok/s`** (`var=1.39%`) | **`328.56 tok/s`** (`var=2.59%`, 峰 **`332.40`**) |
| **C16 Prose** (`T=1.0, think=on`, 256-tok) | `>= 400 tok/s` | `419.54 tok/s` | `352.0 tok/s` | **`411.54 tok/s`** (`var=1.69%`) | **`425.12 tok/s`** (`var=3.90%`, 峰 **`440.18`**) |
| **Post-`</think>` 纯代码解码 C1..C16** | 同步实测 | `C1=209~224 / C4=430~468`<br>`C8=539.01 / C16=830` | `C1=106.3` (峰 `112.2`) | `C1=225.34 / C2=318.79 / C4=567.42`<br>**`C8=954.48`** / `C16=819.18` | `C1=230.73 / C2=379.50 / C4=601.56`<br>**`C8=964.25`** / **`C16=910.04`** |
| **`T=0.0, think=off` 贪心 (`width=1`)** | 0-ULP 确定性参考 | *(SGLang T=0 开投机)* | — | Prose: `71.67 / 120.49 / 180.77 / 250.67 / 332.79`<br>Code: `71.64 / 120.11 / 180.95 / 250.79 / 337.75` | 波幅 `0.1% – 2.8%`（严格 `width=1` 保逐字节确定性） |
| **真冷 Prefill `64k`** (`cached=0`) | `>= 15,000 tok/s` | `12,822.83 – 13,500 tok/s` | `11,453 tok/s` | **`16,075.16 tok/s`** (`var=5.75%`) | **`16,199.63 tok/s`** |
| **真冷 Prefill `131k`** (`cached=0`) | `>= 15,000 tok/s` | `13,680.09 – 13,900 tok/s` | `11,385 tok/s` | **`16,056.14 tok/s`** (`var=1.80%`) | **`16,153.72 tok/s`** |
| **真冷 Prefill `262k`** (`cached=0`) | `>= 15,000 tok/s` | `12,949.96 – 14,100 tok/s` | — | **`15,941.25 tok/s`** (`var=0.85%`) | **`16,065.78 tok/s`** |
| **真冷 Prefill `524k`** (`cached=0`) | `>= 13,500 tok/s` | `13,596.46 – 13,900 tok/s` | — | **`15,443.13 tok/s`** (`var=0.73%`) | **`16,261.10 tok/s`** (`600k` 实测 **`16,135.4`**) |
| **`131k` 前缀命中（同 Boot / 跨重启盘）** | `>= 200,000 tok/s` | RAM `322.2k` / NVMe `232.0k` | 仅进程内快照 | 同 Boot **`359,295.55 tok/s`** (`var=6.11%`)<br>跨重启清页真 NVMe **`373,750.70 tok/s`** (`var=7.89%`) | 同 Boot **`400,951.81`** (峰 **`432,766.58`**)<br>跨重启真 NVMe **`388,694.89 tok/s`** |
| **上下文窗口 / `max_tokens` / 单 rank KV** | `1M` / `100k` / `>=12M` | `1M` / `100k` / `10,092,544` | `1M` / `32.08M` (`-8G` 盘 Engram) | **`1,048,576`** / **`100,000` (`200 OK`)** / **`16,405,760`** (`-16G`) | `-14G` 档可达 **`23,170,560` KV tokens/rank** |
| **Engram 驻留与 NVMe 缺页** | 100% RAM (`0` 缺页) | `6 GiB` 缓存（余走 NVMe） | NVMe 查表 (`0.62–2.15 ms`) | **3-head `23.7 GiB/rank` 100% RAM (`disk_reads=0`)** | 全生命周期 `engram_disk_reads == 0` |
| **16 路极限压测八机最低 `MemAvailable`** | `>= 12,000 MiB` | `12,828 – 16,078 MiB` | `~7,100 MiB` (`-8G`) | **1Hz 采样最低 `14,622 MiB`** (`125.4 GB` 节点) | 压测后稳态 `14,802 – 18,664 MiB`，`Swap Δ = 0` |
| **全集群热启动至 `/health=200` 耗时** | 在线快速拉起 | `~190 s` | `~26 s` | **`19.76 s`** | 8 节点 `135` 张 CUDA Graph 秒级装载 |

### 1.3 质量与指令遵循红线全集实测表（`Q1..Q7` 零退化验收）

| 门禁编号 | 验收项目与硬红线标准 | 真机实测结果 | 结论 |
| --- | --- | --- | --- |
| **Q1-A** | `SC1 == SC2` 贪心（`T=0`）双跑逐字节一致 | 散文与代码双跑逐字节 `100%` 恒等（代码命中原版黄金 MD5 `e39b955322`） | **PASS** |
| **Q1-B** | 24 题首词元 `top-logprobs` 自确定性检验 | `24/24` Top-1 严格一致，`max_self_KL = 0.000000 nats` | **PASS** |
| **Q1-C** | `T0` `32/32`（Set B 16 + Set A 16）双跑确定性与事实/数学准度 | `32/32` 双跑自确定性 `100%`；未截断数学/事实准确率 `5/5 (100%)` | **PASS** |
| **Q2-A** | 默认开启思考（流式 SSE & 非流式 JSON） | 流式与非流式默认 `reasoning_content` 均非空且闭合完整 | **PASS** |
| **Q2-B** | `developer` 角色强约束、`response_format` JSON Schema & 温度范围 | `developer` 覆盖指令精确遵循；JSON Schema `100%` 严格合规；`/v1/models` 实测 `temperature: [0.0, 2.0]` 零静默钳制 | **PASS** |
| **Q2-C** | 原生 Rust DSML 工具调用（流式 vs 非流式一致性） | 标准 JSON 参数 + **4 空格缩进**，流式与非流式 `exact_match = True` | **PASS** |
| **Q2-D** | 非视觉请求屏蔽词元 `129264`（`<｜deepseek_image｜>`） | 全套评测与 5.9 万词元长会话中图像特殊词元泄漏次数 `= 0` | **PASS** |
| **Q3** | `4/4` 并发多模态 Vision `image_url` 几何与场景识别 | 4 路并发 `4/4 (100%)` 准确识别（端到端耗时 `0.245 – 0.419 s`） | **PASS** |
| **Q4** | 生产默认 `T=1.0, top_p=1.0, think=on` 代码生成可执行单测 | 独立生成 Python `LRUCache` 并现场执行 5 项边界单元测试 **`5/5 (100%)`** 通过 | **PASS** |
| **Q5** | `240,000` 次蒙特卡洛 TP8 词表分片拒绝采样无偏分布检验 | 总变差距离 **`TV = 0.002565 <= 0.01`**（严格保持目标分布数学无偏） | **PASS** |
| **Q6-524k** | `524k` 加盐真冷（`cached_tokens == 0`）10%/50%/90% 三针大海捞针 | `prompt_tokens = 527,443..528,417`、`cached = 0`，三针 **`3/3 (100%)`**，冷速 **`16,084–16,261 tok/s`** (`TTFT 32.44 s`) | **PASS** |
| **Q6-600k** | `600k` 加盐真冷（`cached_tokens == 0`）10%/50%/90% 三针大海捞针 | `prompt_tokens = 602,720..603,854`、`cached = 0`，三针 **`3/3 (100%)`**，冷速 **`16,082–16,135 tok/s`** (`TTFT 37.38 s`) | **PASS** |
| **Q7** | `4×4` 多轮 DSML 工具长会话 + `>= 50,000` 混合词元压力（含 `file_server`、`default=`、`MISSING` 边界词） | `16/16` 工具轮次 `tool_json_errors = 0`；累计输出 `55,570–59,285` 中/英/代码/SHA256 词元，**日文假名 `= 0`、`U+FFFD` 乱码 `= 0`** | **PASS** |

### 1.4 关键优化项真机消融实验（Ablation Study）

| 消融对照项 | 优化前 / 对照组实测表现 | 本方案补丁后实测表现 | 物理与架构根因 |
| --- | --- | --- | --- |
| **RoCE 传输模式** | `--roce-switch-only`：长 Prefill 产生 `~190,000` 次 `packet_seq_err` / `~150,000` 次 `roce_adp_retrans`，冷 Prefill 跌至 **`5.5k–6.3k tok/s`** | `--roce-proxy` + `32 KiB` TwoShot + `256 KiB` L2 异步弹跳环：RDMA 重传 **`= 0`**，冷 Prefill 跃升 **`2.7×`** 至 **`15.4k–16.3k tok/s`** | 消除 8×7 全扇出对 CRS812 交换机端口缓冲的微突发冲击，Phase-1 投递 WQE 后即放行 GPU 计算 |
| **TwoShot 阈值 (`32 KiB` vs `72 KiB`)** | 阈值抬至 `72 KiB`（令 `64 KiB` 的 `C1` 走 OneShot）：`C1` 单步耗时退化至 `22.75 ms`，`C1` 跌至 **`115.99 tok/s`** | 锁定 `B12X_ROCE_PIPE_THRESHOLD=32768`（`32 KiB`）：`C1` 单步耗时 **`21.75 ms`**，稳态 **`134.81 tok/s`** | OneShot 每步产生 `420 KiB/rank` 瞬时汇聚排队，反不如 L2 驻留异步 TwoShot |
| **草稿采样与 `C1` 验证图** | 默认全程 `T=1.0` 草稿 + `alpha=0.85` 在随机哈希输出后误钳制 `P=3..4` 并在多图间抖动（`+0.5 ms/step`） | 导出期 `tau_s=[0.88..0.65]` 无偏重要性采样 + `active_n=1` 锁单张 `P=6` Graph (`a1=0.15`)：**`C1 = 134.81 tok/s`** | 降低深层草稿步方差提升接受长度 $L$，同时保持目标拒绝校验 `(p_target, q_draft(tau_s))` 100% 无偏 |
| **短提示微前缀快照开销** | `<BOS>` 偶然匹配 1~2 token 亦触发 `restore_checkpoint` 与微图切分，`C8/C16` 波次多出 18–25 次微图发射 | 非贪心 `< 1024` tok 跳过微拆分与 NVMe 刷盘（100% 保留 `T=0` Anchor 与 `>=1024` tok 缓存）：**`C8=328.56 / C16=425.12 tok/s`** | 消除短并发波次中的无效图切换与后台 I/O 干扰 |

---

## 二、系统拓扑与 GB10 单机资源布局

```mermaid
flowchart LR
    Client["OpenAI 兼容客户端 / Agent 集群"] --> Head["Rank 0 Controller (spark-01)<br/>仅绑定内网 VIP:8888<br/>Helios Rust 调度器 + 原生 DSML 前端"]

    subgraph Fabric["MikroTik CRS812 200GbE 交换网 (双轨 RoCEv2)"]
        SW["Rail 0: 10.100.24.1..8/24<br/>Rail 1: 10.100.25.1..8/24<br/>TwoShot 32KiB + 256KiB L2 Async Proxy"]
    end

    Head <--> SW
    SW <--> Peers["Rank 1..7 (spark-02..08)<br/>GB10 SM121 · 2200 MHz 锁频<br/>flare-agent (MLX5_SINGLE_THREADED=1)"]

    subgraph NodeBudget["单台 GB10 资源与 10× Cortex-X925 大核隔离 (--memory-limit=-16G)"]
        MEM["模型分片 + 135 张静态 CUDA Graph: ~45.8 GiB<br/>3-Head Engram 表 100% RAM 常驻: 23.7 GiB (0 盘读)<br/>常驻 GPU KV 池: 16,405,760 tokens/rank<br/>本地 NVMe 前缀缓存: 100 GiB (跨重启持久化)<br/>OS + UMA 硬保底裕度: 16.0 GiB (极限压测最低 ≥14,622 MiB)"]
        CPU["CPU 16: ConnectX-7 mlx5 网卡硬中断<br/>CPU 18: flare-roce 独占轮询<br/>CPU 19: flare-model | CPU 17: cuda-EvtHandlr<br/>CPU 15/9: flare-engram | CPU 5..8: 调度与 HTTP"]
    end
```

---

## 三、七项核心底层技术突破说明（对应 `patches/`）

1. **双轨 `--roce-proxy` + `256 KiB` L2 驻留异步弹跳环（`patches/01` `roce_proxy.c` & `patches/03` `_roce_proxy.c`）**
   - 导出期固定 `B12X_ROCE_PIPE_THRESHOLD=32768`，让 `>= 32 KiB` 的集合通信统一走 `ReduceScatter + AllGather` 双阶段流水。
   - Phase-0 保持零拷贝硬件 DMA；Phase-1（及纯 `GatherShards`）将本节点 `1/8` 分片拷入常驻 Cortex-X925 L2 缓存的 `16 × 16 KiB = 256 KiB` 循环弹跳槽，投递 7 个 RDMA Write WQE 后**立即写回 `CTRL_PIPE_DONE` 放行 GPU**，并通过单调递增的 `posted_ops` 槽位门栏（`drain_until_posted`）杜绝槽位复用数据竞争，小包自动尝试 `{128, 64, 32, 16}` 字节内联发送。
2. **数学严格无偏的草稿提议温度阶梯 `tau_s` + 分并发档位 `LiveSchedTune`（`patches/02` `vocabulary_sampling.py` & `patches/01` `rounds.rs`）**
   - 5 步草稿采用递减提议温度 `tau_s = [0.88, 0.82, 0.76, 0.70, 0.65]` 并配合 GPU 因果置信度早停门（`min_survival=0.10, min_step_confidence=0.15`），目标模型 `lm_head` 仍严格按请求温度 `T` 对同一 `q_draft(tau_s)` 执行重要性拒绝采样（24 万次蒙特卡洛实测 `TV = 0.002565`）。
   - 在 `rounds.rs` 编译固化最优并发分档：`active_n=1` 锁单张 `P=6 (1+5)` 验证图与 `a1=0.15`；`active_n=2` 锁 `c2_p=(7,9), a2=0.55`；`active_n=3..4` 锁 GB10 内存带宽最优拐点 `c4_p=(10,14), a4=0.75`；`active_n>=5` 用 `a8=0.90`。亦可通过环境变量 `FLARE_SCHED_TUNE_CONF` 指向热调参文件按 250ms 周期动态覆写。
3. **非贪心短提示（`< 1024` tok）快车道（`patches/01` `scheduler.rs` & `checkpoints.rs`）**
   - 跳过匹配 `< 8` tokens 的偶然 `<BOS>` 恢复；对 `!request.greedy && prompt_tokens < 1024` 跳过预填充切块与 NVMe 快照刷盘，同时 100% 保留 `T=0` 贪心 GPU `Anchor` 锚点确定性路径与 `>= 1024` tokens 的长上下文 GPU+NVMe 缓存。
4. **路由与共享专家 `288 -> 320`（`UE8M0 scale=127`）0-ULP 对称零填充（`patches/02` `weights.py` / `recipe.py`）**
   - `DeepSeek-V4.1` 的 `moe_intermediate_size = 2304`，TP8 单分片 `288` 不满足 `64` 对齐。补丁对称补 32 个零通道至 `320`（`320 % 128 == 64`，直接命中 `b12x` `n64_tail` 高效核），填充区指数尺度填 `127`（$2^0 = 1.0$），$\text{SwiGLU}(0,0) \times 0 \equiv 0.0$（0-ULP 数学恒等），并启用 `--expert-scale-compression native` 省去运行期 1-bit CSF 解包开销。
5. **修复原版 `deepseek41` 配方静默锁死 `temperature=1.0` 缺陷（`patches/01` `helios/src/server/config.rs`）**
   - 当 Core 未显式声明 `sampling_ranges.temperature` 时自动开放 `[0.0, max(default, 2.0)]`，并在 `runtime.rs` 对 `temperature <= 1e-3` 自动绑定严格 `greedy` 执行路径，完美兼容 Agent / 代码生成 / JSON 提取的 `T=0..0.3` 低温指令遵循诉求。
6. **10× Cortex-X925 大核硬件级隔离 + `MLX5_SINGLE_THREADED=1`**
   - 关闭 `irqbalance` 并将 `mlx5` 网卡硬中断固定在 `CPU 16`；`flare-agent.service` 开启 `MLX5_SINGLE_THREADED=1` 消除 `libmlx5` 门铃自旋锁；运行时将 `flare-roce`（`CPU 18`）、`flare-model`（`CPU 19`）、`cuda-EvtHandlr`（`CPU 17`）、`flare-engram`（`CPU 15/9`）与 HTTP/调度（`CPU 5..8`）全部钉在 `3.90 GHz` X925 大核簇。
7. **PyTorch `2.14.1` C++ `_cuda_memorySnapshot` 引用计数窃取修复（`patches/apply_pytorch214_memory_snapshot_fix.py`）**
   - 规避导出期 PyTorch `2.14.1` 向 C++ `_cuda_memorySnapshot` 传入非永生（`>256`）`PyLong` `mempool_id` 时的借用引用计数崩溃，改为恒传永生元组 `(0, 0, include_traces)` 并在 Python 侧按 `segment_pool_id` 过滤。

---

## 四、从 0 开始完整复现指南（Step-by-Step Guide）

### 目录结构一览

```text
.
├── README.md                                        # 中文完整部署方案与实测基准
├── README_EN.md                                     # 英文技术概览与复现指引
├── patches/
│   ├── 01-hyperflare-inference-7b9d84df.patch       # Helios/Ignition RoCE 弹跳环、调度器与温度范围补丁
│   ├── 02-hyperflare-recipes-3cb90ec9.patch         # TP8 解锁、288->320 0-ULP 填充与无偏 tau_s 补丁
│   ├── 03-flashinfer-1a4ac8ba.patch                 # b12x RoCEnante PIPE_THRESHOLD 与异步弹跳环补丁
│   └── apply_pytorch214_memory_snapshot_fix.py      # PyTorch 2.14.1 导出环境 memory_snapshot 修复脚本
├── systemd/
│   ├── gb10-clock-cap.service                       # 300-2200 MHz 锁频守护单元
│   ├── gb10-mlx5-irq-pin.service                    # ConnectX-7 mlx5 硬中断绑核 (CPU 16) 单元
│   ├── gb10-uma-sentinel.service                    # 1024 MiB UMA 硬保底与 CPU 深睡眠关闭守护单元
│   └── flare-agent.service                          # 用户级 Orbit Agent 服务 (含 MLX5_SINGLE_THREADED=1)
└── scripts/
    ├── cluster.env.example                          # 集群 IP、目录与锁定 Commit 环境变量模板
    ├── 01_setup_host_guardrails.sh                  # 一键部署 8 机硬件护栏与系统限额
    ├── 02_build_and_distribute.sh                   # 一键拉取基线、打补丁、编译二进制并分发 8 机
    ├── 03_prepare_model_dir.sh                      # 零拷贝硬链接组装导出模型目录
    ├── 04_init_orbit_cluster.sh                     # 生成本地信任签名密钥并配对 8 节点 Orbit 集群
    ├── 05_export_tp8_core.sh                        # 清页缓存并执行 Ignition TP8 BF16-MLA Core 导出
    ├── 06_start_prod_and_warmup.sh                  # ~20s 拉起生产服务 + 4s 贪心阶梯暖机 + 接口核验
    ├── host/
    │   ├── pin_mlx5_irqs.sh
    │   └── uma_sentinel_keeper.sh
    └── bench/
        ├── bench_tp8_perf_gates.py                  # 同 Boot 性能门禁压测脚本 (Decode / Cold Prefill / Cache)
        └── verify_quality_redlines.py               # 质量与指令遵循红线验收套件 (Q1..Q5/Q7 核心门禁)
```

### Step 0：前置网络与环境准备

1. **系统与驱动要求**：8 台 NVIDIA GB10（ARM64 `aarch64` Ubuntu 24.04+），已安装匹配 CUDA 13.2 的 NVIDIA 驱动、Rust 工具链（`rustup` stable `1.85+`）、`uv` 包管理器以及 RDMA 用户态库（`rdma-core`、`libibverbs-dev`、`libmlx5-1`）。
2. **网络规划**：
   - 管理网（千兆/万兆）：`spark-01..08` 之间配置当前用户免密 SSH；
   - 高速计算网（200GbE 交换机双轨 RoCEv2）：每台 GB10 的两个 ConnectX-7 端口分别配置 `10.100.24.<1..8>/24`（Rail 0）与 `10.100.25.<1..8>/24`（Rail 1），交换机侧开启 RoCEv2 无损队列（PFC / ECN）。
3. **填写集群环境变量**（在 Rank 0 `spark-01` 上操作）：
   ```bash
   cp scripts/cluster.env.example scripts/cluster.env
   vim scripts/cluster.env   # 按实际环境修改 NODES、SERVE_HOST 与 BASE_MODEL_DIR
   ```

### Step 1：八机一键部署硬件护栏（锁频、UMA 保底、深睡眠关闭与 IRQ 绑核）

```bash
bash scripts/01_setup_host_guardrails.sh
```
> 完成后可在任一节点验证：`systemctl is-active gb10-clock-cap gb10-mlx5-irq-pin gb10-uma-sentinel` 均输出 `active`。

### Step 2：拉取锁定基线、打入三大补丁、编译并分发 `flare` 二进制

```bash
bash scripts/02_build_and_distribute.sh
```
该脚本将自动完成：
1. 检出经全量红线验证的精确上游提交：
   - `NVIDIA/hyperflare-inference` @ `7b9d84dfdc9fbef44e18d64b60164a4fea551cca`
   - `local-inference-lab/hyperflare-recipes` @ `3cb90ec93f4a56bafef59f454ffe256ceada71c4`
   - `local-inference-lab/flashinfer` @ `1a4ac8ba664f46850a423932ea0b1153d274856e`
2. 校验并应用 `patches/01..03.patch`；
3. `cargo build --release -p flare-cli --bin flare` 编译自包含 `flare` 二进制；
4. 构建 `hyperflare-recipes/.venv`（CUDA 13.2 PyTorch `2.14.1`）并自动打入 `apply_pytorch214_memory_snapshot_fix.py`；
5. 将同一 `flare` 二进制与 `flare-agent.service` 推送至 8 台主机并启动用户级守护进程。

### Step 3：准备模型权重目录（零拷贝硬链接）

确保 8 台机器本地 NVMe 均已存放原版 `MoonMath-ai/DeepSeek-V4.1-Flash-1017-uncensored`（rev `bec0742e10fec66d20436a78ffa22a193ec9021c`）。若有在 BF16-MLA 同分布下训练的自定义 3 层 MTP 草稿头分片（`model-00044..00046-of-00048.safetensors`），可在 `scripts/cluster.env` 中设置 `CUSTOM_MTP_DIR`，否则留空直接使用原包自带 MTP 分片：

```bash
bash scripts/03_prepare_model_dir.sh
```

### Step 4：生成本地签名信任密钥并配对 8 节点 Orbit 集群

```bash
bash scripts/04_init_orbit_cluster.sh
```
> 正常输出：`flare orbit status --cluster sparks8` 显示 8/8 节点在线就绪。

### Step 5：导出并签名 TP8 BF16-MLA Core（仅首次或改图参数时执行）

```bash
bash scripts/05_export_tp8_core.sh
```
核心导出参数解析：
- `B12X_MHC_PDL=1 B12X_ROCE_PIPE_THRESHOLD=32768`：启用 Programmatic Dependent Launch 与 `32 KiB` TwoShot RoCE 阈值；
- `--ranks 8 --mla-compute-mode bf16`：8 路张量并行 + 无损 BF16 MLA；
- `--mtp-draft-tokens 5 --mtp-only --speculative-token-capacity 256 --speculative-graph-budget 80`：编译 135 张静态 CUDA Graph；
- `--prefill-chunk-size 16384 --image-concurrency 4 --expert-scale-compression native --vocabulary-parallel-sampling --row-shard-prefill --row-shard-attention`。

> **低流式抖动可选旋钮**：在 2 路流式解码并发叠加 `>1,000,000` 真冷 Prefill 冲击的极端场景下，`16384` 预填充块的单图物理执行耗时约 `1.02 s`（旁路流式 `max_gap ≈ 1.68 s`）。若业务要求极端并发冷冲击下流式 `max_gap < 1.0 s`，只需将 `05_export_tp8_core.sh` 中的 `--prefill-chunk-size` 改为 `8192` 另导一枚低抖动 Core（约以 `~8%` 冷 Prefill 吞吐换取单块耗时减半至 `~0.52 s`）。

### Step 6：一键拉起生产服务与 4 秒贪心阶梯暖机

```bash
bash scripts/06_start_prod_and_warmup.sh
```
- 全集群约 **`19.8 s`** 即返回 `/health = 200`；
- 脚本内置 **4 秒贪心预填充阶梯暖机**（`32..14000` 词级阶梯，`temperature=0, max_tokens=1`），确保 Helios 耗时目录完成首次标定，使冷启动后第 1 条 `T=0` 请求即满足 `SC1 == SC2` 逐字节 100% 确定一致；
- 脚本末尾自动校验监听套接字（严格绑定内网 IP，绝不暴露 `0.0.0.0`）以及 `/v1/models` 中的 `temperature: [0.0, 2.0]` 范围。

### Step 7：运行质量红线与同 Boot 性能验收套件

```bash
# 1. 运行质量与指令遵循红线验收 (Q1 确定性 / Q2 Developer+JSON Schema+DSML / Q4 LRU 单测 / Q5 24万次无偏采样)
python3 scripts/bench/verify_quality_redlines.py \
  --base-url "http://${SERVE_HOST}:${SERVE_PORT}" \
  --api-key "$(cat ~/.v41-apikey)" \
  --model "${SERVED_MODEL_NAME}"

# 2. 运行同 Boot 性能门禁压测 (C1..C16 无共享前缀解码 + 64k..524k 真冷 Prefill + 131k 前缀缓存命中)
python3 scripts/bench/bench_tp8_perf_gates.py \
  --base-url "http://${SERVE_HOST}:${SERVE_PORT}" \
  --api-key "$(cat ~/.v41-apikey)" \
  --model "${SERVED_MODEL_NAME}"
```

---

## 五、日常运维速查

```bash
# 查看集群与在线服务状态
~/flare/bin/flare orbit status --cluster sparks8

# 优雅停止服务（自动触发最长 90s 的 NVMe 前缀缓存排空落盘）
~/flare/bin/flare orbit stop --cluster sparks8 dsv41-tp8-flare

# 检查八机实时 UMA 可用内存与锁频状态
for n in spark-0{1..8}; do
  ssh "$n" "echo -n '$n: '; awk '/MemAvailable/ {printf \"MemAvail=%.0f MiB | \", \$2/1024}' /proc/meminfo; nvidia-smi --query-gpu=clocks.current.graphics --format=csv,noheader"
done
```

---

## 致谢与许可证

- 推理运行时与配方生态基于 [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)、[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes) 与 [local-inference-lab/flashinfer](https://github.com/local-inference-lab/flashinfer)。
- 基础模型权重来自 `MoonMath-ai/DeepSeek-V4.1-Flash-1017-uncensored`；对照列中的社区 TP4 参考数据引自 `JMNI-Labs/DeepSeek-V4.1-Flash-1017-WARMIND-FLARE-GB10` 公开模型卡。
- 本仓库原创的部署脚本、服务单元、评测工具、文档及补丁中的原创改动采用 [Banthropic 1.0](LICENSE.zh-CN.txt)。补丁内的上游代码仍适用原许可，详见 [NOTICE.md](NOTICE.md)。
