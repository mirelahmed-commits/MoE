# Results summary (sanitized)

Source of every number: `summary.json` in this folder, which was extracted from saved run artifacts. Raw logs, prompts, per-request
records and run identifiers are not published. All runs used one L40S GPU (g6e.2xlarge) and the same pinned INT4 Qwen4-35B-A3B checkpoint.
Cost uses a third-party price of $2.269/h for the GPU instance; it was not read from AWS.

**Targets (set before the runs):** p95 time to first token (TTFT) ≤ 3 s, p95 inter-token latency (ITL) ≤ 150 ms, zero errors.

> **Read first.** The four experiments below are different configurations. Their numbers must not be combined. In particular, the
> **31% peak-VRAM reduction** (experiment B) and the **145 ms p95 ITL** (experiment C) come from different cache settings, and no single
> configuration has both a large VRAM reduction and latency within the targets.

## A. One offloaded layer (layer 0), S3-backed, equal total VRAM budget
| | resident | cached (layer 0) |
|---|---|---|
| KV capacity (tokens) | 572,179 | 579,111 (+1.2%) |
| peak VRAM (MiB) | 44,477 | 44,367 |
| sustained 60 min: concurrency | 64 | 4 |
| output tokens/s | 694.5 | 30.9 |
| p95 request latency | 5.97 s | 9.0 s |
| $ per 1M output tokens (GPU time, third-party price) | 0.91 | 20.62 |
| quality, 40 fixed questions | 37/40 | 38/40 |

Reclaimed memory bought +1.2% KV and no usable capacity. At that point misses were served from S3 (490,332 GETs per 1M output tokens).

## B. All 40 layers cached, 64 GPU slots per layer, write-back host tier (first all-layer pilot)
Both arms used the same KV allocation (16,384 MiB, 706,087 tokens).

| | resident | cached |
|---|---|---|
| peak VRAM (MiB) | 41,009 | 28,277 |

- **Peak VRAM was 12,732 MiB (31.05%) lower at fixed KV.**
- **This configuration did not meet the latency targets** at the lowest offered rate (25 requests): p95 TTFT 95.7 s, p95 ITL 1,640 ms, one timeout.
- Per generated token: 130 GPU misses, 219 MiB host→GPU, and 219 MiB GPU→host write-back (every eviction wrote the weights back).

## C. All 40 layers cached, host RAM authoritative (no write-backs), 224 and 192 slots per layer
Reference arm = resident, KV 16,384 MiB. Cached arms received that KV **plus** the memory their freed slots were expected to return,
so they are **not** equal-VRAM comparisons (see caveats).

| | resident | 224 slots | 192 slots |
|---|---|---|---|
| KV allocation (MiB) / usable KV tokens | 16,384 / 706,087 | 18,032 / 776,979 | 20,192 / 870,557 |
| idle VRAM vs resident (MiB) | 0 | **+968** | **+280** |
| non-KV VRAM actually reclaimed (expected) | n/a | 680 (2,160) | 3,528 (4,320) |
| p95 TTFT | 1.71 s | **3.26 s (miss)** | **5.76 s (miss)** |
| p95 ITL | 82 ms | **145 ms (pass)** | **151 ms (miss)** |
| errors | 0 | 0 | 0 |
| offered / completed req/s (wall) | 0.104 / 0.069 | 0.104 / 0.063 | 0.104 / 0.063 |
| misses per generated token / host→GPU MiB per token | n/a | 1 / 2 | 12 / 20 |
| weight write-backs / steady-state S3 GETs | n/a | 0 / 0 | 0 / 0 |
| container RSS / MemAvailable (GiB) | 31.3 / 36.3 | 42.9 / 20.1 | 40.7 / 20.2 |

Prefill vs decode (same low-rate window):

| | prefill misses (hit rate) | decode misses (hit rate) | copy GPU s (prefill / decode) | compute-stream wait s | slot-reuse waits |
|---|---|---|---|---|---|
| 224 slots | 15,567 (97.7%) | 6,978 (99.8%) | 2.2 / 1.1 | 1.4 / 0.3 | 238 prefill, 0 decode |
| 192 slots | 131,006 (80.5%) | 47,556 (98.8%) | 18.3 / 7.4 | 14.5 / 2.7 | 2,625 prefill, 0 decode |

All 40 layers executed through the cache with per-layer kernel parity passing, and the host store was bit-identical to the resident weights on every layer.

KV-bound traffic ladder (run for the resident arm only; both cached arms failed the low-rate targets, so the gate skipped them):

| offered req/s | finished req/s | p95 TTFT | p95 ITL | peak KV use |
|---|---|---|---|---|
| 0.856 | 0.411 | 3.13 s | 162 ms | 0.68 |
| 1.567 | 0.978 | 13.57 s | 164 ms | 1.00 |
| 3.356 | 1.044 | 205.6 s | 163 ms | 1.00 |

## D. Offload with the saved VRAM reinvested in KV (224 slots, tight KV budget, long-context workload)
Question: does the memory offload frees turn into more qualifying traffic? Same L40S, same pinned checkpoint, same long-context prompts
(about 8 to 31k tokens, mean about 14k) and the same seeded arrival ladder in every arm; targets p95 TTFT <= 3 s, p95 ITL <= 150 ms, zero
errors. The total VRAM ceiling is the tight resident arm (weights + 2 GiB KV). The reinvestment arm gets 2,048 MiB + the **measured**
reclaimed VRAM - a 256 MiB margin. Proof first: the resident arms showed the workload is memory-bound (2 GiB KV vs 16 GiB KV, below).

| | resident, tight KV | offload, fixed KV | offload, **reinvested KV** |
|---|---|---|---|
| slots per layer | 256 | 224 | 224 |
| KV allocation (MiB) / tokens | 2,048 / 87,906 | 2,048 / 87,906 | **2,448 / 104,920 (+19%)** |
| non-KV VRAM reclaimed vs resident | n/a | 656 MiB | 656 MiB (reinvested) |
| idle VRAM vs the resident budget | 0 | 656 MiB under | **696 MiB under** |
| lightest rung (7 requests): p95 TTFT / p95 ITL | 1.26 s / 81 ms (pass) | 2.47 s / 175 ms (fail) | 2.51 s / **231 ms (fail; target 150 ms)** |
| 0.15 req/s: p95 TTFT / queue max | 59 s / 18 | 118 s / 24 | **81 s / 16** |
| 0.20 req/s: failed or timed out (of 28) | 0 | 9 | **1** |
| 0.25 req/s: finished (of 29) | 15 | 2 | 6 |
| qualifying rung | 0.058 req/s, 18.8 tok/s | **none** | **none** |
| quality: short / needle | 38/40, 12/12 | 38/40, 12/12 | 37/40, 12/12 |

- **Queue 24 → 16 at 0.15 req/s and failures 9 → 1 at 0.20 req/s are reinvested-KV offload vs. fixed-KV offload.** They are not comparisons against resident, which had a queue of 18 and 0 failures at those rungs.
- **Reinvesting helped the queue and not the latency.** The p95 inter-token latency at the lightest rung was 231 ms, worse than fixed-KV offload (175 ms) and above the 150 ms target, so neither offload arm qualified on any rung.
- **Memory-bound proof (resident):** 16 GiB KV qualified up to 0.33 req/s (137.7 output tok/s, p95 inter-token 146 ms); 2 GiB KV qualified at 0.058 req/s (18.8 tok/s) and at 0.15 req/s had KV 97% full with a queue of 18 and a 59 s p95 TTFT. The 16 GiB figures come from a separate session on another instance of the same GPU type.
- **Business number (measured):** best resident, 137.7 qualifying output tok/s at about $4.58 per 1M output tokens (third-party price $2.269/h plus storage and IPv4). Offload qualified on no rung, so it has no qualifying throughput and no cost per qualifying token at this budget.
- **Projection (arithmetic, not measured):** serving the demand of 100 resident GPUs with 30% headroom takes 130 of them, about $215k per month at the third-party price. Not computed for offload (nothing qualified).
- **Sample size:** the rungs held 7, 23, 28, 29, 36 and 40 requests, so the lightest rung's p95 is over 7 requests. One run per arm; 656 MiB reclaimed here versus 680 and 1,092 MiB in other sessions shows session-to-session variation.
- **Cache checks passed** on these arms: all 40 layers executed through the cache with kernel parity, zero weight write-backs, zero S3 reads in the measurement windows, host store complete.

## Caveats
- **First token:** no all-layer cached configuration met the p95 TTFT target. The best (224 slots) was 3.26 s against 3 s, and prefill carries most of the misses. Each arm had 25 requests, so the p95 is interpolated between the second- and third-slowest requests and is noisy.
- **Unequal VRAM:** in C the cached arms ended above the resident reference (+968 MiB and +280 MiB idle). The freed slots returned less memory than computed, so the extra KV (+10% and +23% tokens) is not an equal-VRAM gain.
- **Single run per arm**, one GPU, one instance type, short windows (90 s ladder rungs, 240 s low-rate stage). No variance estimate, no sustained or drift test for the all-layer cache.
- **Quality** was scored only for experiment A (layer 0). For all 40 layers only per-layer numerical parity was checked.
- A report-side counter for the one-time host-store fill read 0 in the saved run record; the plugin log and the host-complete checks show the store was filled. The fill takes about 2.7 s per layer.

## Not demonstrated
The MIG question (can offload let two replicas share one H100 through real MIG slices) was **not tested**: no p5.4xlarge capacity was available.
Fleet savings are **not** demonstrated. No configuration both met the latency targets and returned enough memory to change capacity or
cost: A projected about 22x the GPUs at equal demand, B and the 192-slot arm of C missed the targets, and the 224-slot arm of C missed TTFT
and used more VRAM than the reference. The test of whether freed memory serves more traffic at lower cost was therefore not run.
