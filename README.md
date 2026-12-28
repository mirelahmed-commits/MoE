# moe-lab

An experiment in serving a Mixture-of-Experts LLM with **its expert weights cached instead of fully resident on the GPU**, to see whether
the freed VRAM can be turned into more serving capacity or lower cost.

Model: Qwen4-35B-A3B, INT4 (compressed-tensors, Marlin kernels), served by vLLM on one NVIDIA L40S (AWS `g6e.2xlarge`, about 46 GB).
All 40 decoder layers are routed-MoE (256 experts each, top-8), and only 10 of the 40 use full attention, so KV cache per token is small.

## Headline results (different configurations: do not combine)
| Result | Configuration it came from | What it does **not** show |
|---|---|---|
| **Peak VRAM −31% (41,009 → 28,277 MiB) at fixed KV** (16,384 MiB, 706,087 tokens in both arms) | 64 GPU slots per layer, write-back host tier | That configuration missed the latency targets by a wide margin: p95 TTFT 95.7 s, p95 inter-token 1,640 ms, one timeout |
| **p95 inter-token latency 145 ms** (target ≤ 150 ms) | 224 slots per layer, host RAM authoritative, no write-backs | It missed the TTFT target (3.26 s vs ≤ 3 s) and used **more** VRAM than the resident reference (+968 MiB idle), so there is no VRAM reduction in that configuration |

- **Reinvested-KV test (measured; 224 slots, tight 2 GiB KV budget, long-context workload):** offload reclaimed **656 MiB outside KV**, which was reinvested as extra KV: **87,906 → 104,920 KV tokens (+19%)**, with total VRAM 696 MiB *under* the resident budget. Against **fixed-KV offload** (same slots, no reinvestment) it cut the queue **24 → 16 at 0.15 req/s** and failures **9 → 1 at 0.20 req/s**. It still missed the latency target: **p95 inter-token 231 ms against 150 ms** at the lightest rung, and no rung qualified. The resident 2 GiB arm qualified at 0.058 req/s. The queue and failure comparisons are *reinvested-KV offload vs. fixed-KV offload*, not vs. resident. Rungs held 7 to 40 requests, so the p95 values are noisy. Details: [results-public/SUMMARY.md](results-public/SUMMARY.md), section D.
- **First token.** No all-layer cached configuration met p95 TTFT ≤ 3 s. Prefill dominates the misses: at 224 slots, 15,567 prefill misses vs 6,978 decode misses; at 192 slots, 131,006 vs 47,556.
- **Unequal VRAM.** In the slot pilot the cached arms were given extra KV based on the memory their freed slots were *expected* to return. Less came back (680 MiB of an expected 2,160 MiB at 224 slots), so those arms ended above the resident reference. Their larger KV capacity (+10%, +23% tokens) is not an equal-VRAM gain.
- **Fleet savings were not demonstrated.** No configuration both met the latency targets and freed enough memory to change capacity or cost. The test of whether freed memory serves more traffic at lower cost was never run, because neither candidate passed the low-rate gate.
- Each arm ran once on one GPU with 25 requests in the latency window, so p95 values are noisy and there is no variance estimate. Full tables and caveats: [results-public/SUMMARY.md](results-public/SUMMARY.md) and [results-public/summary.json](results-public/summary.json).

## Architecture
![Three-tier expert cache: S3 startup staging, pinned host RAM, GPU slots](docs/architecture.svg)

```
Operator ──SSM──► CPU driver (JMeter + open-loop load runner + orchestrator) ──private IP :8080──► GPU worker
                                                                                      lab proxy ─► vLLM + lab_expertcache plugin
S3 bucket:  experts/v1/layer_000..039/*.safetensors   (10,240 per-expert shards, 1.69 MiB each, manifest-hashed)
            lab/lab_bundle.tgz (code)   results/<run id>/ (evidence)
```
Three tiers per MoE layer, 256 experts each (the tested slot counts were 192 and 224; the earlier 64-slot pilot used a write-back host tier):
1. **S3 (startup staging only)**: immutable per-expert shards, checksummed against a manifest. Read once at startup to fill host RAM. **Zero S3 reads were observed during steady-state inference** in every valid host-authoritative measurement window.
2. **Host RAM**: with the `authoritative` policy, pinned memory holds **all** experts for all 40 layers (16.88 GiB), filled once at startup and never modified. Evicting a GPU slot just forgets it; nothing is written back.
3. **GPU slots**: a configurable number of kernel-ready expert slots per layer. A miss is a grouped host→GPU copy on a dedicated copy stream. CUDA events order it against compute: the copy waits for the slot's last kernel, and compute waits for the copy. There are no per-expert synchronizations.

The older `victim` policy kept only evicted experts in host RAM and had to write each one back on eviction (219 MiB per generated token in the 64-slot pilot).

The plugin (`expertcache/offload_plugin.py`) fails closed. The engine refuses to start or the request raises unless these hold: shard checksums match the manifest, the host store is bit-identical to the resident weights, slots alias correctly, resident expert tensors were actually released, per-layer kernel output matches the resident kernel, and, in all-layer mode, every one of the 40 layers was built and executed through the cache. In the saved pilots all 40 layers passed these gates.

The load generator (`jmeter/allayer_run.py`) is open-loop: arrivals follow a seeded Poisson schedule regardless of completions, so offered and completed rates can diverge and queueing shows up honestly. It records TTFT, per-chunk inter-token gaps and lateness, and samples vLLM metrics and GPU memory at 1 Hz.

## Repository layout
| Path | Contents |
|---|---|
| `expertcache/` | cache, shard export/verification, vLLM plugin, unit tests |
| `jmeter/` | benchmark orchestrator (`bench.py`), VRAM-to-compute pilot (`vram_bench.py`), MIG packing pilot (`mig_bench.py`, not yet run on real MIG hardware), workload builders, open-loop runner, pass/fail checks |
| `ops/` | worker admin endpoints (including MIG and multi-replica control in `mig_admin.py`), GO/NO-GO verification, offline orchestration tests, run watcher |
| `analysis/` | report generators (`vram_report.py`, `slots_report.py`, `kvcap_report.py`, `bench_report.py`, ...) |
| `terraform/qwen4-moe/` | bucket, security groups, GPU worker and CPU driver with auto-termination |
| `scripts/` | staging, bundle build, result pull, safe teardown, IAM rendering, `check_release.py` |
| `iam/` | placeholder-only IAM policy examples |
| `loadgen/` | optional local load-generation dashboard |
| `docs/` | [REPRODUCE.md](docs/REPRODUCE.md), earlier layer-0 runbooks, fleet-economics method |
| `results-public/` | sanitized summary of what was measured |

## Reproducing
Start with [docs/REPRODUCE.md](docs/REPRODUCE.md). Configuration lives in two git-ignored files created from the examples:
`terraform/qwen4-moe/terraform.tfvars` (from `terraform.tfvars.example`) and `local/env.sh` (from `config.env.example`). No account, bucket,
VPC, subnet or AMI value is hardcoded. `python3 scripts/check_release.py --config` checks, offline, that the examples, Terraform variables,
scripts and docs agree. Running the pilots creates billable AWS resources (a `g6e.2xlarge` worker plus a small CPU driver) that terminate
themselves at a time cap you set; the measured slot pilot took about an hour at a third-party price of $2.269/h for the GPU instance.

## What was measured
1. **One offloaded layer, S3-backed, equal VRAM budget.** The freed memory bought +1.2% KV tokens and no usable capacity. Sustained throughput per GPU was 30.9 vs 694.5 output tokens/s (about 22x the GPUs projected at equal demand).
2. **All 40 layers, 64 slots, write-back policy.** −31% peak VRAM at fixed KV, with latency far outside the targets.
3. **All 40 layers, host RAM authoritative, 224 and 192 slots.** Zero weight write-backs and zero steady-state S3 reads; misses per generated token fell from 130 to 1 (224 slots) and 12 (192 slots); 224 slots met the inter-token target and missed first-token latency; 192 slots missed both.
4. **All 40 layers, 224 slots, saved VRAM reinvested as KV (long-context workload, tight 2 GiB KV budget).** Reclaimed 656 MiB outside KV and reinvested it: +19% KV tokens, a shorter queue and fewer failures than fixed-KV offload at 0.15 and 0.20 req/s, but p95 inter-token latency of 231 ms against the 150 ms target, so it qualified on no rung. The resident arm at the same KV budget qualified at 0.058 req/s (18.8 tok/s); the full 16 GiB resident arm qualified at 0.33 req/s (137.7 tok/s, about $4.58 per million output tokens at the third-party price, measured in a separate session on another instance of the same GPU type).

**Measured vs. projected.** Everything in this list is measured on one GPU. The only projection is fleet arithmetic (for example, 130 resident GPUs would serve what 100 serve at 30% headroom, about $215k per month at the third-party price). It is not computed for offload because no offload arm qualified. **Fleet savings were not demonstrated.**

Numbers marked as projections (fleet size, $/1M tokens at other demand levels) are model estimates from measured rates, not measurements.
Prices are third-party figures, not read from AWS.

## Limits
- The MIG packing question (two real 3g.40gb slices on one H100) was **not tested**: the code is written and tested only against a fake worker, and AWS returned no `p5.4xlarge` capacity in any us-east-1 zone, on-demand or spot, over repeated attempts.
- Small samples: the reinvestment ladder rungs held 7 to 40 requests (7 at the lightest rung), so p95 values there are noisy. Reclaimed memory at 224 slots varied between sessions (656 MiB here, 680 and 1,092 MiB in others).
- One GPU type, one checkpoint revision, one run per arm, short windows; no sustained or drift test of the all-layer cache.
- INT4 quality was scored only for the layer-0 experiment (40 fixed questions, 37/40 resident vs 38/40 cached). The all-layer path was checked for per-layer numerical parity, not task quality.
- The CUDA stream/event path has only been exercised on the GPU runs above. The unit tests run on CPU.

## License and third-party terms
- This repository's original code is licensed under [Apache-2.0](LICENSE).
- It does not redistribute model weights. The pinned INT4 checkpoint [`Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16`](https://huggingface.co/Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16/tree/b1b8a6f06c929b5c54a3ff3054a72bfb04b782ef) (revision `b1b8a6f0`) declares **Apache-2.0** in its model card. It is a quantization of the upstream [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) ([LICENSE](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE)), also Apache-2.0. Terms were read from the Hugging Face model metadata and cards on the date of this commit; re-check them before redistributing any weights or derived shards.
- vLLM, PyTorch and the other dependencies keep their own licenses.
