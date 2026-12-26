"""Tiny manual test of the tier walk:  S3 miss -> GPU hit -> evict GPU copy -> RAM hit.

Uses REAL exported shards (raw checkpoint tensors) and an identity "convert" (no Marlin here), so it
checks the cache logic and the object-store path, not the kernel layout.

    # on your Mac, against a local export (CPU stands in for the GPU):
    python -m expertcache.manual_test --local ./shard_out --device cpu
    # on the L40S worker (inside the vLLM container), against the real bucket:
    python -m expertcache.manual_test --bucket BUCKET --device cuda
"""
import argparse
import json
import sys

import torch

from .cache import TieredExpertCache
from .shards import parse_shard
from .store import LocalStore, S3Store, manifest_key, shard_key


def build(store, layer, prefix, version, device, slots_n, host_mib, mode="cached"):
    man = json.loads(store.get(manifest_key(prefix, version, layer)))
    first = parse_shard(store.get(man["experts"]["0"]["key"]))
    slots = {k: torch.zeros((slots_n, *v.shape), dtype=v.dtype, device=device) for k, v in first.items()}

    def fetch_raw(e):
        data = store.get(shard_key(prefix, version, layer, e))
        return parse_shard(data), len(data)

    cache = TieredExpertCache(256, slots, fetch_raw, convert=lambda raw: raw, mode=mode,
                              host_limit_bytes=host_mib * 2**20, device=device, pin_host=device == "cuda")
    return cache, slots


def run(store, layer=0, prefix="experts", version="v1", device="cpu", log=print):
    cache, slots = build(store, layer, prefix, version, device, slots_n=2, host_mib=64)
    step = {"n": 0}

    def show(what, expect):
        step["n"] += 1
        c = cache.snapshot()
        got = {k: c[k] for k in ("gpu_hits", "gpu_misses", "host_hits", "host_misses", "s3_gets", "evictions_gpu")}
        log(f"step {step['n']}: {what}\n   counters {got}\n   gpu-resident {c['gpu_resident']}  ram-resident {c['host_resident']}")
        for k, v in expect.items():
            assert c[k] == v, f"step {step['n']}: expected {k}={v}, got {c[k]}"

    l = cache.acquire([5]); l.release()
    show("expert 5, first touch  -> MISS in GPU, MISS in RAM, one S3 GET", dict(gpu_misses=1, host_misses=1, s3_gets=1, gpu_hits=0))
    l = cache.acquire([5]); l.release()
    show("expert 5 again         -> GPU HIT, no new S3 GET", dict(gpu_hits=1, s3_gets=1))
    l = cache.acquire([6]); l.release()
    l = cache.acquire([7]); l.release()      # only 2 slots: expert 5 (least recently used) is evicted from the GPU
    show("experts 6 then 7       -> 2 more S3 GETs; expert 5's GPU copy evicted", dict(s3_gets=3, evictions_gpu=1))
    assert 5 not in cache.snapshot()["gpu_resident"] and 5 in cache.snapshot()["host_resident"]
    l = cache.acquire([5]); l.release()
    show("expert 5 a third time  -> GPU miss, RAM HIT (copy host->GPU), still 3 S3 GETs", dict(host_hits=1, s3_gets=3, gpu_misses=4))
    got = slots["gate_proj.weight_packed"][cache.expert_slot[5]].cpu()
    ref = parse_shard(store.get(shard_key(prefix, version, layer, 5)))["gate_proj.weight_packed"]
    assert torch.equal(got, ref), "slot contents differ from the shard"
    log("slot contents are bit-identical to the S3 shard for expert 5.  PASS")
    return cache.snapshot()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--local")
    g.add_argument("--bucket")
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--layer", type=int, default=0)
    a = ap.parse_args()
    st = LocalStore(a.local) if a.local else S3Store(a.bucket, a.region)
    run(st, a.layer, device=a.device)
    sys.exit(0)
