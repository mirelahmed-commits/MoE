"""Local tests (CPU, no GPU, no AWS):  python -m expertcache.test_cache

The stand-in "kernel" multiplies x by the weight found at expert_map[id] and skips -1, which is the same
contract the Marlin MoE kernel has in the pinned vLLM. It validates slot mapping, chunking, pinning and
tier accounting. It does NOT validate the Marlin kernel, repack or CUDA behaviour (needs the L40S).
"""
import io
import json
import random

import torch
from safetensors.torch import save as st_save

from .cache import NoFreeSlot, TieredExpertCache, TooManyExperts, plan_chunks
from .shards import parse_shard
from .store import LocalStore, S3Store, SlowStore

E, H, TOPK = 24, 8, 4


def make_store(tmp_dir):
    st, W = LocalStore(tmp_dir), {}
    g = torch.Generator().manual_seed(7)
    for e in range(E):
        w = torch.randn(H, H, generator=g)
        W[e] = w
        st.put(f"exp/{e}.safetensors", st_save({"w_t": w.t().contiguous()}))   # stored transposed on purpose
    return st, W


def make_cache(store, slots_n, mode="cached", host_experts=4, fail_on=None):
    slots = {"w": torch.zeros(slots_n, H, H)}

    def fetch_raw(e):
        if fail_on is not None and e == fail_on:
            raise IOError(f"simulated S3 failure for expert {e}")
        d = store.get(f"exp/{e}.safetensors")
        return parse_shard(d), len(d)

    convert = lambda raw: {"w": raw["w_t"].t().contiguous()}               # undo the transpose = "repack"
    host_limit = host_experts * H * H * 4
    return TieredExpertCache(E, slots, fetch_raw, convert, mode=mode, host_limit_bytes=host_limit), slots


def fake_kernel(x, w_slots, topk_w, topk_ids, expert_map):
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(topk_ids.shape[1]):
            e = int(topk_ids[t, j])
            s = int(expert_map[e]) if e >= 0 else -1
            if s >= 0:
                out[t] += topk_w[t, j] * (x[t] @ w_slots[s])
    return out


def reference(x, W, topk_w, topk_ids):
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(topk_ids.shape[1]):
            out[t] += topk_w[t, j] * (x[t] @ W[int(topk_ids[t, j])])
    return out


def run_layer(cache, slots, x, topk_w, topk_ids, event=None):
    """What the vLLM wrapper does per step: distinct ids -> chunks -> acquire -> kernel -> release -> sum."""
    out = None
    for chunk in plan_chunks(topk_ids.flatten().tolist(), cache.num_slots):
        lease = cache.acquire(chunk)
        y = fake_kernel(x, slots["w"], topk_w, topk_ids, lease.device_map())
        lease.release(event)
        out = y if out is None else out + y
    return out


def test_parity_all_modes_and_chunking(tmp):
    st, W = make_store(tmp)
    rng = random.Random(1)
    for mode in ("cached", "s3direct"):
        for slots_n in (3, 8, 24):                       # 3 forces chunking, 24 = all resident
            cache, slots = make_cache(st, slots_n, mode)
            for step in range(12):
                T = rng.choice([1, 1, 1, 6, 20])         # decode-like and prefill-like
                x = torch.randn(T, H)
                ids = torch.stack([torch.tensor(rng.sample(range(E), TOPK)) for _ in range(T)])
                w = torch.softmax(torch.randn(T, TOPK), -1)
                got, ref = run_layer(cache, slots, x, w, ids), reference(x, W, w, ids)
                assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5), (mode, slots_n, step)
            c = cache.snapshot()
            assert c["pinned_slots"] == 0
            if mode == "s3direct":
                assert c["gpu_hits"] == 0 and c["host_hits"] == 0 and c["gpu_resident"] == [] and c["bypass_loads"] > 0
    print("PASS parity: cached + s3direct, slots 3/8/24 (chunked), decode+prefill shapes, tol 1e-5")


def test_tier_walk(tmp):
    st, _ = make_store(tmp)
    cache, _ = make_cache(st, 2)
    cache.acquire([5]).release()
    assert (cache.c["gpu_misses"], cache.c["host_misses"], cache.c["s3_gets"]) == (1, 1, 1)
    cache.acquire([5]).release()
    assert cache.c["gpu_hits"] == 1 and cache.c["s3_gets"] == 1
    cache.acquire([6]).release(); cache.acquire([7]).release()
    assert cache.c["evictions_gpu"] == 1 and 5 not in cache.expert_slot
    cache.acquire([5]).release()
    assert cache.c["host_hits"] == 1 and cache.c["s3_gets"] == 3
    print("PASS tier walk: S3 miss -> GPU hit -> evict -> RAM hit")


def test_host_eviction_bounded(tmp):
    st, _ = make_store(tmp)
    cache, _ = make_cache(st, 2, host_experts=3)
    for e in range(8):
        cache.acquire([e]).release()
    # victim policy: experts enter RAM when evicted from the 2 GPU slots (GPU ends holding 6,7)
    assert len(cache.host) == 3 and cache.host_bytes <= cache.host_limit and cache.c["evictions_host"] == 3
    assert sorted(cache.host) == [3, 4, 5]
    print("PASS host RAM tier stays within its byte bound (LRU)")


def test_pinning_blocks_eviction(tmp):
    st, W = make_store(tmp)
    cache, slots = make_cache(st, 2)
    lease = cache.acquire([1, 2])                         # both slots pinned by an "in-flight" request
    before = slots["w"].clone()
    try:
        cache.acquire([3])
        raise AssertionError("evicted a pinned slot")
    except NoFreeSlot:
        pass
    assert torch.equal(slots["w"], before) and cache.c["evict_blocked_pinned"] == 1
    assert cache.snapshot()["pinned_slots"] == 2          # failed acquire rolled its pins back
    lease.release()
    cache.acquire([3]).release()                          # now allowed
    print("PASS pinned slots are never evicted; failed acquire leaves no leaked pins")


def test_busy_event_blocks_overwrite(tmp):
    class Ev:
        done, waited = False, 0
        def query(self): return self.done
        def synchronize(self):
            self.waited += 1
            self.done = True
    st, _ = make_store(tmp)
    cache, _ = make_cache(st, 1)
    ev = Ev()
    cache.acquire([1]).release(ev)                        # kernel queued, not finished
    cache.acquire([2]).release()                          # must WAIT for the event, then overwrite (chunked execution)
    assert ev.waited == 1 and cache.c["busy_waits"] == 1
    print("PASS a slot is never overwritten before the kernel's completion event; the evictor waits instead of failing")


def test_too_many_and_failure_rollback(tmp):
    st, _ = make_store(tmp)
    cache, _ = make_cache(st, 2, fail_on=9)
    try:
        cache.acquire([1, 2, 3]); raise AssertionError
    except TooManyExperts:
        pass
    try:
        cache.acquire([1, 9]); raise AssertionError
    except IOError:
        pass
    assert cache.snapshot()["pinned_slots"] == 0 and 9 not in cache.expert_slot
    cache.acquire([1, 2]).release()                       # still healthy afterwards
    print("PASS too-many-experts is refused; a failed S3 fetch rolls back cleanly")


def test_s3_store_via_moto(tmp):
    import os

    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
        os.environ.pop(k, None)
    os.environ.update(AWS_ACCESS_KEY_ID="testing", AWS_SECRET_ACCESS_KEY="testing", AWS_DEFAULT_REGION="us-east-1",
                      AWS_SHARED_CREDENTIALS_FILE="/nonexistent", AWS_CONFIG_FILE="/nonexistent")   # never touch real creds
    import boto3
    from moto import mock_aws
    with mock_aws():
        c = boto3.client("s3", region_name="us-east-1")
        c.create_bucket(Bucket="lab-test-bucket")
        src, W = make_store(tmp)
        s3 = S3Store("lab-test-bucket", client=c)
        for e in range(E):
            s3.put(f"exp/{e}.safetensors", src.get(f"exp/{e}.safetensors"))
        cache, slots = make_cache(s3, 4)
        x = torch.randn(3, H); ids = torch.tensor([[0, 5, 9, 11]] * 3); w = torch.softmax(torch.randn(3, TOPK), -1)
        assert torch.allclose(run_layer(cache, slots, x, w, ids), reference(x, W, w, ids), atol=1e-5)
        assert cache.c["s3_gets"] == 4 and cache.c["s3_bytes"] > 0
    print("PASS S3Store GETs through boto3 (mocked S3) feed the cache correctly")


def test_slow_store_timing(tmp):
    st, _ = make_store(tmp)
    cache, _ = make_cache(SlowStore(st, 0.02), 4)
    cache.acquire([1, 2, 3]).release()
    assert cache.c["s3_seconds"] >= 0.06
    cache.acquire([1, 2, 3]).release()
    assert cache.c["gpu_hits"] == 3 and cache.c["s3_gets"] == 3
    print("PASS S3 time is attributed to the S3 tier, and GPU hits skip it")


def make_auth_cache(store, slots_n):
    slots = {"w": torch.zeros(slots_n, H, H)}

    def fetch_raw(e):
        d = store.get(f"exp/{e}.safetensors")
        return parse_shard(d), len(d)
    cache = TieredExpertCache(E, slots, fetch_raw, lambda raw: {"w": raw["w_t"].t().contiguous()}, mode="cached",
                              host_limit_bytes=E * H * H * 4, host_policy="authoritative")
    cache.populate_host()
    return cache, slots


def test_authoritative_policy(tmp):
    """Host store complete and immutable; eviction = forget the slot (no write-back); misses are host->slot copies; results equal the reference."""
    st, W = make_store(tmp)
    cache, slots = make_auth_cache(st, 6)
    assert cache.host_complete and all(torch.equal(cache.host_store["w"][e], W[e]) for e in range(E))
    snap0 = cache.host_store["w"].clone()
    s3_after_populate = cache.c["s3_gets"]
    g = torch.Generator().manual_seed(3)
    x = torch.randn(5, H, generator=g)
    for step in range(60):                                   # random routing, far more distinct experts than slots over time
        ids = torch.randint(0, E, (5, TOPK), generator=g)
        w = torch.softmax(torch.randn(5, TOPK, generator=g), -1)
        cache.set_origin("inference")
        out = None
        for chunk in plan_chunks(ids.flatten().tolist(), cache.num_slots):
            lease = cache.acquire(chunk, phase="decode" if step % 3 else "prefill")
            y = fake_kernel(x, slots["w"], w, ids, lease.device_map())
            lease.release(None)
            out = y if out is None else out + y
        assert torch.allclose(out, reference(x, W, w, ids), atol=1e-5), f"step {step}"
    inf = cache.by_origin["inference"]
    assert inf["gpu_misses"] > 0 and inf["evictions_gpu"] > 0
    assert inf["s3_gets"] == 0 and inf["d2h_copies"] == 0 and inf["d2h_bytes"] == 0, "no S3 read, no write-back after populate"
    assert cache.c["s3_gets"] == s3_after_populate == E
    assert torch.equal(cache.host_store["w"], snap0), "host store was modified"
    ph = cache.by_phase["inference"]
    assert ph["decode"]["gpu_misses"] + ph["prefill"]["gpu_misses"] == inf["gpu_misses"] and ph["other"]["gpu_misses"] == 0
    assert ph["decode"]["h2d_copies"] == ph["decode"]["gpu_misses"] and ph["prefill"]["acquires"] > 0
    assert inf["host_hits"] == inf["gpu_misses"] and inf["h2d_bytes"] == inf["gpu_misses"] * H * H * 4
    print("PASS authoritative: results match, no S3 / no write-back after populate, host store untouched, counters split by phase")


def test_authoritative_grouping_and_rollback(tmp):
    st, W = make_store(tmp)
    cache, slots = make_auth_cache(st, 8)
    cache.set_origin("inference")
    cache.acquire([4, 5, 6, 7]).release()                    # empty slots 0..3 take experts 4..7 in order: ONE grouped copy
    assert cache.c["copy_runs"] == 1 and cache.c["h2d_copies"] == 4, (cache.c["copy_runs"], cache.c["h2d_copies"])
    cache.acquire([4, 5, 6, 7, 20]).release()                # four hits and one miss
    assert cache.c["gpu_hits"] == 4 and cache.c["h2d_copies"] == 5
    a = cache.acquire(list(range(8)))                        # pins all 8 slots
    try:
        cache.acquire([20, 21])
        raise AssertionError("expected NoFreeSlot")
    except NoFreeSlot:
        pass
    assert cache.by_origin["inference"]["d2h_copies"] == 0
    a.release()
    try:
        cache.acquire(list(range(9)))
        raise AssertionError("expected TooManyExperts")
    except TooManyExperts:
        pass
    cache.reset(clear_contents=True)
    assert cache.host_complete and len(cache.host) == E, "reset must not empty the authoritative store"
    print("PASS authoritative: adjacent experts/slots grouped into one copy, rollback on NoFreeSlot, reset keeps the host store")


if __name__ == "__main__":
    import tempfile
    for t in (test_parity_all_modes_and_chunking, test_tier_walk, test_host_eviction_bounded, test_pinning_blocks_eviction,
              test_busy_event_blocks_overwrite, test_too_many_and_failure_rollback, test_s3_store_via_moto, test_slow_store_timing, test_authoritative_policy, test_authoritative_grouping_and_rollback):
        with tempfile.TemporaryDirectory() as d:
            t(d)
    print("ALL PASS")
