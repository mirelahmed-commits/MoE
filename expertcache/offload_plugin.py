"""vLLM general plugin: serve selected routed-MoE layers' experts from a GPU-slot / host-RAM / S3 hierarchy.

STATUS: written against the source inside the pinned image (vllm commit f247de72; CompressedTensorsWNA16MoEMethod,
Marlin, modular path: runner.select_experts -> routed_experts.forward_modular -> quant_method.apply). It has NOT run on a
GPU yet. Everything vLLM/CUDA-specific below is unverified until the L40S run; that is why the plugin FAILS CLOSED
instead of quietly serving a fully-resident model (see "Gates").

Env (LAB_OFFLOAD_MODE unset or `resident` => the plugin does nothing at all)
  LAB_OFFLOAD_MODE      s3direct | cached
  LAB_OFFLOAD_LAYERS    layers to instrument, e.g. "0" (default) or "0,5,10-12". Only these layers are offloaded;
                        every other layer stays fully resident. Layer 0 only is the validated starting point.
  LAB_GPU_SLOTS         L1 slots PER layer (default 64 of 256)
  LAB_HOST_MIB          L2 host-RAM budget in MiB, split equally across the instrumented layers (default 192)
  LAB_HOST_POLICY       victim (default: L2 holds experts evicted from L1, exclusive) | writethrough
  LAB_S3_BUCKET / LAB_S3_PREFIX(experts) / LAB_S3_VERSION(v1) / LAB_S3_REGION(us-east-1)
  LAB_EXPECT_REVISION   checkpoint revision the shard manifests must carry (refuse otherwise)
  LAB_METRICS_FILE      JSON snapshot, rewritten about once a second (served by the lab proxy as /lab/metrics)
  LAB_EVENTS_FILE       JSONL, one line per tier transfer (S3 GET / RAM->GPU / GPU->RAM): real per-transfer latencies
  LAB_TRACE=1           also append routed expert ids + mixing weights for every step to LAB_TRACE_FILE
                        (adds overhead: keep OFF in performance runs; can be toggled at runtime with the `trace` command)
  LAB_CONTROL_FILE / LAB_ACK_FILE   command channel used by the lab proxy (reset, preload, origin, trace, snapshot)
  LAB_MAX_NUM_SEQS      the --max-num-seqs given to vLLM; steps with more tokens than this are counted as prefill steps
  LAB_SELFTEST          strict | warn (default) | off  (see Gates #4)

What is patched (class CompressedTensorsWNA16MoEMethod, the class the pinned image uses for this checkpoint)
  process_weights_after_loading : after vLLM loaded + Marlin-repacked all 256 experts of a target layer, it
      (1) proves the S3 shard -> conversion path reproduces vLLM's own resident bytes (bit-exact, fail closed),
      (2) records a reference MoE output from the ORIGINAL resident kernel for a fixed synthetic batch,
      (3) swaps the [256,...] tensors for [S,...] slot tensors, frees the resident copy, rebuilds the kernel,
      (4) re-runs the same batch through the cache path and compares (bit-level for 1 chunk, tolerance for chunked).
  apply : receives the router's REAL output (topk_ids, topk_weights): copies ids to the host, books routing counts,
      acquires the experts from L1/L2/L3, runs the unchanged Marlin kernel with expert_map = slot map.
      Router decisions and mixing weights are passed through untouched.

Gates (any failure => the engine refuses to start; nothing is served silently resident)
  1. shard parity            S3 shard -> kernel format == vLLM's resident bytes, experts {0,1,E/2,E-1}
  2. slot aliasing           the layer's weight Parameters really ARE the slot tensors (same data_ptr)
  3. resident copy released  torch.cuda.memory_allocated dropped by >= half the expected amount
  4. kernel parity           resident-kernel output == slot-kernel output on the same synthetic batch
                             (mismatch is fatal in strict and warn; an exception while RUNNING the self-test is fatal
                              only in strict, reported in /lab/metrics `selftest` in warn)
  5. backend                 the quant method is modular Marlin (a monolithic backend would bypass `apply` entirely)
  6. no silent fallback      the first apply() call verifies every target layer was built; a target layer that reaches
                             apply() without a cache raises; counters apply_offloaded / apply_other_layers prove at
                             runtime which path executed.
"""
import gc
import json
import os
import re
import sys
import threading
import time
from types import SimpleNamespace

import torch

from .cache import TieredExpertCache, plan_chunks
from .shards import parse_shard
from .store import S3Store, manifest_key, shard_key

VERSION = "0.4"
TAG = "[lab-expertcache]"
_STATE = {}          # id(layer) -> LayerState
_BUILT = {}          # layer index -> LayerState
_PATCHED = False
_ACT = dict(apply_total=0, apply_offloaded=0, apply_other_layers=0)
_APPLY_BY_LAYER = {}   # layer index -> number of MoE forward calls the plugin saw (offloaded or not)
_OTHER_BY_LAYER = {}   # layer index -> calls that ran the ORIGINAL resident path
_SELFTEST = {}       # layer index -> result dict
_ACK = {}
_LAST_WRITE = [0.0]
_CTRL_STARTED = [False]
_LOCK = threading.RLock()
_CHECKED_TARGETS = [False]
_T_START = time.time()


def log(msg):
    print(f"{TAG} {msg}", file=sys.stderr, flush=True)


def parse_layers(s):
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return sorted(set(out))


def _policy(p):
    if p not in ("victim", "writethrough", "authoritative"):
        raise ValueError(f"LAB_HOST_POLICY must be victim|writethrough|authoritative, got {p!r}")
    return p


def cfg():
    e = os.environ.get
    raw = e("LAB_OFFLOAD_LAYERS") or e("LAB_OFFLOAD_LAYER", "0")
    n_moe = int(e("LAB_EXPECT_MOE_LAYERS", "0"))             # >0: ALL-LAYER mode; the plugin must build exactly layers 0..n_moe-1
    if raw.strip().lower() == "all":
        n_moe = n_moe or 40                                  # the pinned checkpoint has 40 routed-MoE layers (expertcache.coverage enumerate)
        raw = f"0-{n_moe - 1}"
    layers = parse_layers(raw)
    if n_moe and layers != list(range(n_moe)):
        raise ValueError(f"LAB_EXPECT_MOE_LAYERS={n_moe} but LAB_OFFLOAD_LAYERS covers {layers}: not an all-layer configuration")
    return SimpleNamespace(
        mode=e("LAB_OFFLOAD_MODE", "resident"), layers=layers,
        slots=int(e("LAB_GPU_SLOTS", "64")), host_mib=int(e("LAB_HOST_MIB", "192")),
        host_policy=_policy(e("LAB_HOST_POLICY", "victim")), prefetch=int(e("LAB_PREFETCH_WORKERS", "16")),
        bucket=e("LAB_S3_BUCKET"), prefix=e("LAB_S3_PREFIX", "experts"), version=e("LAB_S3_VERSION", "v1"),
        region=e("LAB_S3_REGION", "us-east-1"), expect_rev=e("LAB_EXPECT_REVISION"),
        metrics=e("LAB_METRICS_FILE", "/opt/lab/trace/cache_metrics.json"),
        events=e("LAB_EVENTS_FILE", "/opt/lab/trace/cache_events.jsonl"),
        trace=e("LAB_TRACE") == "1", trace_file=e("LAB_TRACE_FILE", "/opt/lab/trace/router.jsonl"),
        control=e("LAB_CONTROL_FILE", "/opt/lab/trace/control.json"), ack=e("LAB_ACK_FILE", "/opt/lab/trace/control_ack.json"),
        max_seqs=int(e("LAB_MAX_NUM_SEQS", "16")), selftest=e("LAB_SELFTEST", "warn"), expect_moe_layers=n_moe,
    )


C = cfg()


# ----------------------------------------------------------------------------- output files
class JsonlSink:
    """Append-only JSONL with a big buffer, flushed about once a second by write_metrics (never per record)."""

    def __init__(self, path):
        self.path, self.f, self.lock = path, None, threading.Lock()

    def write(self, rec):
        with self.lock:
            if self.f is None:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                self.f = open(self.path, "a", buffering=1 << 20)
            self.f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def flush(self):
        with self.lock:
            if self.f is not None:
                self.f.flush()


_EVENTS = JsonlSink(C.events)
_TRACE = JsonlSink(C.trace_file)


def _gpu_mem():
    if not torch.cuda.is_available():
        return {}
    free, total = torch.cuda.mem_get_info()
    return {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved(),
            "max_allocated": torch.cuda.max_memory_allocated(), "device_free": free, "device_total": total}


def new_stats(E):
    return dict(steps=0, prefill_steps=0, decode_steps=0, tokens=0, prefill_tokens=0, decode_tokens=0,
                host_sync_s=0.0, acquire_s=0.0, kernel_enqueue_s=0.0, extra_chunks=0, distinct_sum=0, distinct_max=0,
                consec_pairs=0, consec_shared=0, consec_topk=0,
                route=torch.zeros(E, dtype=torch.int64), route_prefill=torch.zeros(E, dtype=torch.int64),
                route_decode=torch.zeros(E, dtype=torch.int64))


def _jsonable(stats):
    return {k: (v.tolist() if isinstance(v, torch.Tensor) else v) for k, v in stats.items()}


class LayerState:
    def __init__(self, cache, layer_idx, E, top_k):
        self.cache, self.layer_idx, self.E, self.top_k = cache, layer_idx, E, top_k
        self.stats = {o: new_stats(E) for o in cache.ORIGINS}      # per origin: startup | preload | inference
        self.seq = 0
        self.prev_decode_set = None
        self.freed = {}

    def reset_stats(self):
        self.stats = {o: new_stats(self.E) for o in self.cache.ORIGINS}
        self.prev_decode_set = None

    def export(self):
        return {"cache": self.cache.snapshot(), "stats": {o: _jsonable(s) for o, s in self.stats.items()},
                "resident_release": self.freed}


def write_metrics(force=False):
    now = time.time()
    with _LOCK:
        if not force and now - _LAST_WRITE[0] < 1.0:
            return
        _LAST_WRITE[0] = now
        out = {"plugin": VERSION, "ts": now, "mode": C.mode, "trace": C.trace, "targets": C.layers,
               "built": sorted(_BUILT), "activity": dict(_ACT), "selftest": _SELFTEST, "gpu": _gpu_mem(),
               "coverage": {"expected_moe_layers": C.expect_moe_layers, "built_layers": len(_BUILT),
                            "apply_by_layer": {str(i): n for i, n in sorted(_APPLY_BY_LAYER.items())},
                            "resident_path_calls_by_layer": {str(i): n for i, n in sorted(_OTHER_BY_LAYER.items())},
                            "layers_never_executed": [i for i in sorted(_BUILT) if not _APPLY_BY_LAYER.get(i)]},
               "config": {"gpu_slots": C.slots, "host_mib": C.host_mib, "host_policy": C.host_policy,
                          "max_num_seqs": C.max_seqs, "prefetch_workers": C.prefetch},
               "control_ack": _ACK, "layers": {str(i): st.export() for i, st in _BUILT.items()},
               "note": "stats.*.host_sync_s = blocking GPU->CPU copy of topk_ids each step (the cache needs the ids on "
                       "the host); prefill_* counts steps/tokens of steps larger than max_num_seqs tokens, which may "
                       "also contain concurrent decode tokens (exact only at concurrency 1)."}
        os.makedirs(os.path.dirname(C.metrics), exist_ok=True)
        tmp = C.metrics + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f)
        os.replace(tmp, C.metrics)
    _EVENTS.flush()
    _TRACE.flush()


# ----------------------------------------------------------------------------- conversion (shard -> kernel format)
def _convert_factory(method, layer, shim):
    """raw shard tensors (on device, ONE expert) -> kernel-format payload, via vLLM's own conversion code."""
    from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import convert_to_wna16_moe_kernel_format

    scale_dtype = layer.w13_weight_scale.dtype

    def convert(raw):
        w13 = torch.cat([raw["gate_proj.weight_packed"], raw["up_proj.weight_packed"]], dim=0).unsqueeze(0)
        w13s = torch.cat([raw["gate_proj.weight_scale"], raw["up_proj.weight_scale"]], dim=0).unsqueeze(0).to(scale_dtype)
        w2 = raw["down_proj.weight_packed"].unsqueeze(0)
        w2s = raw["down_proj.weight_scale"].unsqueeze(0).to(scale_dtype)
        out = convert_to_wna16_moe_kernel_format(
            backend=method.wna16_backend, layer=shim, quant_config=method.weight_quant,
            w13=w13.contiguous(), w2=w2.contiguous(), w13_scale=w13s.contiguous(), w2_scale=w2s.contiguous())
        if out is None:
            raise RuntimeError("backend has no kernel-format conversion (not Marlin?)")
        q13, q2, s13, s2 = out[0], out[1], out[2], out[3]
        return {"w13": q13[0].contiguous(), "w2": q2[0].contiguous(), "w13_scale": s13[0].contiguous(),
                "w2_scale": s2[0].contiguous()}

    return convert


NAMES = {"w13": "w13_weight_packed", "w2": "w2_weight_packed", "w13_scale": "w13_weight_scale", "w2_scale": "w2_weight_scale"}


def _verify_host_store(layer, cache, E, layer_idx, slab=64):
    """Gate 1b (authoritative policy): the host copy that will serve every miss is BIT-IDENTICAL to the resident kernel-format weights vLLM
    just built, for ALL experts and ALL four tensors. Checked on the GPU in slabs so the temporary stays small. Runs before the resident copy
    is released, so it compares against the real thing."""
    dev = layer.w13_weight_packed.device
    bad = []
    for k, pname in NAMES.items():
        res, host = getattr(layer, pname), cache.host_store[k]
        if tuple(host.shape) != tuple(res.shape) or host.dtype != res.dtype:
            raise RuntimeError(f"layer {layer_idx}: host store {k} is {tuple(host.shape)} {host.dtype}, resident is {tuple(res.shape)} {res.dtype}")
        for i in range(0, E, slab):
            if not torch.equal(host[i:i + slab].to(dev), res[i:i + slab]):
                bad.append((k, i))
    if bad:
        raise RuntimeError(f"HOST STORE PARITY FAILED layer {layer_idx}: slabs differ from the resident weights {bad[:6]}; refusing to serve")


def _shard_parity(layer, convert, fetch_raw, E, layer_idx, dev):
    """Gate 1. A function of its own so every tensor view of the full weights dies when it returns."""
    for e in sorted({0, 1, E // 2, E - 1}):
        raw, _ = fetch_raw(e)
        got = convert({k: v.to(dev) for k, v in raw.items()})
        for k, pname in NAMES.items():
            if not torch.equal(got[k], getattr(layer, pname)[e]):
                raise RuntimeError(f"SHARD PARITY FAILED layer {layer_idx} expert {e} tensor {k}; refusing to serve")
        log(f"gate 1 OK  shard parity: layer {layer_idx} expert {e} (S3 shard -> kernel format == vLLM's resident copy)")


# ----------------------------------------------------------------------------- execution through the cache
def _run_chunks(method, layer, st, x, topk_weights, topk_ids, shared, shared_in, flat_ids, chunk_limit=None, timing=None, phase=None):
    """One MoE call: distinct experts -> chunks that fit the slots -> acquire -> unchanged Marlin kernel -> sum.
    Shared by the real apply() and the build-time self-test so the two cannot diverge."""
    limit = st.cache.num_slots if chunk_limit is None else min(chunk_limit, st.cache.num_slots)
    chunks = plan_chunks(flat_ids, limit) or [[]]
    out = None
    for i, chunk in enumerate(chunks):
        ta = time.perf_counter()
        lease = st.cache.acquire(chunk, phase=phase)
        t2 = time.perf_counter()
        y = method.moe_kernel.apply(
            x, layer.w13_weight, layer.w2_weight, topk_weights=topk_weights, topk_ids=topk_ids,
            activation=layer.activation, global_num_experts=layer.global_num_experts,
            expert_map=lease.device_map(), apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared if i == 0 else None,
            shared_experts_input=shared_in if i == 0 else None)
        ev = None
        if x.is_cuda:
            ev = torch.cuda.Event()
            ev.record()                                  # the slots stay busy until this kernel has finished
        lease.release(ev)
        if timing is not None:
            timing["acquire_s"] += t2 - ta
            timing["kernel_enqueue_s"] += time.perf_counter() - t2
        if out is None:
            out = y
        else:
            if not isinstance(y, torch.Tensor) or not isinstance(out, torch.Tensor):
                raise RuntimeError("chunked execution needs plain tensor outputs (deferred-finalize output seen)")
            out = out + y
            if timing is not None:
                timing["extra_chunks"] += 1
    return out, len(chunks)


def _selftest_inputs(layer, method, dev):
    E, k, H = int(layer.global_num_experts), int(layer.top_k), int(layer.hidden_size)
    pool = sorted({0, 1, 2, 17, 101, E // 2, E - 2, E - 1})
    pool = [e for e in pool if e < E]
    while len(pool) < k:                                   # tiny models: pad with any other ids
        pool.append(next(i for i in range(E) if i not in pool))
    T = 6
    g = torch.Generator().manual_seed(1234)
    x = torch.randn(T, H, generator=g).to(device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.tensor([pool[(t + j) % len(pool)] for j in range(k)]) for t in range(T)])
    ids = ids.to(device=dev, dtype=getattr(method, "topk_indices_dtype", None) or torch.int32)
    w = torch.softmax(torch.randn(T, k, generator=g), dim=-1).to(device=dev, dtype=torch.float32)
    return x, w, ids


def _reference_output(method, layer, x, w, ids):
    out = method.moe_kernel.apply(
        x, layer.w13_weight, layer.w2_weight, topk_weights=w, topk_ids=ids, activation=layer.activation,
        global_num_experts=layer.global_num_experts, expert_map=layer.expert_map,
        apply_router_weight_on_input=layer.apply_router_weight_on_input, shared_experts=None, shared_experts_input=None)
    if not isinstance(out, torch.Tensor):
        raise RuntimeError(f"reference kernel returned {type(out).__name__}, not a plain tensor")
    return out.clone()


def _build(method, layer, layer_idx):
    dev = layer.w13_weight_packed.device
    E = int(layer.global_num_experts)
    # ---- gate 5: only the modular Marlin path goes through apply(); anything else would silently bypass the plugin
    if getattr(method, "is_monolithic", False) or not getattr(method, "is_marlin", False):
        raise RuntimeError(f"backend {getattr(method, 'wna16_backend', '?')} is not modular Marlin "
                           f"(monolithic={getattr(method, 'is_monolithic', None)}); the plugin would be bypassed")
    if layer.w13_weight_packed.shape[0] != E:
        raise RuntimeError(f"unexpected expert dim {layer.w13_weight_packed.shape[0]} != {E} (expert parallel?)")
    if not C.bucket:
        raise RuntimeError("LAB_S3_BUCKET is not set")
    store = S3Store(C.bucket, C.region)
    man = json.loads(store.get(manifest_key(C.prefix, C.version, layer_idx)))
    if C.expect_rev and man["checkpoint"]["revision"] != C.expect_rev:
        raise RuntimeError(f"layer {layer_idx} shards come from revision {man['checkpoint']['revision']}, expected {C.expect_rev}")
    n_manifest = man.get("num_experts", len(man["experts"]))
    if n_manifest != E:
        raise RuntimeError(f"manifest has {n_manifest} experts, layer has {E}")

    shim = SimpleNamespace(intermediate_size_per_partition=layer.intermediate_size_per_partition)
    convert = _convert_factory(method, layer, shim)

    def fetch_raw(e):
        data = store.get(shard_key(C.prefix, C.version, layer_idx, e))
        return dict(parse_shard(data)), len(data)

    _shard_parity(layer, convert, fetch_raw, E, layer_idx, dev)                       # gate 1

    # ---- gate 4 prep: reference output from the ORIGINAL resident kernel (before anything is swapped)
    ref = x_t = w_t = ids_t = None
    selftest = {"status": "off"}
    if C.selftest != "off":
        try:
            x_t, w_t, ids_t = _selftest_inputs(layer, method, dev)
            ref = _reference_output(method, layer, x_t, w_t, ids_t)
            selftest = {"status": "reference_ok"}
        except Exception as ex:                                                       # noqa: BLE001
            selftest = {"status": "error", "stage": "reference", "error": f"{type(ex).__name__}: {ex}"}
            if C.selftest == "strict":
                raise
            log(f"WARNING self-test could not compute the resident reference: {selftest['error']}")

    # ---- slot tensors + cache
    S = min(C.slots, E)
    slots = {k: torch.zeros((S,) + tuple(getattr(layer, p).shape[1:]), dtype=getattr(layer, p).dtype, device=dev)
             for k, p in NAMES.items()}
    host_bytes = (C.host_mib * 2**20) // max(1, len(C.layers))
    cache = TieredExpertCache(E, slots, fetch_raw, convert, mode=C.mode, host_limit_bytes=host_bytes,
                              device=dev, pin_host=dev.type == "cuda", host_policy=C.host_policy,
                              prefetch_workers=C.prefetch, event_sink=_EVENTS.write)

    if C.mode == "cached" and C.host_policy == "authoritative":
        t_pop = time.time()
        total = cache.populate_host()                                                  # every expert, kernel-ready, pinned host memory, ONCE
        _verify_host_store(layer, cache, E, layer_idx)                                 # gate 1b: bit-identical to vLLM's own resident weights
        log(f"layer {layer_idx} authoritative host store: {E} experts, {total / 2**20:.1f} MiB pinned, populated in {time.time() - t_pop:.1f}s; "
            f"gate 1b OK (all {E} experts bit-identical to the resident kernel-format weights)")

    # ---- release the full resident copy; the kernel is rebuilt against the slot tensors
    full_bytes = sum(getattr(layer, p).numel() * getattr(layer, p).element_size() for p in NAMES.values())
    slot_bytes = sum(t.numel() * t.element_size() for t in slots.values())
    gc.collect()
    mem0 = torch.cuda.memory_allocated(dev) if dev.type == "cuda" else None
    for k, p in NAMES.items():                            # a Parameter wrapping the slot tensor shares its storage (no copy)
        setattr(layer, p, torch.nn.Parameter(slots[k], requires_grad=False))
    layer.w13_weight, layer.w2_weight = layer.w13_weight_packed, layer.w2_weight_packed
    for k, p in NAMES.items():                                                        # gate 2
        if getattr(layer, p).data_ptr() != slots[k].data_ptr():
            raise RuntimeError(f"slot aliasing FAILED for {p}: the layer parameter is a COPY of the slot tensor, so "
                               f"cache writes would never reach the kernel; refusing to serve")
    method._setup_kernel(layer)                           # the quant config + kernel referenced the old full tensors
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    mem1 = torch.cuda.memory_allocated(dev) if dev.type == "cuda" else None
    st = LayerState(cache, layer_idx, E, int(layer.top_k))
    freed = None if mem0 is None else mem0 - mem1
    st.freed = {"full_layer_bytes": full_bytes, "slot_bytes": slot_bytes, "gpu_slots": S,
                "expected_saving_bytes": full_bytes - slot_bytes,
                "cuda_allocated_before": mem0, "cuda_allocated_after": mem1, "cuda_freed_bytes": freed}
    log(f"layer {layer_idx} resident expert weights {full_bytes / 2**20:.1f} MiB -> {slot_bytes / 2**20:.1f} MiB "
        f"({S}/{E} slots); torch.cuda.memory_allocated freed {None if freed is None else round(freed / 2**20, 1)} MiB")
    if mem0 is not None and freed < 0.5 * (full_bytes - slot_bytes):                  # gate 3
        raise RuntimeError("resident copy was NOT released (something still references the full tensors); refusing to serve")
    log(f"gate 2 OK  slot aliasing; gate 3 OK  resident copy released (freed {freed / 2**20:.1f} MiB)" if freed is not None else
        "gate 2 OK slot aliasing (no CUDA: memory gate skipped)")

    # ---- gate 4: the same synthetic batch through the cache path must reproduce the resident kernel's output
    one = many = None
    if ref is not None:
        try:
            denom = float(ref.float().abs().max()) + 1e-6
            flat = ids_t.flatten().tolist()
            one, n1 = _run_chunks(method, layer, st, x_t, w_t, ids_t, None, None, flat)
            d1 = float((one.float() - ref.float()).abs().max()) / denom
            many, n2 = _run_chunks(method, layer, st, x_t, w_t, ids_t, None, None, flat, chunk_limit=3)
            d2 = float((many.float() - ref.float()).abs().max()) / denom
            selftest = {"status": "ok", "single_chunk": {"chunks": n1, "max_rel_diff": d1},
                        "forced_3_expert_chunks": {"chunks": n2, "max_rel_diff": d2}, "tolerance": {"single": 1e-3, "chunked": 2e-2}}
            log(f"gate 4     kernel parity vs resident Marlin: single-chunk rel diff {d1:.2e} ({n1} chunk), "
                f"chunked rel diff {d2:.2e} ({n2} chunks)")
            if d1 > 1e-3 or d2 > 2e-2:
                selftest["status"] = "MISMATCH"
                _SELFTEST[layer_idx] = selftest
                raise RuntimeError(f"KERNEL PARITY FAILED layer {layer_idx}: {selftest}; refusing to serve")
        except RuntimeError as ex:
            if "KERNEL PARITY FAILED" in str(ex):
                raise
            selftest = {"status": "error", "stage": "cache_path", "error": f"{type(ex).__name__}: {ex}"}
            if C.selftest == "strict":
                raise
            log(f"WARNING self-test could not run through the cache path: {selftest['error']}")
        except Exception as ex:                                                       # noqa: BLE001
            selftest = {"status": "error", "stage": "cache_path", "error": f"{type(ex).__name__}: {ex}"}
            if C.selftest == "strict":
                raise
            log(f"WARNING self-test could not run through the cache path: {selftest['error']}")
    ref = one = many = x_t = w_t = ids_t = None
    _SELFTEST[layer_idx] = selftest
    return st


# ----------------------------------------------------------------------------- control channel (reset / preload / ...)
def _first_state():
    return _BUILT[min(_BUILT)] if _BUILT else None


def _run_command(cmd):
    name = cmd.get("cmd")
    layers = [_BUILT[i] for i in sorted(_BUILT)] if cmd.get("layer") is None else [_BUILT[int(cmd["layer"])]]
    if name == "ping":
        return {"built": sorted(_BUILT), "mode": C.mode}
    if name == "origin":
        for st in _BUILT.values():
            st.cache.set_origin(cmd["name"])
        return {"origin": cmd["name"]}
    if name == "reset_counters":
        for st in _BUILT.values():
            st.cache.reset(clear_contents=False, zero_counters=True)
            st.reset_stats()
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        return {"reset": "counters"}
    if name == "reset_cache":
        for st in _BUILT.values():
            st.cache.reset(clear_contents=True, zero_counters=True)
            st.reset_stats()
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        return {"reset": "cache+counters"}
    if name == "preload":
        res = {}
        for st in layers:
            seq = st.cache.preload(cmd["experts"])
            res[str(st.layer_idx)] = {"requested": len(seq), "gpu_resident": len(st.cache.expert_slot),
                                      "host_resident": len(st.cache.host)}
        return res
    if name == "trace":
        C.trace = bool(cmd.get("on"))
        return {"trace": C.trace}
    if name == "snapshot":
        return {}
    raise ValueError(f"unknown command {name!r}")


def _controller_loop():
    last = None
    while True:
        time.sleep(0.2)
        try:
            with open(C.control) as f:
                cmd = json.load(f)
        except (FileNotFoundError, ValueError, OSError):
            continue
        cid = cmd.get("id")
        if cid is None or cid == last or float(cmd.get("ts", 0)) < _T_START:
            continue
        last = cid
        ack = {"id": cid, "cmd": cmd.get("cmd"), "t_start": time.time()}
        try:
            with _LOCK:
                ack["result"] = _run_command(cmd)
            ack["ok"] = True
        except Exception as ex:                                                       # noqa: BLE001
            ack["ok"], ack["error"] = False, f"{type(ex).__name__}: {ex}"
        ack["t_end"] = time.time()
        _ACK.clear()
        _ACK.update(ack)
        tmp = C.ack + ".tmp"
        with open(tmp, "w") as f:
            json.dump(ack, f)
        os.replace(tmp, C.ack)
        write_metrics(force=True)
        log(f"control {cmd.get('cmd')} -> {'ok' if ack['ok'] else ack.get('error')}")


def _start_controller():
    if not _CTRL_STARTED[0]:
        _CTRL_STARTED[0] = True
        threading.Thread(target=_controller_loop, name="lab-control", daemon=True).start()


# ----------------------------------------------------------------------------- the patch
def _layer_index(layer):
    m = re.search(r"layers\.(\d+)\.", getattr(layer, "layer_name", "") or "")
    return int(m.group(1)) if m else None


def _patch():
    global _PATCHED
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        compressed_tensors_moe_wna16 as M,
    )

    cls = M.CompressedTensorsWNA16MoEMethod
    orig_pwal, orig_apply = cls.process_weights_after_loading, cls.apply
    targets = set(C.layers)

    def process_weights_after_loading(self, layer):
        orig_pwal(self, layer)
        idx = _layer_index(layer)
        if idx not in targets:
            return
        try:
            st = _build(self, layer, idx)
        except Exception as ex:                                                       # noqa: BLE001
            log(f"FATAL while building the expert cache for {layer.layer_name}: {type(ex).__name__}: {ex}")
            raise
        _STATE[id(layer)] = st
        _BUILT[idx] = st
        _start_controller()
        log(f"ACTIVE layer {idx}: mode={C.mode} slots={st.cache.num_slots}/{st.E} host_policy={C.host_policy} "
            f"host={C.host_mib}MiB(total) trace={'ON' if C.trace else 'off'}")
        write_metrics(force=True)

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        _ACT["apply_total"] += 1
        _li = _layer_index(layer)
        _APPLY_BY_LAYER[_li] = _APPLY_BY_LAYER.get(_li, 0) + 1
        if not _CHECKED_TARGETS[0]:                                                   # gate 6, once, at the first MoE call
            missing = sorted(targets - set(_BUILT))
            if missing:
                raise RuntimeError(f"plugin active (mode={C.mode}) but target layers {missing} were never built "
                                   f"(built={sorted(_BUILT)}): refusing to serve a silently resident model")
            if C.expect_moe_layers and sorted(_BUILT) != list(range(C.expect_moe_layers)):                 # all-layer gate
                raise RuntimeError(f"ALL-LAYER CHECK FAILED: expected layers 0..{C.expect_moe_layers - 1} built, got {sorted(_BUILT)}")
            _CHECKED_TARGETS[0] = True
        st = _STATE.get(id(layer))
        if st is None:
            if _layer_index(layer) in targets:
                raise RuntimeError(f"layer {layer.layer_name} is a target but has no cache; refusing to run it resident")
            _ACT["apply_other_layers"] += 1
            _OTHER_BY_LAYER[_li] = _OTHER_BY_LAYER.get(_li, 0) + 1
            if C.expect_moe_layers:                                                      # all-layer mode: a MoE layer on the resident path is a failure
                raise RuntimeError(f"ALL-LAYER CHECK FAILED: layer {_li} ({layer.layer_name}) ran the resident path")
            return orig_apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
        _ACT["apply_offloaded"] += 1
        stats = st.stats[st.cache.origin]
        t0 = time.perf_counter()
        ids_cpu = topk_ids.to("cpu")                      # blocking copy: the cache needs the ids on the host
        stats["host_sync_s"] += time.perf_counter() - t0
        n = int(x.shape[0])
        kind = "decode" if n <= C.max_seqs else "prefill"
        flat = ids_cpu.flatten()
        valid = flat[flat >= 0].to(torch.int64)
        bc = torch.bincount(valid, minlength=st.E)
        distinct_set = set(torch.unique(valid).tolist())
        stats["steps"] += 1
        stats[kind + "_steps"] += 1
        stats["tokens"] += n
        stats[kind + "_tokens"] += n
        stats["route"] += bc
        stats["route_" + kind] += bc
        stats["distinct_sum"] += len(distinct_set)
        stats["distinct_max"] = max(stats["distinct_max"], len(distinct_set))
        if n == 1:                                        # single-sequence decode: consecutive-token expert reuse is exact
            if st.prev_decode_set is not None:
                stats["consec_pairs"] += 1
                stats["consec_shared"] += len(distinct_set & st.prev_decode_set)
                stats["consec_topk"] += len(distinct_set)
            st.prev_decode_set = distinct_set
        else:
            st.prev_decode_set = None
        if C.trace:
            st.seq += 1
            _TRACE.write({"layer": st.layer_idx, "step": st.seq, "ts": time.time(), "n": n, "kind": kind,
                          "origin": st.cache.origin, "ids": ids_cpu[:4096].tolist(),
                          "weights": [[round(w, 5) for w in r] for r in topk_weights[:4096].float().cpu().tolist()]})
        out, nchunks = _run_chunks(self, layer, st, x, topk_weights, topk_ids, shared_experts, shared_experts_input,
                                   flat.tolist(), timing=stats, phase=kind)
        write_metrics()
        return out

    cls.process_weights_after_loading, cls.apply = process_weights_after_loading, apply
    _PATCHED = True
    log(f"patched CompressedTensorsWNA16MoEMethod v{VERSION}: mode={C.mode} layers={C.layers} slots/layer={C.slots} "
        f"host={C.host_mib}MiB policy={C.host_policy} trace={'ON (overhead!)' if C.trace else 'off'} selftest={C.selftest}")


def register():
    """Entry point for the `vllm.general_plugins` group."""
    if C.mode in ("", "resident"):
        return
    if C.mode not in ("s3direct", "cached"):
        raise ValueError(f"LAB_OFFLOAD_MODE must be resident|s3direct|cached, got {C.mode!r}")
    if _PATCHED:
        return
    _patch()
