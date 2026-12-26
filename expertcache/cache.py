"""Three-tier expert cache for ONE routed-MoE layer (the plugin builds one instance per instrumented layer).

  L1  GPU slots   : S preallocated slots in the kernel's own (Marlin) layout. The kernel indexes weights by SLOT,
                    so every call gets an expert_map (global expert id -> slot id, -1 = not in this call).
  L2  host RAM    : bounded bytes, kernel layout, pinned when CUDA is present.
                    policy "victim" (default): holds experts RECENTLY EVICTED from L1. Exclusive: an expert is in
                    L1 or L2, never both, and a RAM hit PROMOTES it (removes it from L2).
                    policy "writethrough": every S3-fetched expert is also kept in L2 (inclusive; kept for A/B).
                    policy "authoritative": L2 holds ALL experts, kernel-ready and IMMUTABLE (one pinned [E, ...] tensor per name), filled
                    once at build time (populate_host). The GPU slots are a cache OF that store: eviction only forgets the slot (no
                    write-back, the host copy is untouched); a miss is a host->GPU copy. The copies of one acquire() are grouped (adjacent
                    expert+slot runs become one copy), issued on a dedicated copy stream and ordered with CUDA events only: the copy
                    stream waits for the last kernel that read a slot before overwriting it, the compute stream waits for the copy
                    before the kernel. No host synchronisation per expert.
  L3  object store: raw checkpoint tensors, one safetensors object per expert (S3).

Modes
  cached   : lookup L1 -> L2 -> L3, keep what was fetched.
  s3direct : caches bypassed. Every needed expert is fetched from L3 on every acquire(); slots are scratch only and
             are forgotten at release(). No L1/L2 hit is possible by construction.

Safety (the "eviction must not pull weights from under a running request" rule)
  * acquire() returns a Lease. Every slot in a lease is PINNED; eviction only considers unpinned slots.
  * release(event) marks the slots BUSY until the CUDA event recorded after the kernel launch completes. A busy slot
    is never overwritten until that event has fired: the evictor WAITS on it (event.synchronize()) rather than failing,
    because with chunked execution the next chunk needs the slots the previous chunk's kernel is still reading.
  * More distinct experts than slots -> caller splits the work with plan_chunks(); acquire() raises TooManyExperts
    instead of silently thrashing.
  * If every slot is PINNED by another in-flight lease the evictor raises NoFreeSlot (never evicts a pinned slot).
All state changes happen under one RLock.

Accounting: every counter is kept in total AND per "origin" (startup | preload | inference), so weights moved while
the server was starting up are never mixed with transfers triggered by requests.
"""
import collections
import concurrent.futures
import threading
import time

import torch


class TooManyExperts(ValueError):
    pass


class NoFreeSlot(RuntimeError):
    pass


def plan_chunks(expert_ids, num_slots):
    """Split distinct expert ids into groups that each fit in the slots (ascending ids, stable)."""
    ids = sorted(set(int(e) for e in expert_ids if int(e) >= 0))
    return [ids[i:i + num_slots] for i in range(0, len(ids), num_slots)]


class Lease:
    def __init__(self, cache, ids, slots):
        self.cache, self.ids, self.slots = cache, ids, slots
        self.slot_map = torch.full((cache.num_experts,), -1, dtype=torch.int32)
        for e, s in zip(self.ids, self.slots):
            self.slot_map[e] = s
        self._dev = None
        self.released = False

    def device_map(self):
        if self._dev is None:
            self._dev = self.slot_map.to(self.cache.device, non_blocking=True)
        return self._dev

    def release(self, event=None):
        if self.released:
            return
        self.released = True
        self.cache._release(self, event)


class TieredExpertCache:
    COUNTERS = (
        "acquires", "experts_requested",
        "gpu_hits", "gpu_misses", "host_hits", "host_misses",
        "s3_gets", "s3_bytes", "s3_seconds", "s3_wall_seconds",
        "h2d_copies", "h2d_bytes", "h2d_seconds",              # S3-path and RAM-path host->device, summed
        "h2d_ram_copies", "h2d_ram_bytes", "h2d_ram_seconds",  # the RAM-path subset
        "d2h_copies", "d2h_bytes", "d2h_seconds",              # victim write-back on L1 eviction
        "convert_seconds", "evictions_gpu", "evictions_host", "promotions_host_to_gpu",
        "busy_waits", "busy_wait_seconds",
        "evict_blocked_pinned", "bypass_loads", "chunks_over_slots",
        # authoritative-host policy: copy accounting that needs no host sync
        "h2d_issue_seconds",       # host time spent ENQUEUEING copies
        "h2d_gpu_seconds",         # GPU time of the copy batches (CUDA events on the copy stream, resolved lazily)
        "gpu_wait_seconds",        # time the compute stream stalled waiting for copies (CUDA events on the compute stream)
        "copy_runs",               # copy launches after grouping adjacent expert+slot runs
        "copy_stream_waits",       # slot reuse that had to wait (device-side) for the last kernel reading the slot
        "populate_copies", "populate_bytes", "populate_seconds",   # one-time build fill of the host store (NOT write-backs)
    )
    PHASES = ("prefill", "decode", "other")
    PHASE_COUNTERS = ("acquires", "experts_requested", "gpu_hits", "gpu_misses", "h2d_copies", "h2d_bytes", "copy_runs",
                      "h2d_issue_seconds", "h2d_gpu_seconds", "gpu_wait_seconds", "copy_stream_waits")
    ORIGINS = ("startup", "preload", "inference")

    def __init__(self, num_experts, slots, fetch_raw, convert, mode="cached", host_limit_bytes=0,
                 device="cpu", pin_host=False, sync_timing=True, clock=time.perf_counter,
                 host_policy="victim", prefetch_workers=16, event_sink=None):
        """slots     : {name: Tensor[S, ...]} preallocated on `device` (kernel format, per-expert shape)
        fetch_raw : (expert_id) -> ({name: cpu Tensor} raw payload, nbytes)                         [L3]
        convert   : ({name: Tensor on device} raw) -> {name: Tensor on device} kernel-format payload
        event_sink: optional callable(dict) receiving one record per tier transfer (S3 GET, RAM->GPU, GPU->RAM)
        """
        assert mode in ("cached", "s3direct")
        assert host_policy in ("victim", "writethrough", "authoritative")
        self.num_experts, self.slots, self.mode = num_experts, slots, mode
        self.num_slots = next(iter(slots.values())).shape[0]
        self.fetch_raw, self.convert = fetch_raw, convert
        self.device, self.pin_host, self.sync_timing, self.clock = torch.device(device), pin_host, sync_timing, clock
        self.host_policy = host_policy
        self.host_limit = 0 if mode == "s3direct" else int(host_limit_bytes)
        self.prefetch_workers = max(1, int(prefetch_workers))
        self.event_sink = event_sink
        self.lock = threading.RLock()
        self.origin = "startup"
        self.c = {k: 0 for k in self.COUNTERS}
        self.by_origin = {o: {k: 0 for k in self.COUNTERS} for o in self.ORIGINS}
        self.slot_expert = [None] * self.num_slots           # slot -> expert resident (None = empty)
        self.expert_slot = {}                                # expert -> slot (cached mode only)
        self.pins = [0] * self.num_slots
        self.busy = {}                                       # slot -> CUDA event of the last kernel using it
        self.lru = collections.OrderedDict((s, None) for s in range(self.num_slots))
        self.host = collections.OrderedDict()                # expert -> {name: pinned cpu tensor}
        self.host_bytes = 0
        self.events = collections.deque(maxlen=64)           # human-readable recent history
        self.cuda = self.device.type == "cuda"
        self.by_phase = {o: {p: {k: 0 for k in self.PHASE_COUNTERS} for p in self.PHASES} for o in self.ORIGINS}
        self.host_store = None                               # authoritative: {name: pinned Tensor[E, ...]}, immutable once host_complete
        self.host_complete, self.expert_bytes = False, 0
        self.slot_ready = {}                                 # slot -> CUDA event of the copy that filled it (until known complete)
        self.timing_q = collections.deque()                  # (kind, origin, phase, start_event, end_event), resolved without blocking
        self.copy_stream = torch.cuda.Stream(self.device) if (self.cuda and host_policy == "authoritative") else None

    # ------------------------------------------------------------------ helpers
    def _inc(self, name, v=1, phase=None):
        self.c[name] += v
        self.by_origin[self.origin][name] += v
        if phase is not None and name in self.PHASE_COUNTERS:
            self.by_phase[self.origin][phase][name] += v

    def _add_deferred(self, origin, phase, name, v):
        self.c[name] += v
        self.by_origin[origin][name] += v
        if name in self.PHASE_COUNTERS:
            self.by_phase[origin][phase][name] += v

    def _resolve_timing(self, block=False):
        """Fold finished CUDA-event timings into the counters. Never blocks unless block=True (used before a final snapshot)."""
        q = self.timing_q
        while q:
            kind, origin, phase, a, b = q[0]
            if not b.query():
                if not block:
                    break
                b.synchronize()
            sec = a.elapsed_time(b) / 1000.0
            q.popleft()
            self._add_deferred(origin, phase, "h2d_gpu_seconds" if kind == "copy" else "gpu_wait_seconds", sec)

    def _emit(self, **rec):
        if self.event_sink is not None:
            rec["ts"] = time.time()
            rec["origin"] = self.origin
            self.event_sink(rec)

    def _sync(self):
        if self.sync_timing and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @staticmethod
    def _payload_bytes(p):
        return sum(t.numel() * t.element_size() for t in p.values())

    def _reap(self):
        for s, ev in list(self.busy.items()):
            if ev is None or ev.query():
                del self.busy[s]

    def _wait_busy(self, s):
        ev = self.busy.get(s)
        if ev is not None:
            t0 = self.clock()
            if hasattr(ev, "synchronize"):
                ev.synchronize()
            else:                                            # test stand-in without synchronize(): poll
                while not ev.query():
                    time.sleep(0.0005)
            self._inc("busy_waits")
            self._inc("busy_wait_seconds", self.clock() - t0)
        self.busy.pop(s, None)

    def _free_slot(self):
        """Return an empty slot, or evict the least-recently-used UNPINNED one (waiting for its last kernel)."""
        self._reap()
        for s in self.lru:                                   # 1) an already-empty slot
            if self.slot_expert[s] is None and self.pins[s] == 0 and s not in self.busy:
                return s
        victim = None
        for s in self.lru:                                   # 2) LRU unpinned slot, idle ones first
            if self.pins[s] == 0 and s not in self.busy:
                victim = s
                break
        if victim is None:
            for s in self.lru:                               # 3) LRU unpinned slot whose kernel is still running
                if self.pins[s] == 0:
                    victim = s
                    break
        if victim is None:
            self._inc("evict_blocked_pinned")
            raise NoFreeSlot("every slot is pinned by an in-flight lease")
        self._wait_busy(victim)                              # never overwrite weights a queued kernel may still read
        e = self.slot_expert[victim]
        if e is not None:
            if self.mode == "cached" and self.host_policy == "victim":
                self._to_host(e, {n: self.slots[n][victim] for n in self.slots}, why="evicted from GPU")
            self.expert_slot.pop(e, None)
            self.slot_expert[victim] = None
            self._inc("evictions_gpu")
            self.events.append(f"EVICT gpu slot {victim} (expert {e})")
        return victim

    def _to_host(self, e, payload_dev, why):
        if self.host_limit <= 0:
            return
        t0 = self.clock()
        host = {}
        for n, t in payload_dev.items():
            h = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=self.pin_host and self.device.type == "cuda")
            h.copy_(t)                                       # blocking: the slot is idle (waited above), copy is final
            host[n] = h
        nbytes = self._payload_bytes(host)
        dt = self.clock() - t0
        self._inc("d2h_copies")
        self._inc("d2h_bytes", nbytes)
        self._inc("d2h_seconds", dt)
        self._emit(kind="d2h", expert=e, bytes=nbytes, seconds=dt, why=why)
        if nbytes > self.host_limit:
            return
        while self.host_bytes + nbytes > self.host_limit and self.host:
            old, p = self.host.popitem(last=False)
            self.host_bytes -= self._payload_bytes(p)
            self._inc("evictions_host")
            self.events.append(f"EVICT host RAM (expert {old})")
        if e in self.host:
            self.host_bytes -= self._payload_bytes(self.host.pop(e))
        self.host[e] = host
        self.host_bytes += nbytes

    def _copy_into_slot(self, slot, payload):
        for n, t in payload.items():
            self.slots[n][slot].copy_(t, non_blocking=True)

    def _get_s3(self, e):
        t0 = time.perf_counter()
        raw, nbytes = self.fetch_raw(e)
        return raw, nbytes, time.perf_counter() - t0

    def _prefetch(self, experts):
        """Fetch several L3 objects concurrently (S3 latency overlaps). Returns {expert: (raw, nbytes, seconds)}."""
        if not experts:
            return {}
        t0 = self.clock()
        if self.prefetch_workers <= 1 or len(experts) == 1:
            out = {e: self._get_s3(e) for e in experts}
        else:
            with concurrent.futures.ThreadPoolExecutor(min(self.prefetch_workers, len(experts))) as pool:
                futs = {e: pool.submit(self._get_s3, e) for e in experts}
                out = {e: f.result() for e, f in futs.items()}      # re-raises the first failure
        self._inc("s3_wall_seconds", self.clock() - t0)
        return out

    def _fill(self, e, slot, fetched):
        """Make expert e resident in `slot`, taking it from the cheapest tier that has it."""
        if self.mode == "cached" and e in self.host:
            self._inc("host_hits")
            payload = self.host[e]
            t0 = self.clock()
            self._copy_into_slot(slot, payload)
            self._sync()
            dt, nbytes = self.clock() - t0, self._payload_bytes(payload)
            for k in ("h2d", "h2d_ram"):
                self._inc(k + "_copies")
                self._inc(k + "_bytes", nbytes)
                self._inc(k + "_seconds", dt)
            self._emit(kind="ram_to_gpu", expert=e, bytes=nbytes, seconds=dt)
            if self.host_policy == "victim":                 # promote: exclusive hierarchy
                self.host_bytes -= self._payload_bytes(self.host.pop(e))
                self._inc("promotions_host_to_gpu")
            else:
                self.host.move_to_end(e)
            self.events.append(f"RAM hit expert {e} -> gpu slot {slot}")
            return
        if self.mode == "cached":
            self._inc("host_misses")
        got = fetched.get(e) or self._get_s3(e)              # evicted from RAM mid-acquire -> fetch synchronously
        raw, nbytes, s3_s = got
        self._inc("s3_gets")
        self._inc("s3_bytes", nbytes)
        self._inc("s3_seconds", s3_s)
        t1 = self.clock()
        raw_dev = {n: t.to(self.device, non_blocking=True) for n, t in raw.items()}
        self._sync()
        h2d_s = self.clock() - t1
        self._inc("h2d_copies")
        self._inc("h2d_bytes", nbytes)
        self._inc("h2d_seconds", h2d_s)
        t2 = self.clock()
        payload = self.convert(raw_dev)
        self._sync()
        conv_s = self.clock() - t2
        self._inc("convert_seconds", conv_s)
        self._copy_into_slot(slot, payload)
        self._emit(kind="s3_get", expert=e, bytes=nbytes, s3_seconds=s3_s, h2d_seconds=h2d_s, convert_seconds=conv_s)
        self.events.append(f"S3 miss expert {e} -> gpu slot {slot}")
        if self.mode == "cached" and self.host_policy == "writethrough":
            self._to_host(e, payload, why="write-through")

    # ------------------------------------------------------------------ public
    def acquire(self, expert_ids, phase=None):
        if self.mode == "cached" and self.host_policy == "authoritative":
            return self._acquire_auth(expert_ids, phase)
        ids = sorted(set(int(e) for e in expert_ids if int(e) >= 0))
        if len(ids) > self.num_slots:
            raise TooManyExperts(f"{len(ids)} distinct experts > {self.num_slots} slots; use plan_chunks()")
        with self.lock:
            self._inc("acquires")
            self._inc("experts_requested", len(ids))
            slots, pinned, filling = {}, [], None
            try:
                if self.mode == "cached":
                    for e in ids:                           # L1 lookup; pin hits first so they cannot be evicted
                        s = self.expert_slot.get(e)
                        if s is not None:
                            self.pins[s] += 1
                            pinned.append(s)
                            self.lru.move_to_end(s)
                            self._inc("gpu_hits")
                            slots[e] = s
                            self.events.append(f"GPU hit expert {e} (slot {s})")
                missing = [e for e in ids if e not in slots]
                if self.mode == "cached":                   # promote RAM hits first so victim write-backs cannot push them out
                    missing.sort(key=lambda e: 0 if e in self.host else 1)
                need_s3 = [e for e in missing if not (self.mode == "cached" and e in self.host)]
                fetched = self._prefetch(need_s3)           # overlapped L3 GETs for everything neither tier has
                for e in missing:
                    self._inc("gpu_misses" if self.mode == "cached" else "bypass_loads")
                    s = self._free_slot()
                    self.pins[s] += 1
                    pinned.append(s)
                    filling = s
                    self._fill(e, s, fetched)
                    filling = None
                    self.slot_expert[s] = e
                    if self.mode == "cached":
                        self.expert_slot[e] = s
                    self.lru.move_to_end(s)
                    slots[e] = s
            except BaseException:
                for s in pinned:                            # roll back: unpin everything this call pinned
                    self.pins[s] -= 1
                if filling is not None:                     # half-written slot must not look resident
                    self.slot_expert[filling] = None
                raise
            return Lease(self, ids, [slots[e] for e in ids])

    # ------------------------------------------------------------------ authoritative host store
    def populate_host(self):
        """Fill the host store ONCE: every expert from L3, converted to kernel format on the GPU, copied into pinned host memory.
        Booked under origin 'startup' as populate_* (these are not write-backs and are not steady-state S3 reads)."""
        assert self.mode == "cached" and self.host_policy == "authoritative"
        E = self.num_experts
        per = {n: int(t[0].numel() * t.element_size()) for n, t in self.slots.items()}
        total = sum(per.values()) * E
        if total > self.host_limit:
            raise RuntimeError(f"authoritative host store needs {total} bytes but the host budget is {self.host_limit}")
        with self.lock:
            self.host_store = {n: torch.empty((E,) + tuple(t.shape[1:]), dtype=t.dtype, device="cpu", pin_memory=bool(self.pin_host and self.cuda))
                               for n, t in self.slots.items()}
            self.expert_bytes = sum(per.values())
            prev, self.origin = self.origin, "startup"
            t0 = self.clock()
            try:
                for i in range(0, E, self.num_slots):
                    batch = list(range(i, min(E, i + self.num_slots)))
                    fetched = self._prefetch(batch)
                    for e in batch:
                        raw, nbytes, s3_s = fetched[e]
                        self._inc("s3_gets")
                        self._inc("s3_bytes", nbytes)
                        self._inc("s3_seconds", s3_s)
                        payload = self.convert({n: t.to(self.device) for n, t in raw.items()})
                        for n in self.slots:
                            self.host_store[n][e].copy_(payload[n])          # device -> host, once per expert, blocking (build time only)
                        self._inc("populate_copies")
                        self._inc("populate_bytes", self.expert_bytes)
                        self.host[e] = None                                  # membership marker for the metrics (host_resident)
                self._sync()
                self._inc("populate_seconds", self.clock() - t0)
            finally:
                self.origin = prev
            self.host_bytes = total
            self.host_complete = True
        return total

    def _pick_victim(self):
        victim = None
        for s in self.lru:                                   # 1) an empty unpinned slot
            if self.pins[s] == 0 and self.slot_expert[s] is None:
                victim = s
                break
        if victim is None:
            for s in self.lru:                               # 2) least-recently-used unpinned slot
                if self.pins[s] == 0:
                    victim = s
                    break
        if victim is None:
            self._inc("evict_blocked_pinned")
            raise NoFreeSlot("every slot pinned by in-flight lease")
        e = self.slot_expert[victim]
        if e is not None:
            self.expert_slot.pop(e, None)                    # forget the mapping; the host copy is authoritative and is NOT touched
            self.slot_expert[victim] = None
            self._inc("evictions_gpu")
        return victim

    def _enqueue_copies(self, assign, phase):
        """Enqueue the host->GPU copies of one acquire(): grouped into runs, on the copy stream, ordered by events only."""
        t0 = self.clock()
        runs = []                                            # [expert0, slot0, n]: consecutive experts into consecutive slots = ONE copy
        for e, s in sorted(assign, key=lambda x: x[1]):
            if runs and e == runs[-1][0] + runs[-1][2] and s == runs[-1][1] + runs[-1][2]:
                runs[-1][2] += 1
            else:
                runs.append([e, s, 1])
        names = list(self.slots)
        if self.cuda:
            cs = self.copy_stream
            with torch.cuda.stream(cs):
                seen = set()
                for e, s in assign:                          # a slot may be overwritten only after the last kernel that READ it finished
                    ev = self.busy.get(s)
                    if ev is not None and id(ev) not in seen:
                        seen.add(id(ev))
                        if not ev.query():
                            cs.wait_event(ev)                # device-side wait: the host does not block
                            self._inc("copy_stream_waits", 1, phase)
                start = torch.cuda.Event(enable_timing=True)
                start.record(cs)
                for e0, s0, n in runs:
                    for name in names:
                        self.slots[name][s0:s0 + n].copy_(self.host_store[name][e0:e0 + n], non_blocking=True)
                end = torch.cuda.Event(enable_timing=True)
                end.record(cs)
            for e, s in assign:
                self.slot_ready[s] = end
            self.timing_q.append(("copy", self.origin, phase, start, end))
            if len(self.timing_q) > 1024:
                self._resolve_timing()
        else:
            for e0, s0, n in runs:
                for name in names:
                    self.slots[name][s0:s0 + n].copy_(self.host_store[name][e0:e0 + n])
        nb = len(assign) * self.expert_bytes
        self._inc("h2d_copies", len(assign), phase)
        self._inc("h2d_bytes", nb, phase)
        self._inc("h2d_ram_copies", len(assign))
        self._inc("h2d_ram_bytes", nb)
        self._inc("host_hits", len(assign))
        self._inc("copy_runs", len(runs), phase)
        self._inc("h2d_issue_seconds", self.clock() - t0, phase)
        self._emit(kind="h2d_batch", phase=phase, experts=len(assign), runs=len(runs), bytes=nb)

    def _order_compute_stream(self, slot_ids, phase):
        """The kernel about to be enqueued must not read a slot before the copy that filled it: make the CURRENT stream wait (device-side)."""
        if not self.cuda:
            return
        evs, seen = [], set()
        for s in set(slot_ids):
            ev = self.slot_ready.get(s)
            if ev is None:
                continue
            if ev.query():
                self.slot_ready.pop(s, None)
            elif id(ev) not in seen:
                seen.add(id(ev))
                evs.append(ev)
        if not evs:
            return
        cur = torch.cuda.current_stream(self.device)
        w0 = torch.cuda.Event(enable_timing=True)
        w0.record(cur)
        for ev in evs:
            cur.wait_event(ev)
        w1 = torch.cuda.Event(enable_timing=True)
        w1.record(cur)
        self.timing_q.append(("wait", self.origin, phase, w0, w1))

    def _acquire_auth(self, expert_ids, phase):
        ids = sorted(set(int(e) for e in expert_ids if int(e) >= 0))
        if len(ids) > self.num_slots:
            raise TooManyExperts(f"{len(ids)} distinct experts > {self.num_slots} slots; use plan_chunks()")
        if not self.host_complete:
            raise RuntimeError("authoritative host store is not populated: refusing to serve")
        phase = phase if phase in self.PHASES else "other"
        with self.lock:
            self._inc("acquires", 1, phase)
            self._inc("experts_requested", len(ids), phase)
            slots, pinned, assign = {}, [], []
            try:
                for e in ids:                                # L1 lookup first: pin hits so they cannot be chosen as victims
                    s = self.expert_slot.get(e)
                    if s is not None:
                        self.pins[s] += 1
                        pinned.append(s)
                        self.lru.move_to_end(s)
                        self._inc("gpu_hits", 1, phase)
                        slots[e] = s
                for e in ids:
                    if e in slots:
                        continue
                    self._inc("gpu_misses", 1, phase)
                    s = self._pick_victim()
                    self.pins[s] += 1
                    pinned.append(s)
                    self.slot_expert[s], self.expert_slot[e] = e, s     # mapped now; the copy is enqueued below, before the lease is returned
                    self.lru.move_to_end(s)
                    slots[e] = s
                    assign.append((e, s))
                if assign:
                    self._enqueue_copies(assign, phase)
                self._order_compute_stream(slots.values(), phase)
            except BaseException:
                for s in pinned:
                    self.pins[s] -= 1
                for e, s in assign:                          # a half-written slot must not look resident
                    if self.slot_expert[s] == e:
                        self.slot_expert[s] = None
                        self.expert_slot.pop(e, None)
                raise
            return Lease(self, ids, [slots[e] for e in ids])

    def _release(self, lease, event):
        with self.lock:
            for s in lease.slots:
                self.pins[s] -= 1
                assert self.pins[s] >= 0
                if event is not None:
                    self.busy[s] = event
                if self.mode == "s3direct" and self.pins[s] == 0:
                    e = self.slot_expert[s]
                    self.slot_expert[s] = None               # scratch only: nothing stays resident
                    self.expert_slot.pop(e, None)
                    self.lru.move_to_end(s, last=False)

    # ------------------------------------------------------------------ experiment controls
    def set_origin(self, origin):
        assert origin in self.ORIGINS
        with self.lock:
            self.origin = origin

    def reset(self, clear_contents=True, zero_counters=True):
        """Cold-start the hierarchy between experiment phases. Refuses while any lease is outstanding."""
        with self.lock:
            if any(self.pins):
                raise NoFreeSlot("cannot reset: slots are pinned by an in-flight request")
            for s in list(self.busy):
                self._wait_busy(s)
            if self.copy_stream is not None:
                self.copy_stream.synchronize()
                self._resolve_timing(block=True)
                self.slot_ready.clear()
            if clear_contents:
                self.slot_expert = [None] * self.num_slots
                self.expert_slot.clear()
                self.lru = collections.OrderedDict((s, None) for s in range(self.num_slots))
                if self.host_policy != "authoritative":       # the authoritative store is immutable: a cold GPU start does not empty it
                    self.host.clear()
                    self.host_bytes = 0
            if zero_counters:
                self.c = {k: 0 for k in self.COUNTERS}
                self.by_origin = {o: {k: 0 for k in self.COUNTERS} for o in self.ORIGINS}
                self.by_phase = {o: {p: {k: 0 for k in self.PHASE_COUNTERS} for p in self.PHASES} for o in self.ORIGINS}
            self.events.append(f"RESET contents={clear_contents} counters={zero_counters}")

    def preload(self, ordered_experts):
        """Warm the hierarchy with `ordered_experts` (coldest first, hottest LAST), booked under origin 'preload'.
        Groups of num_slots are loaded in order, so earlier groups end up in L2 (victims) and the last group in L1."""
        if self.mode != "cached":
            raise ValueError("preload only means something in cached mode")
        seq = []
        for e in ordered_experts:
            e = int(e)
            if 0 <= e < self.num_experts and e not in seq:
                seq.append(e)
        if self.host_policy == "authoritative":              # host RAM already holds everything: warm the GPU slots only
            seq = seq[-self.num_slots:]
        with self.lock:
            prev, self.origin = self.origin, "preload"
            try:
                for i in range(0, len(seq), self.num_slots):
                    self.acquire(seq[i:i + self.num_slots]).release()
                self._sync()
            finally:
                self.origin = prev
        return seq

    def snapshot(self):
        with self.lock:
            self._resolve_timing()
            d = dict(self.c)
            d.update(mode=self.mode, host_policy=self.host_policy, num_experts=self.num_experts, gpu_slots=self.num_slots,
                     gpu_resident=sorted(self.expert_slot), host_resident=sorted(self.host),
                     host_bytes=self.host_bytes, host_limit_bytes=self.host_limit, origin=self.origin,
                     by_origin={o: dict(v) for o, v in self.by_origin.items()},
                     by_phase={o: {p: dict(v) for p, v in ph.items()} for o, ph in self.by_phase.items()},
                     host_complete=self.host_complete, expert_bytes=self.expert_bytes, timing_pending=len(self.timing_q),
                     pinned_slots=sum(1 for p in self.pins if p), recent=list(self.events)[-12:])
            return d
