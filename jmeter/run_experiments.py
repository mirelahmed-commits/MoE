#!/usr/bin/env python3
"""Run the expert-cache experiments phase by phase through JMeter (stdlib only).

Runs on the Mac (JMeter in Docker, reaching the SSM tunnel at host.docker.internal) or on the optional CPU driver.
ONE phase = one JMeter run. Between phases this script talks to the lab proxy:
    POST /lab/control   reset_cache | reset_counters | preload | origin | trace   (plugin acknowledges)
    POST /lab/phase     explicit start/end markers, server-side timestamp + cache-counter snapshot
    GET  /lab/metrics   snapshot saved before and after every phase (deltas = what that phase caused)

Experiments (--experiments, letters combine: ABCD runs as one chain WITHOUT clearing the cache between phases)
  CAL  calibration: per-domain expert frequencies from the `cal` prompts -> calibration.json
  A    cold cache        reset, then distinct tech_gpu prompts
  B    same-domain warm  more distinct tech_gpu prompts, cache NOT cleared
  C    domain transition leisure travel prompts, cache not cleared
  D    return            tech_gpu again (distinct prompts), cache not cleared: are the old experts still in L1/L2?
  E    mixed             all five domains interleaved in a seeded random order, cold start
  F    preload           arms {lru, global, domain} on the SAME held-out prompts (needs calibration.json), cached mode only
  M    mode comparison   for each concurrency in --concurrency-list: cold cache, JMeter phase + streaming phase (TTFT/ITL)
  T    trace             concurrency 1, router tracing ON (ids + mixing weights); for reuse / prefill-vs-decode analysis
  K    capacity ladder: closed-loop concurrency steps (streaming probe), SLO verdict per step, early stop; --ctx-tokens N makes
       every prompt a distinct ~N-token long-context request so KV capacity can bind
  P    parity            fixed prompt set at temperature 0 through the streaming probe; compare modes with analysis/parity.py
  W    six-phase chain, cache NEVER cleared after the first reset: tech, tech, travel, travel, return-tech, mixed (--chain-n each)
  S    sustained         --sustained-minutes of shuffled mixed traffic in epochs (explicit boundaries), cache never reset

Prompts are handed out by a per-(domain, split) cursor, so no prompt repeats inside a campaign (sustained runs wrap the
pool and say so). Same --seed => the same prompts in the same order in every mode.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import benchlib  # noqa: E402
import stream_probe  # noqa: E402
import workload  # noqa: E402

DOMS = list(workload.DOMAINS)


# ----------------------------------------------------------------------------- lab proxy client
class Lab:
    def __init__(self, base):
        self.base = base.rstrip("/")

    def call(self, method, path, body=None, timeout=1000):
        req = urllib.request.Request(self.base + path, method=method,
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {}

    def metrics(self):
        return self.call("GET", "/lab/metrics", timeout=30)[1]

    def control(self, **cmd):
        code, res = self.call("POST", "/lab/control", cmd)
        if code == 409:
            print(f"    (control {cmd.get('cmd')} skipped: no expert-cache plugin in this mode)")
            return None
        if code != 200:
            raise SystemExit(f"control {cmd} failed: {code} {res}")
        return res

    def mark(self, name, event, meta=None):
        self.call("POST", "/lab/phase", {"name": name, "event": event, "meta": meta or {}}, timeout=30)


# ----------------------------------------------------------------------------- JMeter runner
def run_jmeter(a, tsv, out_dir, label, threads):
    env = {"HOST": a.jmeter_host, "PORT": str(a.jmeter_port), "THREADS": str(threads), "DURATION_S": str(a.duration_s),
           "MAX_TOKENS": str(a.max_tokens), "TEMPERATURE": "0", "GEN_SEED": str(a.gen_seed), "RUN_LABEL": label,
           "THINK_MS": str(a.think_ms), "RAMP_S": str(a.ramp_s),
           "RECYCLE": "true" if getattr(a, "recycle", False) else "false", "STOP_EOF": "false" if getattr(a, "recycle", False) else "true"}
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.runner == "local":
        e = {**os.environ, **env, "OUT": str(out_dir), "PROMPT_FILE": str(tsv)}
        return subprocess.call(["sh", str(Path(__file__).parent / "run_in_container.sh")], env=e)
    name = f"labjm-{int(time.time() * 1000)}"
    cmd = ["docker", "create", "--name", name, "--add-host=host.docker.internal:host-gateway"]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    subprocess.check_call(cmd + [a.image], stdout=subprocess.DEVNULL)
    try:
        subprocess.check_call(["docker", "cp", str(tsv), f"{name}:/jmeter/data/phase.tsv"])
        rc = subprocess.call(["docker", "start", "-a", name], stdout=subprocess.DEVNULL)
        subprocess.call(["docker", "cp", f"{name}:/results/.", str(out_dir)], stdout=subprocess.DEVNULL)
    finally:
        subprocess.call(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL)
    return rc


# ----------------------------------------------------------------------------- campaign
class Campaign:
    def __init__(self, a):
        self.a, self.lab = a, Lab(a.base)
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.prompts = workload.load(a.data)
        self.pool = workload.Pool(self.prompts, a.seed)
        self.phases = []
        self.cal = None

    def phase(self, name, rows, pre=(), threads=None, jmeter=True, stream=False, trace=False, max_tokens=None, meta=None):
        a, threads = self.a, threads or self.a.concurrency
        d = self.out / name
        d.mkdir(parents=True, exist_ok=True)
        print(f"\n=== phase {name}: {len(rows)} prompts, {threads} concurrent, max_tokens={max_tokens or a.max_tokens}")
        for cmd in pre:
            print(f"    control {cmd}")
            self.lab.control(**cmd)
        self.lab.control(cmd="origin", name="inference")
        if trace:
            self.lab.control(cmd="trace", on=True)
        before = self.lab.metrics()
        json.dump(before, open(d / "metrics_before.json", "w"))
        self.lab.mark(name, "start", {"rows": len(rows), "threads": threads, "domains": sorted({r["domain"] for r in rows})})
        t0 = time.time()
        rc = None
        if jmeter:
            tsv = d / "phase.tsv"
            workload.write_phase_tsv(tsv, rows, name)
            rc = run_jmeter(a, tsv, d / "jmeter", name, threads)
        probe = None
        if stream:
            recs = stream_probe.run_probe(a.base, rows, threads, max_tokens or a.max_tokens, 0.0, a.gen_seed, phase=name, run=a.label,
                                          out_path=str(d / "stream.jsonl"))
            probe = stream_probe.summarize(recs)
            json.dump(probe, open(d / "stream_summary.json", "w"), indent=1)
        t1 = time.time()
        self.lab.mark(name, "end", {"jmeter_rc": rc})
        after = self.lab.metrics()
        json.dump(after, open(d / "metrics_after.json", "w"))
        if trace:
            self.lab.control(cmd="trace", on=False)
        rec = {"name": name, "t_start": t0, "t_end": t1, "rows": len(rows), "threads": threads, "jmeter_rc": rc,
               "domains": sorted({r["domain"] for r in rows}), "prompt_ids": [r["id"] for r in rows],
               "max_tokens": max_tokens or a.max_tokens, "stream": probe, **(meta or {})}
        json.dump(rec, open(d / "phase.json", "w"), indent=1)
        with open(self.out / "phases.jsonl", "a") as f:
            f.write(json.dumps({k: v for k, v in rec.items() if k != "prompt_ids"}) + "\n")
        self.phases.append(rec)
        print(f"    done in {t1 - t0:.0f}s (jmeter rc={rc})")
        return rec

    def take(self, domains, n, split="eval", order="sequential"):
        per = {d: self.pool.take(d, split, n, self.a.length) for d in domains}
        return workload.order_rows(per, order, self.a.seed)

    # ------------------------------------------------------------------ experiments
    def calibrate(self):
        print("\n##### CAL  per-domain expert frequencies from calibration prompts (never used for evaluation)")
        cal = {"meta": {"seed": self.a.seed, "n_per_domain": self.a.cal_n, "split": "cal"}, "layers": {}}
        for dom in DOMS:
            rows = self.take([dom], self.a.cal_n, split="cal")
            self.phase(f"CAL_{dom}", rows, pre=[{"cmd": "reset_cache"}], threads=self.a.concurrency)
            m = json.load(open(self.out / f"CAL_{dom}" / "metrics_after.json"))
            for li, layer in (m.get("layers") or {}).items():
                counts = layer["stats"]["inference"]["route"]
                cal["layers"].setdefault(li, {})[dom] = counts
        json.dump(cal, open(self.out / "calibration.json", "w"))
        self.cal = cal
        return cal

    def exp_ABCD(self, letters):
        n = self.a.requests
        tech, travel = "tech_gpu", "travel"
        if "A" in letters:
            self.phase("A_cold_tech", self.take([tech], n), pre=[{"cmd": "reset_cache"}])
        if "B" in letters:
            self.phase("B_warm_tech", self.take([tech], n))
        if "C" in letters:
            self.phase("C_transition_travel", self.take([travel], n))
        if "D" in letters:
            self.phase("D_return_tech", self.take([tech], n))

    def exp_E(self):
        n = self.a.requests
        rows = self.take(DOMS, n, order=self.a.order)
        self.phase("E_mixed_all_domains", rows, pre=[{"cmd": "reset_cache"}], meta={"order": self.a.order})

    def exp_F(self):
        cal = self.cal or json.load(open(self.a.calibration or self.out / "calibration.json"))
        m = self.lab.metrics()
        if m.get("mode") != "cached":
            raise SystemExit("F needs the server in cached mode (preload means nothing when nothing is retained)")
        for li, layer in m["layers"].items():
            rel = layer["resident_release"]
            per_expert = rel["slot_bytes"] / rel["gpu_slots"]
            host_n = int(layer["cache"]["host_limit_bytes"] // per_expert)
            gpu_n = layer["cache"]["gpu_slots"]
            budget = gpu_n + host_n
            print(f"\n##### F  layer {li}: preload budget = {gpu_n} GPU + {host_n} RAM experts")
            glob = [sum(cal["layers"][li][d][e] for d in DOMS) for e in range(len(cal["layers"][li][DOMS[0]]))]
            for dom in self.a.f_domains:
                rows = self.take([dom], self.a.requests)                # the SAME held-out rows for all three arms
                dom_counts = cal["layers"][li][dom]
                def top(counts):
                    order = sorted(range(len(counts)), key=lambda e: (-counts[e], e))[:budget]
                    return order[::-1]                                  # coldest first, hottest last (-> ends up in L1)
                arms = {"lru": [], "global": top(glob), "domain": top(dom_counts)}
                for arm, experts in arms.items():
                    pre = [{"cmd": "reset_cache"}] + ([{"cmd": "preload", "layer": int(li), "experts": experts}] if experts else [])
                    self.phase(f"F_{dom}_{arm}", rows, pre=pre, jmeter=not self.a.f_stream, stream=self.a.f_stream,
                               meta={"arm": arm, "preloaded": len(experts), "layer": li, "budget": budget})

    def exp_W(self):
        n = self.a.chain_n
        seq = [("W1_tech_cold", ["tech_gpu"], n), ("W2_tech_warm", ["tech_gpu"], n), ("W3_travel_transition", ["travel"], n),
               ("W4_travel_warm", ["travel"], n), ("W5_tech_return", ["tech_gpu"], n), ("W6_mixed", DOMS, -(-n // len(DOMS)))]
        for i, (name, doms, per) in enumerate(seq):
            rows = self.take(doms, per, order="shuffled" if len(doms) > 1 else "sequential")[:n]
            self.phase(name, rows, pre=[{"cmd": "reset_cache"}] if i == 0 else [], meta={"chain": "W", "step": i + 1})

    def n_for(self, c):
        """Total requests for a load step at concurrency c. Default: --requests prompts PER DOMAIN (old behaviour). With
        --requests-per-conc K: clamp(K*c, --min-n, --max-n) in total, so every concurrency gets a comparable number of waves."""
        a = self.a
        return None if not a.requests_per_conc else max(a.min_n, min(a.max_n, a.requests_per_conc * c))

    def rows_for(self, c):
        n = self.n_for(c)
        if n is None:
            return self.take(DOMS, self.a.requests, order="shuffled")
        return self.take(DOMS, -(-n // len(DOMS)), order="shuffled")[:n]

    def exp_M(self):
        for c in self.a.concurrency_list:
            rows = self.rows_for(c)
            self.phase(f"M_jmeter_c{c}", rows, pre=[{"cmd": "reset_cache"}], threads=c, meta={"concurrency": c})
            rows2 = self.rows_for(c)
            self.phase(f"M_stream_c{c}", rows2, pre=[{"cmd": "reset_cache"}], threads=c, jmeter=False, stream=True,
                       meta={"concurrency": c})

    def ladder_rows(self, n, step):
        if self.a.ctx_tokens:
            return benchlib.long_rows(self.prompts, n, self.a.ctx_tokens, self.a.seed, start=self._long_cursor)
        return self.take(DOMS, -(-n // len(DOMS)), order="shuffled")[:n]

    def exp_K(self):
        """Capacity ladder. One cache reset (and one unmeasured warm-up step) at the start, then NO reset between steps, so each
        step runs against the cache state the previous load left behind (sustained traffic, not a cold start)."""
        a = self.a
        slo = {"ttft_p95_s": a.slo_ttft_p95_s, "e2e_p95_s": a.slo_e2e_p95_s, "max_error_rate": a.slo_max_error_rate}
        self._long_cursor = 0
        warm_n = max(8, a.warmup_n)
        rows = self.ladder_rows(warm_n, "warmup")
        self._long_cursor += len(rows)
        self.phase("K_warmup", rows, pre=[{"cmd": "reset_cache"}], threads=min(4, a.ladder[0]), jmeter=False, stream=True,
                   meta={"warmup": True, "ctx_tokens": a.ctx_tokens})
        steps, viol, stopped = [], 0, None
        for c in a.ladder:
            n = max(a.min_n, min(a.max_n, a.requests_per_conc * c))
            rows = self.ladder_rows(n, c)
            self._long_cursor += len(rows)
            name = f"K_c{c:03d}"
            rec = self.phase(name, rows, threads=c, jmeter=False, stream=True,
                             meta={"concurrency": c, "ctx_tokens": a.ctx_tokens, "slo": slo})
            recs = benchlib.load_jsonl(self.out / name / "stream.jsonl")
            st = benchlib.step_stats(recs, rec["t_end"] - rec["t_start"])
            passed, why = benchlib.slo_check(st, slo)
            st.update(concurrency=c, slo_pass=passed, slo_violations=why)
            steps.append(st)
            print(f"    c={c}: ttft p95 {st['ttft_p95_s']} e2e p95 {st['e2e_p95_s']} out {st['out_tok_per_s']} tok/s "
                  f"failed {st['failed']}/{st['requests']}  SLO {'PASS' if passed else 'FAIL ' + '; '.join(why)}")
            viol = 0 if passed else viol + 1
            if st["error_rate"] is not None and st["error_rate"] > 0.2:
                stopped = f"error rate {st['error_rate']} at c={c}: stopping this ladder (engine unhealthy or overloaded)"
                break
            if viol >= a.stop_after_violations:
                stopped = f"{viol} consecutive SLO violations (last c={c})"
                break
        json.dump({"slo": slo, "ladder": a.ladder, "ctx_tokens": a.ctx_tokens, "max_tokens": a.max_tokens, "steps": steps,
                   "stopped_reason": stopped, "highest_passing_concurrency": max([s_["concurrency"] for s_ in steps if s_["slo_pass"]], default=None)},
                  open(self.out / "ladder.json", "w"), indent=1)
        print(f"ladder done: {stopped or 'all steps run'}")

    def exp_Q(self):
        """Quality check: 40 fixed questions with expected answers, temperature 0, exact-match graded. Same prompts in every mode."""
        items = benchlib.quality_items()
        d = self.out / "Q_quality"
        d.mkdir(parents=True, exist_ok=True)
        self.lab.control(cmd="origin", name="inference")
        before = self.lab.metrics()
        self.lab.mark("Q_quality", "start")
        recs = stream_probe.run_probe(self.a.base, items, min(4, self.a.concurrency), self.a.quality_max_tokens, 0.0, self.a.gen_seed,
                                      phase="Q_quality", run=self.a.label, out_path=str(d / "outputs.jsonl"))
        self.lab.mark("Q_quality", "end")
        json.dump(before, open(d / "metrics_before.json", "w"))
        json.dump(self.lab.metrics(), open(d / "metrics_after.json", "w"))
        by = {r["prompt_id"]: r for r in recs}
        rows, ok, parsed = [], 0, 0
        for it in items:
            r = by.get(it["id"], {})
            ans, correct = benchlib.grade(r.get("text"), it["expected"]) if r.get("ok") else (None, False)
            ok += correct
            parsed += ans is not None
            rows.append({"id": it["id"], "expected": it["expected"], "answer": ans, "correct": correct, "ok": bool(r.get("ok")),
                         "finish": r.get("finish_reason"), "completion_tokens": r.get("completion_tokens")})
        summ = {"n": len(items), "correct": ok, "accuracy": round(ok / len(items), 4), "parsed": parsed, "request_failures": sum(not by.get(i["id"], {}).get("ok") for i in items),
                "truncated": sum(1 for r in rows if r["finish"] == "length"), "max_tokens": self.a.quality_max_tokens, "rows": rows}
        json.dump(summ, open(d / "quality.json", "w"), indent=1)
        print(f"quality: {ok}/{len(items)} correct, {parsed} parsed, {summ['truncated']} truncated at max_tokens, {summ['request_failures']} failed")

    def exp_T(self):
        for dom in DOMS:
            rows = self.take([dom], self.a.trace_n)
            self.phase(f"T_trace_{dom}", rows, pre=[{"cmd": "reset_cache"}], threads=1, trace=True, max_tokens=self.a.trace_tokens)

    def exp_P(self):
        rows = stream_probe.parity_rows(self.prompts)
        d = self.out / "P_parity"
        d.mkdir(parents=True, exist_ok=True)
        self.lab.control(cmd="origin", name="inference")
        self.lab.mark("P_parity", "start")
        recs = stream_probe.run_probe(self.a.base, rows, 1, 64, 0.0, self.a.gen_seed, phase="P_parity", run=self.a.label,
                                      logprobs=True, out_path=str(d / "outputs.jsonl"))
        self.lab.mark("P_parity", "end")
        json.dump(stream_probe.summarize(recs), open(d / "stream_summary.json", "w"), indent=1)
        print(f"parity set: {len(rows)} prompts -> {d / 'outputs.jsonl'}")

    def exp_S(self):
        """Sustained closed-loop JMeter load in epochs. Only the duration cap ends an epoch (the prompt file is RECYCLED if it runs out),
        every epoch is checked to have lasted its full length, and the loop keeps adding epochs until the requested load time is reached."""
        a = self.a
        epoch_s, total_s = a.epoch_minutes * 60, a.sustained_minutes * 60
        n_epochs = max(1, total_s // epoch_s)
        a.duration_s = epoch_s                                   # JMeter's own cap ends each epoch
        a.recycle = True
        self.lab.control(cmd="reset_cache")
        pool_total = sum(len([r for r in self.prompts if r["domain"] == d and r["split"] == "eval"]) for d in DOMS)
        loaded, k, epochs = 0.0, 0, []
        while k < n_epochs + 3 and (k < n_epochs or loaded < 0.97 * total_s):
            k += 1
            # rows an epoch could consume at a 3 s/request lower bound, capped at the pool; JMeter recycles beyond that
            per = min(pool_total, max(a.requests, -(-epoch_s * a.concurrency // 3)))
            rows = self.take(DOMS, -(-per // len(DOMS)), order="shuffled")
            rec = self.phase(f"S_epoch{k:02d}", rows, threads=a.concurrency, meta={"epoch": k, "epoch_seconds": epoch_s, "rows_supplied": len(rows), "recycled": True})
            wall = rec["t_end"] - rec["t_start"]
            jtl = self.out / f"S_epoch{k:02d}" / "jmeter" / "run.jtl"
            ids, n_req = set(), 0
            try:
                import csv as _csv
                for r in _csv.DictReader(open(jtl)):
                    if r["label"].startswith("chat"):
                        n_req += 1
                        ids.add(r.get("prompt_id"))
            except OSError:
                pass
            short = wall < 0.95 * epoch_s
            epochs.append({"epoch": k, "wall_s": round(wall, 1), "requests": n_req, "distinct_prompts": len(ids), "rows_supplied": len(rows), "short": short})
            loaded += wall
            print(f"    epoch {k}: {wall:.0f}s of {epoch_s}s, {n_req} requests, {len(ids)} distinct prompts (rows supplied {len(rows)}){'  SHORT EPOCH' if short else ''}")
        a.recycle = False
        summ = {"requested_minutes": a.sustained_minutes, "epoch_minutes": a.epoch_minutes, "loaded_minutes": round(loaded / 60, 1), "epochs": epochs,
                "short_epochs": [e["epoch"] for e in epochs if e["short"]], "pool_wraps": self.pool.wraps, "pool_size": pool_total, "concurrency": a.concurrency,
                "full_length_reached": loaded >= 0.97 * total_s}
        json.dump(summ, open(self.out / "sustained_summary.json", "w"), indent=1)
        print(f"sustained: {summ['loaded_minutes']} min loaded (wanted {a.sustained_minutes}); short epochs {summ['short_epochs']}; pool wraps (prompt reuse) {self.pool.wraps}")
        if not summ["full_length_reached"]:
            raise SystemExit(f"sustained run reached only {summ['loaded_minutes']} of {a.sustained_minutes} minutes of load")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", required=True, help="e.g. ABCD, E, F, CAL, M, T, P, S (letters combine)")
    ap.add_argument("--label", required=True, help="run label, e.g. cached-c4; recorded in every file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:8080", help="lab proxy as seen from this script (the SSM tunnel)")
    ap.add_argument("--jmeter-host", default="host.docker.internal", help="lab proxy as seen from the JMeter container")
    ap.add_argument("--jmeter-port", type=int, default=8080)
    ap.add_argument("--runner", choices=["docker", "local"], default="docker")
    ap.add_argument("--image", default="moe-lab-jmeter")
    ap.add_argument("--data", default=str(Path(__file__).parent / "data"))
    ap.add_argument("--seed", type=int, default=20260101, help="prompt order seed")
    ap.add_argument("--gen-seed", type=int, default=1234, help="sampling seed sent to vLLM")
    ap.add_argument("--requests", type=int, default=30, help="prompts per phase (per domain for ABCD/F)")
    ap.add_argument("--requests-per-conc", type=int, default=0, help="size each M/K step as clamp(K*concurrency, --min-n, --max-n) TOTAL requests")
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--max-n", type=int, default=256)
    ap.add_argument("--ladder", type=lambda x: [int(v) for v in x.split(",")], default=[4, 8, 16, 32, 64], help="K: concurrency steps")
    ap.add_argument("--warmup-n", type=int, default=24)
    ap.add_argument("--ctx-tokens", type=int, default=0, help="K: every prompt is a distinct ~N-token long-context request (0 = corpus prompts)")
    ap.add_argument("--slo-ttft-p95-s", type=float, default=3.0)
    ap.add_argument("--slo-e2e-p95-s", type=float, default=12.0)
    ap.add_argument("--slo-max-error-rate", type=float, default=0.0)
    ap.add_argument("--stop-after-violations", type=int, default=2)
    ap.add_argument("--quality-max-tokens", type=int, default=700)
    ap.add_argument("--chain-n", type=int, default=100, help="prompts per phase in the W chain")
    ap.add_argument("--cal-n", type=int, default=40, help="calibration prompts per domain")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--concurrency-list", type=lambda s: [int(x) for x in s.split(",")], default=[1, 4, 8])
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--length", choices=["mixed", "short", "long"], default="mixed")
    ap.add_argument("--order", choices=["sequential", "interleaved", "shuffled"], default="shuffled")
    ap.add_argument("--duration-s", type=int, default=1800, help="cap per JMeter run")
    ap.add_argument("--think-ms", type=int, default=0)
    ap.add_argument("--ramp-s", type=int, default=0)
    ap.add_argument("--f-domains", type=lambda s: s.split(","), default=["tech_gpu", "travel"])
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--f-stream", action="store_true", help="F arms run through the streaming probe (TTFT/ITL) instead of JMeter, so no arm sees a cache warmed by another measurement")
    ap.add_argument("--trace-n", type=int, default=12)
    ap.add_argument("--trace-tokens", type=int, default=64)
    ap.add_argument("--sustained-minutes", type=int, default=60)
    ap.add_argument("--epoch-minutes", type=int, default=10)
    a = ap.parse_args()

    c = Campaign(a)
    meta = c.lab.metrics()
    print(f"server mode: {meta.get('mode')}  plugin: {meta.get('plugin')}  targets: {meta.get('targets')}")
    json.dump({"args": vars(a), "server_at_start": meta, "prompts_sha256": json.load(open(Path(a.data) / "prompts_meta.json"))["sha256"],
               "started": time.time()}, open(c.out / "campaign.json", "w"), indent=1)
    ex = a.experiments.upper()
    if "CAL" in ex:
        c.calibrate()
        ex = ex.replace("CAL", "")
    if any(x in ex for x in "ABCD"):
        c.exp_ABCD(set(ex) & set("ABCD"))
    if "W" in ex:
        c.exp_W()
    if "E" in ex:
        c.exp_E()
    if "F" in ex:
        c.exp_F()
    if "M" in ex:
        c.exp_M()
    if "T" in ex:
        c.exp_T()
    if "P" in ex:
        c.exp_P()
    if "K" in ex:
        c.exp_K()
    if "Q" in ex:
        c.exp_Q()
    if "S" in ex:
        c.exp_S()
    print(f"\nall phases written under {c.out}")


if __name__ == "__main__":
    main()
