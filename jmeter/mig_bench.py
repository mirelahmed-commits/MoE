#!/usr/bin/env python3
"""MIG packing pilot (bench.py --plan mig): does all-layer expert offload let one H100 serve MORE usable replicas than resident weights?

Arms, all on the SAME physical GPU, same corpus, same arrival schedule, same targets:
  F_res   1 resident replica on the whole GPU (MIG off)                                        -> the per-GPU baseline
  (MIG)   enable MIG, create N real slices (default 2 x 3g.40gb), record their UUIDs and sizes
  M_res   N resident replicas, one per slice, started together                                 -> does resident ALREADY pack?
  M_off   N offloaded replicas (all 40 layers cached, host-RAM authoritative), one per slice   -> does offload pack / serve better?
Per arm: startup time, actual VRAM (per slice), KV tokens, host RAM, quality (the fixed 40 questions + needles, per replica), then the
long-context ladder replayed open-loop with arrivals split round-robin across the replicas; offloaded arms also record per-replica copy
and wait counters (prefill/decode), write-backs and S3 reads for the exact load window.
Reuses Bench's logging, S3 sync, worker export, finalize and shutdown. Nothing here talks to AWS except through the worker proxy and S3 sync.
"""
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import allayer_checks as AC                                                     # noqa: E402
from bench import Bench, StageFailed                                            # noqa: E402

PORTS = {"r1": 8001, "r2": 8002, "r3": 8003}


class MigBench(Bench):
    # ------------------------------------------------------------------ plan (for plan.json / --plan-only)
    def plan(self):
        a = self.a
        n = a.mig_count
        return [{"group": "F", "id": "F_res", "mode": "resident-eager", "restart": {"replicas": 1, "device": "whole GPU"}, "est_min": 18, "plan_stages": []},
                {"group": "M", "id": "MIG_setup", "mode": "-", "restart": {"profile": a.mig_profile, "count": n}, "est_min": 3, "plan_stages": []},
                {"group": "M", "id": "M_res", "mode": "resident-eager", "restart": {"replicas": n, "device": a.mig_profile}, "est_min": 19, "plan_stages": []},
                {"group": "M", "id": "M_off", "mode": "cached", "restart": {"replicas": n, "device": a.mig_profile, "slots": a.mig_slots}, "est_min": 22, "plan_stages": []}]

    # ------------------------------------------------------------------ helpers
    def call(self, method, path, body=None, timeout=300, ok=(200,)):
        code, res = self.w.call(method, path, body, timeout=timeout)
        if code not in ok:
            raise StageFailed(f"{method} {path} -> {code}: {str(res)[:600]}")
        return res

    def save_json(self, arm, name, obj):
        d = self.dir / arm["id"]
        d.mkdir(parents=True, exist_ok=True)
        json.dump(obj, open(d / name, "w"), indent=1, default=str)

    def start_mem_sampler(self, path):
        stop = threading.Event()

        def run():
            with open(path, "w") as f:
                f.write("ts,total_used_mib,devices\n")
                while not stop.is_set():
                    code, g = self.w.call("GET", "/lab/admin/gpu_mem", timeout=10)
                    if code == 200:
                        devs = ";".join(f"{d.get('uuid') or d.get('index')}={d.get('used_mib')}/{d.get('total_mib')}" for d in g.get("mig") or [])
                        f.write(f"{time.time():.1f},{g.get('memory_used_mib')},{devs}\n")
                        f.flush()
                    stop.wait(1.0)
        th = threading.Thread(target=run, daemon=True)
        th.start()
        self.sampler_stop = (stop, th)

    @staticmethod
    def mem_summary(path, windows, idle_window):
        rows = []
        try:
            for line in open(path).read().splitlines()[1:]:
                ts, tot, devs = (line.split(",", 2) + ["", ""])[:3]
                per = {}
                for kv in filter(None, devs.split(";")):
                    k, _, v = kv.partition("=")
                    u, _, t = v.partition("/")
                    per[k] = (float(u) if u not in ("", "None") else None, float(t) if t not in ("", "None") else None)
                rows.append((float(ts), float(tot) if tot not in ("", "None") else None, per))
        except OSError:
            return {}
        out = {"samples": len(rows)}
        def agg(sel):
            tots = [r[1] for r in sel if r[1] is not None]
            per = {}
            for r in sel:
                for k, (u, t) in r[2].items():
                    if u is not None:
                        per.setdefault(k, {"used": [], "total": t})["used"].append(u)
            return {"total_median_mib": statistics.median(tots) if tots else None, "total_max_mib": max(tots) if tots else None,
                    "devices": {k: {"median_mib": statistics.median(v["used"]), "max_mib": max(v["used"]), "total_mib": v["total"]} for k, v in per.items()}}
        load = [r for r in rows if any(a <= r[0] <= b for a, b in windows)]
        idle = [r for r in rows if idle_window[0] <= r[0] <= idle_window[1]]
        out["idle"], out["load"], out["any"] = agg(idle), agg(load), agg(rows)
        return out

    def wait_replicas(self, arm, names, timeout_s):
        t0, last = time.time(), 0
        while time.time() - t0 < timeout_s:
            code, st = self.w.call("GET", "/lab/admin/replicas", timeout=90)
            reps = (st or {}).get("replicas", {}) if code == 200 else {}
            bad = {n: r for n, r in reps.items() if n in names and (r["container"]["state"] in ("exited", "dead") or r["log"].get("cuda_oom") or r["log"].get("lab_fatal"))}
            if bad:
                self.save_json(arm, "replicas_failed.json", st)
                return False, st, {n: {"container": r["container"], "log": r["log"]} for n, r in bad.items()}
            if all(n in reps and reps[n]["healthy"] for n in names):
                return True, st, {}
            if time.time() - last > 60:
                self.log(f"  waiting for {names}: " + ", ".join(f"{n}={reps.get(n, {}).get('container', {}).get('state', 'absent')}"
                                                                 f"{'/healthy' if reps.get(n, {}).get('healthy') else ''}" for n in names))
                last = time.time()
            if self.usable() < 120:
                raise StageFailed("deadline reached while waiting for replicas to start")
            time.sleep(10)
        code, st = self.w.call("GET", "/lab/admin/replicas", timeout=90)
        return False, st, {"timeout": f"not healthy after {timeout_s / 60:.0f} min"}

    def warm(self, name):
        body = json.dumps({"model": "qwen4-int4", "messages": [{"role": "user", "content": "What is 12 + 30? Answer with the number only."}],
                           "max_tokens": 16, "temperature": 0}).encode()
        req = urllib.request.Request(f"http://{self.a.worker}:{PORTS[name]}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                j = json.loads(r.read())
                return {"ok": True, "text": (j["choices"][0]["message"].get("content") or "")[:80]}
        except Exception as e:                                                 # noqa: BLE001
            return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200]}

    def run_al(self, arm, name, extra, timeout_s):
        out = self.dir / arm["id"] / name
        out.mkdir(parents=True, exist_ok=True)
        timeout_s = min(timeout_s, max(0, self.usable()))
        if timeout_s < 60:
            raise StageFailed(f"{arm['id']}/{name}: no time left before the export reserve")
        argv = [sys.executable, str(HERE / "allayer_run.py")] + extra + ["--out", str(out)]
        rec = {"name": name, "argv": argv, "t_start": time.time(), "timeout_s": timeout_s}
        self.log(f"  stage {arm['id']}/{name} (timeout {timeout_s / 60:.0f} min)")
        with open(out / "stage.log", "w") as lg:
            p = subprocess.Popen(argv, stdout=lg, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rec["rc"] = p.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                rec["rc"], rec["timed_out"] = None, True
                self.kill_group(p)
        rec["t_end"] = time.time()
        rec["wall_s"] = round(rec["t_end"] - rec["t_start"], 1)
        arm["stages"].append(rec)
        self.sync(self.dir / arm["id"], f"{arm['id']}/driver")
        return rec

    def quality(self, arm, names):
        procs = []
        for n in names:
            out = self.dir / arm["id"] / f"Q_{n}"
            out.mkdir(parents=True, exist_ok=True)
            argv = [sys.executable, str(HERE / "allayer_run.py"), "quality", "--quality", self.wl["quality"], "--concurrency", str(self.a.mig_quality_conc),
                    "--timeout-s", "600", "--base", f"http://{self.a.worker}:{PORTS[n]}", "--out", str(out)]
            procs.append((n, out, subprocess.Popen(argv, stdout=open(out / "stage.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)))
        res = {}
        t0 = time.time()
        for n, out, p in procs:
            try:
                p.wait(timeout=max(60, 900 - (time.time() - t0)))
            except subprocess.TimeoutExpired:
                self.kill_group(p)
            try:
                res[n] = json.load(open(out / "quality_summary.json"))
            except (OSError, ValueError):
                res[n] = {"error": "no quality summary"}
        self.log(f"  quality [{arm['id']}]: " + "; ".join(f"{n} short {(q.get('short') or {}).get('correct')}/{(q.get('short') or {}).get('n')}, "
                                                          f"needle {(q.get('needle') or {}).get('correct')}/{(q.get('needle') or {}).get('n')}" for n, q in res.items()))
        return res

    def replica_metrics(self, n):
        code, m = self.w.call("GET", f"/lab/admin/replica_metrics?name={n}", timeout=60)
        return m if code == 200 else {}

    def control(self, n, cmd, **kw):
        code, res = self.w.call("POST", "/lab/admin/replica_control", {"name": n, "cmd": cmd, **kw}, timeout=360)
        if code != 200:
            raise StageFailed(f"replica {n} control {cmd}: {code} {str(res)[:300]}")
        return res

    def host_mem(self):
        code, m = self.w.call("GET", "/lab/admin/host_mem_all", timeout=60)
        return m if code == 200 else {}

    def smi(self, arm, tag):
        code, t = self.w.call("GET", "/lab/admin/smi_text", timeout=90)
        if code == 200:
            d = self.dir / arm["id"]
            d.mkdir(parents=True, exist_ok=True)
            (d / f"nvidia-smi-q_{tag}.txt").write_text(t.get("q", ""))
            (d / f"nvidia-smi_{tag}.txt").write_text(t.get("table", ""))

    def ladder_args(self, names):
        a = self.a
        n_r = len(a.mig_ladder.split(","))
        total = n_r * a.mig_rung_s
        return (["replay", "--corpus", self.wl["corpus"], "--schedule", self.wl["schedule"], "--stage-s", str(a.mig_rung_s),
                 "--request-timeout-s", str(a.mig_req_timeout_s), "--save-text-every", "20", "--hard-stop-s", str(total + a.mig_req_timeout_s + 30),
                 "--base", ",".join(f"http://{a.worker}:{PORTS[n]}" for n in names), "--telemetry-base", self.w.base,
                 "--replica-ports", ",".join(str(PORTS[n]) for n in names), "--replica-names", ",".join(names), "--gpu-path", "/lab/admin/gpu_mem"],
                total + a.mig_req_timeout_s + 240)

    # ------------------------------------------------------------------ one arm: start replicas, check fit, quality, ladder
    def run_arm_mig(self, arm, specs):
        names = [s["name"] for s in specs]
        arm.update(stages=[], t_start=time.time(), replicas=specs)
        adir = self.dir / arm["id"]
        adir.mkdir(parents=True, exist_ok=True)
        self.log(f"=== ARM {arm['id']} mode={arm['mode']} replicas={[(s['name'], s['device'][:24]) for s in specs]}")
        res = self.call("POST", "/lab/admin/replicas", {"action": "start", "replicas": specs}, timeout=600)
        self.save_json(arm, "start.json", res)
        if not res.get("ok"):
            arm.update(status="start_failed", fit={"fits": False, "why": "docker run failed", "detail": res})
            return arm
        ok, st, why = self.wait_replicas(arm, names, self.a.mig_start_timeout_min * 60)
        arm["ready_after_s"] = round(time.time() - arm["t_start"], 1)
        self.save_json(arm, "status_at_ready.json", st)
        reps = (st or {}).get("replicas", {})
        arm["kv_tokens"] = {n: (reps.get(n) or {}).get("log", {}).get("kv_tokens") for n in names}
        arm["log_facts"] = {n: (reps.get(n) or {}).get("log", {}) for n in names}
        if not ok:
            arm.update(status="did_not_fit_or_start", fit={"fits": False, "why": why})
            self.log(f"  {arm['id']}: replicas did NOT start/fit: {str(why)[:400]}")
            self.call("POST", "/lab/admin/replicas", {"action": "save_logs"}, timeout=300)
            return arm
        arm["warm"] = {n: self.warm(n) for n in names}
        self.smi(arm, "ready")
        self.start_mem_sampler(adir / "gpu_mem.csv")
        t_idle0 = time.time()
        time.sleep(12)
        idle_window = (t_idle0, time.time())
        arm["host_mem_ready"] = self.host_mem()
        try:
            if arm["mode"] == "cached":
                arm["checks"] = {}
                for n in names:
                    m = self.replica_metrics(n)
                    self.save_json(arm, f"metrics_after_start_{n}.json", m)
                    hm = arm["host_mem_ready"]
                    mem = {"MemAvailable_kib": hm.get("MemAvailable_kib"), "MemTotal_kib": hm.get("MemTotal_kib"),
                           "container_rss_mib": (hm.get("containers_rss_mib") or {}).get(f"lab-{n}")}
                    chk = AC.coverage(m) + AC.host_ram(m, mem, slots=int(arm["slots"]), policy="authoritative")
                    arm["checks"][f"{n}_start"] = chk
                    self.log(f"  {n} start checks: {AC.summarize(chk)}")
                    self.control(n, "reset_counters")
                    self.control(n, "origin", name="inference")
            arm["quality"] = self.quality(arm, names)
            before = {n: self.replica_metrics(n) for n in names} if arm["mode"] == "cached" else {}
            args, tmo = self.ladder_args(names)
            rec = self.run_al(arm, "L_ladder", args, tmo)
            if arm["mode"] == "cached":
                arm["window"] = {}
                for n in names:
                    self.control(n, "snapshot")
                time.sleep(3)
                for n in names:
                    after = self.replica_metrics(n)
                    self.save_json(arm, f"metrics_after_ladder_{n}.json", after)
                    chk, d = AC.steady_misses(before[n], after, strict_zero=True)
                    tot = AC.phase_totals(before[n], after)
                    arm["window"][n] = {"deltas": d, "phase": tot}
                    arm["checks"][f"{n}_ladder"] = chk + AC.no_writebacks(tot)
                    self.save_json(arm, f"phase_totals_{n}.json", tot)
                    self.log(f"  {n} window: misses {d.get('gpu_misses')}, S3 GETs {d.get('s3_gets')}, write-backs {tot['totals']['d2h_copies']}; "
                             f"{AC.summarize(arm['checks'][f'{n}_ladder'])}")
            arm["host_mem_after"] = self.host_mem()
            self.smi(arm, "after_ladder")
            self.ladder_result(arm, rec)
        finally:
            self.stop_sampler()
            arm["vram"] = self.mem_summary(adir / "gpu_mem.csv", [(s["t_start"], s["t_end"]) for s in arm["stages"]], idle_window)
        arm["fit"] = self.fit_verdict(arm)
        arm["status"] = "ok"
        return arm

    def ladder_result(self, arm, rec):
        try:
            ss = json.load(open(self.dir / arm["id"] / "L_ladder" / "stage_summary.json")).get("stages") or {}
        except (OSError, ValueError):
            ss = {}
        rates = [float(x) for x in self.a.mig_ladder.split(",")]
        rows = []
        for i in sorted(ss, key=int):
            s = ss[i]
            chk = AC.latency_targets(s, self.a.al_ttft_s, self.a.al_itl_ms)
            rows.append({"rung": int(i), "nominal_rate": rates[int(i)] if int(i) < len(rates) else None, "offered_req_per_s": s.get("offered_req_per_s"),
                         "scheduled": s.get("scheduled"), "ok": s.get("ok"), "failed": s.get("failed"), "timeouts": s.get("timeouts"),
                         "out_tok_per_s": s.get("out_tok_per_s"), "ttft_p95": (s.get("ttft_s") or {}).get("95"), "itl_p95": (s.get("itl_ms") or {}).get("95"),
                         "kv_usage_max": (s.get("telemetry") or {}).get("kv_usage_max"), "waiting_max": (s.get("telemetry") or {}).get("waiting_max"),
                         "by_replica": s.get("by_replica"), "meets": all(c["ok"] for c in chk), "checks": chk})
        arm["ladder"] = rows
        best = None
        for r in rows:                                   # highest rung such that it AND every lower rung meet the targets
            if not r["meets"]:
                break
            best = r
        arm["qualifying"] = {"rung": best["rung"], "offered_req_per_s": best["offered_req_per_s"], "out_tok_per_s": best["out_tok_per_s"]} if best else None
        self.log(f"  ladder [{arm['id']}]: " + "; ".join(f"{r['nominal_rate']}/s ok {r['ok']}/{r['scheduled']} ttft95 {r['ttft_p95']} itl95 {r['itl_p95']} "
                                                       f"{'MEETS' if r['meets'] else 'misses'}" for r in rows) + f" -> qualifying {arm['qualifying']}")

    def fit_verdict(self, arm):
        """Fair fit: every replica started, answered, holds at least 2 x max_model_len of KV, and served the lowest rung without errors or OOM."""
        kv_floor = 2 * self.a.mig_max_len
        kv = arm.get("kv_tokens") or {}
        low = (arm.get("ladder") or [{}])[0]
        why = []
        if not all((w or {}).get("ok") for w in (arm.get("warm") or {}).values()):
            why.append("a replica did not answer the warm-up request")
        if not all(v and v >= kv_floor for v in kv.values()):
            why.append(f"KV below {kv_floor} tokens on some replica: {kv}")
        if low.get("failed"):
            why.append(f"lowest rung had {low.get('failed')} failed requests")
        dev = ((arm.get("vram") or {}).get("any") or {}).get("devices") or {}
        over = {k: v for k, v in dev.items() if v.get("total_mib") and v["max_mib"] > v["total_mib"]}
        if over:
            why.append(f"device memory over capacity: {over}")
        return {"fits": not why, "why": why, "kv_floor_tokens": kv_floor}

    # ------------------------------------------------------------------ the run
    def prepare_workload(self):
        a, wd = self.a, self.dir / "_workload"
        wl = [sys.executable, str(HERE / "allayer_workload.py")]
        r = self.sh(wl + ["pilot", "--out", str(wd), "--ladder", a.mig_ladder, "--rung-s", str(a.mig_rung_s), "--seed", str(a.seed)], timeout=900)
        q = self.sh(wl + ["quality", "--out", str(wd), "--seed", str(a.seed)], timeout=600)
        if r.returncode != 0 or q.returncode != 0:
            raise StageFailed(f"workload build failed: {(r.stderr or r.stdout or q.stderr or q.stdout)[-400:]}")
        self.wl = {"corpus": str(wd / "corpus.jsonl"), "schedule": str(wd / "schedule.tsv"), "quality": str(wd / "quality.jsonl")}
        self.log(f"workload: ladder {a.mig_ladder} req/s x {a.mig_rung_s}s ({sum(1 for _ in open(wd / 'schedule.tsv'))} arrivals); quality "
                 f"{sum(1 for _ in open(wd / 'quality.jsonl'))} items")
        self.sync(wd, "_workload")

    def wait_worker(self):
        t0 = time.time()
        while self.w.status() is None:
            if time.time() - t0 > self.a.proxy_timeout_min * 60:
                raise StageFailed(f"worker proxy/bundle not ready after {self.a.proxy_timeout_min} min: {getattr(self.w, 'last', None)}")
            time.sleep(10)
        self.log("worker proxy + bundle answer; waiting for the boot server to finish the model download (healthy)")
        t0, last = time.time(), 0
        while True:
            st = self.w.status() or {}
            if st.get("healthy"):
                self.log(f"boot server healthy after {(time.time() - t0) / 60:.1f} min (model cached on the worker's disk)")
                return st
            if (st.get("container") or {}).get("state") == "exited":
                raise StageFailed("boot server exited before it became healthy (model download / start failed)")
            if time.time() - t0 > self.a.boot_timeout_min * 60:
                raise StageFailed(f"boot server not healthy within {self.a.boot_timeout_min} min")
            if time.time() - last > 120:
                self.log(f"  boot server state {(st.get('container') or {}).get('state')}, {(time.time() - t0) / 60:.0f} min")
                last = time.time()
            time.sleep(10)

    def mig_setup(self):
        arm = {"id": "MIG_setup", "group": "M", "t_start": time.time()}
        st0 = self.call("GET", "/lab/admin/mig", timeout=120)
        self.save_json(arm, "mig_before.json", st0)
        en = self.call("POST", "/lab/admin/mig", {"action": "enable"}, timeout=900)
        self.save_json(arm, "mig_enable.json", en)
        self.log(f"MIG enable: current={en.get('current')} pending={en.get('pending')} ok={en.get('ok')} needs_reboot={en.get('needs_reboot')}")
        if not en.get("ok"):
            if not (en.get("needs_reboot") and self.a.mig_allow_reboot):
                raise StageFailed(f"real MIG could not be enabled without a reboot (allow_reboot={self.a.mig_allow_reboot}): {str(en)[:500]}")
            rb = self.call("POST", "/lab/admin/mig", {"action": "reboot"}, timeout=120)
            self.save_json(arm, "mig_reboot.json", rb)
            self.log(f"MIG pending: rebooting the worker (deadline re-armed, {rb.get('left_s')} s left)")
            time.sleep(60)
            t0 = time.time()
            while True:
                code, st = self.w.call("GET", "/lab/admin/mig", timeout=60)
                if code == 200 and st.get("mig_current") == "Enabled":
                    break
                if time.time() - t0 > 900:
                    raise StageFailed(f"worker did not come back with MIG enabled within 15 min: {code} {str(st)[:300]}")
                time.sleep(15)
            self.log(f"worker back after reboot in {(time.time() - t0 + 60) / 60:.1f} min, MIG enabled")
        cr = self.call("POST", "/lab/admin/mig", {"action": "create", "profile": self.a.mig_profile, "count": self.a.mig_count}, timeout=600)
        self.save_json(arm, "mig_create.json", cr)
        if not cr.get("ok"):
            raise StageFailed(f"could not create {self.a.mig_count} x {self.a.mig_profile}: {str(cr)[:600]}")
        self.w.call("POST", "/lab/admin/sampler", {}, timeout=60)
        devs = cr["devices"]
        arm.update(devices=devs, t_end=time.time(), status="ok")
        self.log(f"MIG: {len(devs)} x {self.a.mig_profile}: " + ", ".join(f"{d['uuid']} ({d.get('total_mib')} MiB)" for d in devs))
        self.smi(arm, "mig_created")
        self.save_json(arm, "arm.json", arm)
        self.summary["arms"].append(arm)
        self.save()
        self.sync(self.dir / arm["id"], f"{arm['id']}/driver")
        return devs

    def finish_arm(self, arm):
        arm["t_end"] = time.time()
        self.call("POST", "/lab/admin/replicas", {"action": "stop"}, timeout=600, ok=(200, 400, 500))
        self.save_json(arm, "arm.json", arm)
        self.worker_export(arm["id"])
        self.summary["arms"].append(arm)
        self.save()
        self.sync(self.dir / arm["id"], f"{arm['id']}/driver")
        self.sync(self.meta, "_run")
        self.log(f"=== ARM {arm['id']} done: status {arm.get('status')}, fit {arm.get('fit')}, kv {arm.get('kv_tokens')}, qualifying {arm.get('qualifying')}")

    def run(self):
        a = self.a
        json.dump(self.plan(), open(self.meta / "plan.json", "w"), indent=1)
        self.prepare_workload()
        self.log(f"run id {self.run_id}; S3 prefix {self.s3}; deadline in {self.remaining() / 60:.0f} min")
        self.wait_worker()
        common = {"max_len": a.mig_max_len, "max_seqs": a.mig_max_seqs, "kv": "util", "gpu_util": a.mig_gpu_util}
        # F_res: whole GPU, MIG off
        st0 = self.call("GET", "/lab/admin/mig", timeout=120)
        if st0.get("mig_current") == "Enabled":
            self.log("MIG was already enabled at boot: disabling it for the whole-GPU baseline")
            self.call("POST", "/lab/admin/mig", {"action": "disable"}, timeout=900)
        f = {"id": "F_res", "group": "F", "mode": "resident-eager", "device": "whole GPU"}
        try:
            self.run_arm_mig(f, [{"name": "r1", "device": "all", "mode": "resident-eager", **common}])
        except StageFailed as e:
            f.update(status="failed", error=str(e)[:1200])
        self.finish_arm(f)
        if f.get("status") != "ok":
            raise StageFailed(f"whole-GPU baseline failed: {f.get('error') or f.get('fit')}")
        # real MIG
        devs = self.mig_setup()
        names = list(PORTS)[:len(devs)]
        # M_res: resident on every slice
        mres = {"id": "M_res", "group": "M", "mode": "resident-eager", "device": a.mig_profile}
        try:
            self.run_arm_mig(mres, [{"name": n, "device": d["uuid"], "mode": "resident-eager", **common} for n, d in zip(names, devs)])
        except StageFailed as e:
            mres.update(status="failed", error=str(e)[:1200])
        self.finish_arm(mres)
        # M_off: offloaded on every slice; slots tuned down only if a start fails
        moff = None
        for S in [int(x) for x in a.mig_slots.split(",")]:
            if self.usable() < 15 * 60:
                self.log(f"SKIP M_off at {S} slots: {self.usable() / 60:.0f} min left before the export reserve")
                self.summary["skipped"].append({"arm": f"M_off_{S}", "reason": "deadline"})
                break
            moff = {"id": f"M_off_{S}", "group": "M", "mode": "cached", "device": a.mig_profile, "slots": S}
            try:
                self.run_arm_mig(moff, [{"name": n, "device": d["uuid"], "mode": "cached", "gpu_slots": S, "host_mib": a.mig_host_mib, **common}
                                        for n, d in zip(names, devs)])
            except StageFailed as e:
                moff.update(status="failed", error=str(e)[:1200])
            self.finish_arm(moff)
            if moff.get("status") == "ok" or moff.get("status") == "failed":
                break                                        # started (or failed for a reason other than fit): do not tune further
        self.summary["status"] = "completed"


def add_args(ap):
    ap.add_argument("--mig-profile", default="3g.40gb")
    ap.add_argument("--mig-count", type=int, default=2)
    ap.add_argument("--mig-slots", default="224,192", help="GPU slots per layer for the offloaded replicas; the next value is tried only if a start does not fit")
    ap.add_argument("--mig-host-mib", type=int, default=18000)
    ap.add_argument("--mig-ladder", default="0.25,0.5,1.0,2.0", help="TOTAL offered req/s per rung (split across the replicas)")
    ap.add_argument("--mig-rung-s", type=int, default=90)
    ap.add_argument("--mig-req-timeout-s", type=int, default=180)
    ap.add_argument("--mig-gpu-util", type=float, default=0.90)
    ap.add_argument("--mig-max-len", type=int, default=36864)
    ap.add_argument("--mig-max-seqs", type=int, default=128)
    ap.add_argument("--mig-quality-conc", type=int, default=8)
    ap.add_argument("--mig-start-timeout-min", type=float, default=16)
    ap.add_argument("--mig-allow-reboot", type=int, default=1, help="1 = reboot the worker once if MIG mode stays pending (deadline re-armed first)")
