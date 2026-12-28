#!/usr/bin/env python3
"""Unattended capacity benchmark, run ON THE CPU DRIVER (stdlib only).  One command:  sudo /opt/lab/bench_run.sh

Sequence (same GPU, one vLLM server at a time; the worker is driven through its private-IP admin endpoints):
  boot server = resident-eager (the PRE-PILOT: a real chat request through the driver) -> arms, in this order:
    A  matched KV (same KV bytes, workload, generation settings):   A_resident -> A_cached     parity + quality + concurrency 1/4/8 (JMeter + stream);
       A_cached also: GO/NO-GO gate, cold request with S3 reads, long prompt, then a 60-minute sustained JMeter run at the highest matched
       concurrency that met the latency/error targets (decided from that run's own stream data, targets fixed in the plan before launch)
    C  KV-bound (long-context prompts, small KV; cached gets the VRAM it measured it saves):  C_resident -> C_cached     capacity ladder
    B  utilisation-sized KV (vLLM sizes KV from --gpu-memory-utilization; short prompts):        B_cached -> B_resident   capacity ladder
Every arm: (re)start server -> wait ready -> [gate] -> smoke -> stages -> export worker evidence + upload driver results to S3.
Groups (A, C, B) are all-or-nothing: a group that cannot finish before the deadline is skipped, never half-run.

Safety:
  * --deadline-min counts from DRIVER BOOT (like the instance's own cutoff). No stage starts unless it fits before
    deadline - export reserve; per-stage timeouts kill the stage (process group + JMeter containers).
  * Any failure (server not ready, NO-GO, smoke failed, stage crashed or timed out, unexpected exception, SIGTERM) -> save logs,
    export worker evidence, upload, stop BOTH instances. `touch /opt/lab/KEEP_ALIVE` first to keep them for debugging.
  * Instance auto-termination (Terraform) remains the backstop.
  * Results prefix is unique per run:  s3://BUCKET/results/<run id>/...   (never overwrites an earlier run)
"""
import argparse
import datetime
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import benchlib  # noqa: E402
import stream_probe  # noqa: E402
import workload  # noqa: E402
import allayer_checks as AC  # noqa: E402


class StageFailed(Exception):
    pass


class Interrupted(Exception):
    pass


# ----------------------------------------------------------------------------- time
def boot_epoch():
    try:
        return time.time() - float(open("/proc/uptime").read().split()[0])
    except OSError:
        return time.time()


def parse_ts(s):
    """docker StartedAt like 2026-12-21T07:38:05.123456789Z -> epoch seconds (None if unparsable)."""
    try:
        s = s.rstrip("Z")
        main, _, frac = s.partition(".")
        dt = datetime.datetime.strptime(main, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp() + (float("0." + frac) if frac else 0.0)
    except (ValueError, AttributeError):
        return None


# ----------------------------------------------------------------------------- worker client
class Worker:
    def __init__(self, ip):
        self.base = f"http://{ip}:8080"

    def call(self, method, path, body=None, timeout=60):
        req = urllib.request.Request(self.base + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                try:
                    return r.status, json.loads(raw or b"{}")
                except ValueError:
                    return r.status, {"raw": raw[:400].decode("utf-8", "replace")}
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {}
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            return None, {"error": f"{type(e).__name__}: {e}"}

    def status(self):
        code, st = self.call("GET", "/lab/admin/status", timeout=30)
        self.last = (code, st)
        return st if code == 200 else None

    def metrics(self):
        code, m = self.call("GET", "/lab/metrics", timeout=30)
        return m if code == 200 else {}

    def gpu(self):
        code, g = self.call("GET", "/lab/gpu", timeout=10)
        return g if code == 200 else {}


# ----------------------------------------------------------------------------- the run
class Bench:
    def __init__(self, a):
        self.a = a
        self.w = Worker(a.worker)
        self.run_id = a.run_id
        self.dir = Path(a.out) / self.run_id
        self.meta = self.dir / "_run"
        self.meta.mkdir(parents=True, exist_ok=True)
        self.s3 = f"s3://{a.bucket}/results/{self.run_id}" if a.bucket else None
        self.t0 = boot_epoch() if a.anchor == "boot" else time.time()
        self.deadline = self.t0 + a.deadline_min * 60
        self.reserve_s = a.export_reserve_min * 60
        self.summary = {"run_id": self.run_id, "started_utc": self.utc(), "args": vars(a), "arms": [], "skipped": [], "status": "running"}
        self.vram = {}                      # arm id -> {"steady_mib", "peak_mib", "idle_mib"}
        self.nonkv = {}                     # mode -> VRAM the server holds besides its KV cache (measured), used to size the next mode
        self.prompts = None
        self.sampler_stop = None

    # ------------------------------------------------------------------ utilities
    @staticmethod
    def utc():
        return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def log(self, msg):
        line = f"[{self.utc()} +{(time.time() - self.t0) / 60:6.1f}m left {self.remaining() / 60:6.1f}m] {msg}"
        print(line, flush=True)
        with open(self.meta / "bench.log", "a") as f:
            f.write(line + "\n")

    def remaining(self):
        return self.deadline - time.time()

    def usable(self):
        """Seconds of work left before the export reserve begins."""
        return self.remaining() - self.reserve_s

    def save(self):
        json.dump(self.summary, open(self.meta / "bench_summary.json", "w"), indent=1, default=str)

    def sh(self, argv, timeout=600):
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)

    def sync(self, src, dst_suffix):
        """Upload a directory to S3 (unique run prefix). Failure is logged, never fatal: the next sync retries everything."""
        if not self.s3:
            return False
        r = self.sh(["aws", "s3", "sync", str(src), f"{self.s3}/{dst_suffix}", "--region", self.a.region, "--only-show-errors"], timeout=900)
        if r.returncode != 0:
            self.log(f"S3 sync of {src} FAILED: {(r.stderr or r.stdout)[-300:]}")
        return r.returncode == 0

    def worker_export(self, label):
        code, res = self.w.call("POST", "/lab/admin/export", {"run": f"{self.run_id}/{label}"}, timeout=600)
        ok = code == 200 and res.get("ok")
        self.log(f"worker evidence export '{label}': {'ok' if ok else 'FAILED ' + str(res)[:200]}")
        return ok

    # ------------------------------------------------------------------ server control
    def wait_ready(self, want_mode, since, timeout_s):
        t0 = time.time()
        last = None
        while time.time() - t0 < timeout_s:
            if self.usable() < -self.reserve_s * 0.5:
                raise StageFailed("deadline reached while waiting for the server")
            st = self.w.status()
            if st:
                c = st["container"]
                started = parse_ts(c["started_at"]) if c.get("started_at") else None
                fresh = started is not None and started >= since - 2
                key = (c["state"], st["healthy"], st.get("mode"))
                if key != last:
                    self.log(f"  server: container={c['state']} healthy={st['healthy']} mode={st.get('mode')} fresh={fresh}")
                    last = key
                if fresh and c["state"] in ("exited", "dead"):
                    raise StageFailed(f"vLLM container exited (code {c.get('exit_code')}) right after start; see worker evidence")
                if fresh and st["healthy"] and st.get("mode") == want_mode and (st.get("config") or {}).get("mode") == want_mode:
                    return st
            time.sleep(10)
        raise StageFailed(f"server not ready for mode={want_mode} within {timeout_s / 60:.0f} min")

    @staticmethod
    def matches(cfg, restart):
        """Does the running server already have the settings this arm needs? (then no restart is wasted)"""
        if not cfg:
            return False
        want_kv = "util" if restart.get("kv") == "util" else "fixed"
        if cfg.get("kv") != want_kv:
            return False
        if want_kv == "fixed":
            have = cfg.get("kv_mib") or str(int(cfg.get("kv_default_bytes", 0)) // 1048576)
            if str(restart.get("kv_mib", have)) != str(have):
                return False
        for k_cfg, k_req in (("max_seqs", "max_seqs"), ("gpu_slots", "gpu_slots"), ("host_mib", "host_mib"), ("layers", "layers"), ("max_len", "max_len")):
            if k_req in restart and str(restart[k_req]) != str(cfg.get(k_cfg)):
                return False
        if "gpu_util" in restart and abs(float(restart["gpu_util"]) - float(cfg.get("gpu_util", 0))) > 1e-9:
            return False
        return True

    def ensure_server(self, arm):
        mode, restart = arm["mode"], arm["restart"]
        st = self.w.status()
        if st and st["container"]["state"] == "running" and st.get("mode") == mode and self.matches(st.get("config"), restart):
            if not st["healthy"]:
                self.log(f"{arm['id']}: the server started at boot has these settings and is still loading: waiting for it (no restart)")
                st = self.wait_ready(mode, 0, self.a.restart_timeout_min * 60)
            self.log(f"{arm['id']}: server already running with these settings: adopting (no restart)")
            arm["adopted"] = True
            return st
        arm["adopted"] = False
        since = time.time()
        code, res = self.w.call("POST", "/lab/admin/restart", {"mode": mode, **restart}, timeout=60)
        if code != 200 or not res.get("ok"):
            raise StageFailed(f"restart request refused: {code} {res}")
        self.log(f"{arm['id']}: restart requested -> {mode} {restart}")
        return self.wait_ready(mode, since, self.a.restart_timeout_min * 60)

    # ------------------------------------------------------------------ VRAM sampler (driver-side, 1 Hz, independent of vLLM)
    def start_sampler(self, path):
        stop = threading.Event()

        def run():
            with open(path, "w") as f:
                f.write("ts,used_mib,util_gpu_pct\n")
                while not stop.is_set():
                    g = self.w.gpu()
                    if "memory_used_mib" in g:
                        f.write(f"{time.time():.1f},{g['memory_used_mib']},{g.get('util_gpu_pct', '')}\n")
                        f.flush()
                    stop.wait(1.0)

        th = threading.Thread(target=run, daemon=True)
        th.start()
        self.sampler_stop = (stop, th)

    def stop_sampler(self):
        if self.sampler_stop:
            self.sampler_stop[0].set()
            self.sampler_stop[1].join(5)
            self.sampler_stop = None

    @staticmethod
    def vram_summary(path, windows, idle_window):
        rows = []
        try:
            for line in open(path).read().splitlines()[1:]:
                t, u, _ = (line.split(",") + ["", ""])[:3]
                rows.append((float(t), float(u)))
        except OSError:
            return {}
        inwin = [u for t, u in rows if any(a <= t <= b for a, b in windows)]
        idle = [u for t, u in rows if idle_window[0] <= t <= idle_window[1]]
        out = {"samples": len(rows)}
        if inwin:
            out.update(steady_mib=statistics.median(inwin), peak_mib=max(inwin), under_load_samples=len(inwin))
        if idle:
            out["idle_mib"] = statistics.median(idle)
        if rows:
            out["peak_any_mib"] = max(u for _, u in rows)
        return out

    # ------------------------------------------------------------------ stages
    def run_stage(self, arm, name, exp, extra, timeout_s, est_s):
        """One run_experiments.py invocation under a hard timeout. Returns the stage record; raises StageFailed on failure."""
        if callable(extra):
            extra = extra(arm)
            if extra is None:
                self.log(f"  stage {arm['id']}/{name}: skipped (not enough time left for a meaningful run)")
                self.summary["skipped"].append({"stage": f"{arm['id']}/{name}", "reason": "deadline"})
                return None
        timeout_s = min(timeout_s, max(0, self.usable()))
        if timeout_s < 60:
            raise StageFailed(f"stage {name}: no time left before the export reserve")
        out = self.dir / arm["id"] / name
        out.mkdir(parents=True, exist_ok=True)
        if exp == "AL":                                  # open-loop streaming runner (allayer_run.py): extra = its full argument list minus --out/--base
            argv = [sys.executable, str(HERE / "allayer_run.py")] + extra + ["--out", str(out), "--base", self.w.base]
        else:
            argv = [sys.executable, str(HERE / "run_experiments.py"), "--label", f"{self.run_id}-{arm['id']}-{name}", "--experiments", exp,
                    "--out", str(out), "--base", self.w.base, "--jmeter-host", self.a.jmeter_host or self.a.worker, "--jmeter-port", "8080",
                    "--image", self.a.jmeter_image, "--data", self.a.data, "--seed", str(self.a.seed), "--gen-seed", str(self.a.gen_seed)] + extra
        rec = {"name": name, "exp": exp, "argv": argv, "est_s": est_s, "timeout_s": timeout_s, "t_start": time.time()}
        self.log(f"  stage {arm['id']}/{name}: {exp} (timeout {timeout_s / 60:.0f} min, est {est_s / 60:.0f} min)")
        with open(out / "stage.log", "w") as lg:
            p = subprocess.Popen(argv, stdout=lg, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rec["rc"] = p.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                rec["rc"], rec["timed_out"] = None, True
                self.kill_group(p)
        rec["t_end"] = time.time()
        rec["wall_s"] = round(rec["t_end"] - rec["t_start"], 1)
        arm.get("_stage_sink", arm["stages"]).append(rec)
        self.sync(self.dir / arm["id"], f"{arm['id']}/driver")
        if rec.get("timed_out"):
            raise StageFailed(f"stage {name} timed out after {timeout_s / 60:.0f} min")
        if rec["rc"] != 0:
            tail = open(out / "stage.log").read()[-600:]
            raise StageFailed(f"stage {name} exited with code {rec['rc']}: ...{tail}")
        self.log(f"  stage {name} done in {rec['wall_s'] / 60:.1f} min")
        return rec

    def kill_group(self, p):
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            p.wait(timeout=15)
        except Exception:                                                         # noqa: BLE001
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:                                                     # noqa: BLE001
                pass
        ids = self.sh(["docker", "ps", "-aq", "--filter", "name=labjm-"], timeout=30).stdout.split()
        if ids:
            self.sh(["docker", "rm", "-f"] + ids, timeout=60)

    def gate(self, arm):
        code, res = self.w.call("POST", "/lab/admin/verify", {"mode": arm["mode"]}, timeout=1000)
        (self.dir / arm["id"] / "verify.txt").write_text(json.dumps(res, indent=1))
        if not (code == 200 and res.get("go")):
            raise StageFailed(f"GO/NO-GO gate returned NO-GO (or failed) for {arm['mode']}: {str(res.get('output', res))[-700:]}")
        self.log(f"  gate: GO ({arm['mode']})")

    def smoke(self, arm):
        """A few real streamed chat requests. In offload modes the offloaded layer must actually have executed."""
        if self.prompts is None:
            self.prompts = workload.load(self.a.data)
        rows = stream_probe.parity_rows(self.prompts)[:6]
        m0 = self.w.metrics()
        box = {}

        def go():
            box["recs"] = stream_probe.run_probe(self.w.base, rows, 2, 32, 0.0, self.a.gen_seed, phase="smoke", run=self.run_id,
                                                 out_path=str(self.dir / arm["id"] / "smoke.jsonl"), log=lambda *_: None)

        th = threading.Thread(target=go, daemon=True)
        th.start()
        th.join(self.a.smoke_timeout_min * 60)
        if th.is_alive() or "recs" not in box:
            raise StageFailed(f"smoke test did not finish within {self.a.smoke_timeout_min} min")
        bad = [r for r in box["recs"] if not r.get("ok")]
        if bad:
            raise StageFailed(f"smoke test: {len(bad)}/{len(rows)} requests failed: {str(bad[0].get('error'))[:200]}")
        if arm["mode"] in ("cached", "s3direct"):
            m1 = self.w.metrics()
            d = (m1.get("activity") or {}).get("apply_offloaded", 0) - (m0.get("activity") or {}).get("apply_offloaded", 0)
            if d <= 0:
                raise StageFailed("smoke test: the offloaded layer did not execute (apply_offloaded did not increase): silent fallback")
        self.log(f"  smoke: {len(rows)}/{len(rows)} ok")
        # a long prompt must finish (chunked prefill in offload modes); ~6,000 tokens, 16 output tokens
        long_row = benchlib.long_rows(self.prompts, 1, 6000, self.a.seed, start=900)[0]
        m2 = self.w.metrics()
        recs = stream_probe.run_probe(self.w.base, [long_row], 1, 16, 0.0, self.a.gen_seed, phase="smoke_long", run=self.run_id,
                                      out_path=str(self.dir / arm["id"] / "smoke_long.jsonl"), log=lambda *_: None)
        if not recs or not recs[0].get("ok"):
            raise StageFailed(f"long-prompt smoke failed: {str((recs or [{}])[0].get('error'))[:240]}")
        rec = recs[0]
        info = {"prompt_tokens": rec.get("prompt_tokens"), "e2e_s": rec.get("e2e_s"), "ttft_s": rec.get("ttft_s")}
        if arm["mode"] in ("cached", "s3direct"):
            m3 = self.w.metrics()
            lay = (m3.get("layers") or {}).get("0", {}).get("stats", {}).get("inference", {})
            lay0 = (m2.get("layers") or {}).get("0", {}).get("stats", {}).get("inference", {})
            info["extra_chunks"] = lay.get("extra_chunks", 0) - lay0.get("extra_chunks", 0)
            info["prefill_steps"] = lay.get("prefill_steps", 0) - lay0.get("prefill_steps", 0)
        arm["long_prompt"] = info
        self.log(f"  long prompt ok: {info}")

    # ------------------------------------------------------------------ one arm
    def run_arm(self, arm):
        arm.update(stages=[], t_start=time.time())
        adir = self.dir / arm["id"]
        adir.mkdir(parents=True, exist_ok=True)
        self.log(f"=== ARM {arm['id']}  mode={arm['mode']}  {arm['restart']}")
        try:
            st = self.tune_server(arm, adir) if arm.get("tune") else self.ensure_server(arm)
        except Exception as e:                                                    # noqa: BLE001
            self.fail_arm(arm, adir, e)
            raise
        arm.pop("_stage_sink", None)
        arm.update(ready_after_s=round(time.time() - arm["t_start"], 1), server_at_ready=st, kv_tokens=st.get("kv_tokens"),
                   config=st.get("config"))
        json.dump(st, open(adir / "status_at_ready.json", "w"), indent=1)
        json.dump(self.w.metrics(), open(adir / "metrics_at_ready.json", "w"))
        self.start_sampler(adir / "vram.csv")
        t_idle0 = time.time()
        time.sleep(self.a.idle_seconds)
        idle_window = (t_idle0, time.time())
        try:
            if arm["mode"] in ("cached", "s3direct") and not arm.get("tune"):        # tuned arms were gated at every restart
                self.gate(arm)
            self.smoke(arm)
            for s in arm["plan_stages"]:
                if s["exp"] == "CALL":                                   # an in-process step (checks, preload, schedule building), not a load stage
                    self.log(f"  step {arm['id']}/{s['name']}")
                    s["args"](arm)
                    continue
                if s.get("pre"):
                    s["pre"](arm)
                rec = self.run_stage(arm, s["name"], s["exp"], s["args"], s["timeout_s"], s["est_s"])
                if s.get("post") and rec is not None:
                    s["post"](arm, rec)
        except Exception as e:                                                    # noqa: BLE001
            self.fail_arm(arm, adir, e)
            raise
        finally:
            self.stop_sampler()
            arm["vram"] = self.vram_summary(adir / "vram.csv", [(s["t_start"], s["t_end"]) for s in arm["stages"]], idle_window)
            self.vram[arm["id"]] = arm["vram"]
            json.dump(self.w.metrics(), open(adir / "metrics_final.json", "w"))
        if arm.get("tuning"):
            peak = (arm.get("vram") or {}).get("peak_any_mib")
            fin = arm["tuning"].setdefault("final", {})
            fin["peak_vram_mib_all_stages"] = peak
            fin["within_budget"] = bool(peak is not None and peak <= self.a.vram_budget_mib)
            self.nonkv[arm["mode"]] = (fin.get("idle_mib") or 0) - (fin.get("kv_mib") or 0)
            self.log(f"  tuned KV {fin.get('kv_mib')} MiB ({arm.get('kv_tokens')} tokens), peak VRAM over all stages {peak} MiB vs budget {self.a.vram_budget_mib}: "
                     f"{'within' if fin['within_budget'] else 'OVER BUDGET'}")
        arm["t_end"] = time.time()
        arm["status"] = "ok"
        json.dump({k: v for k, v in arm.items() if k != "plan_stages"}, open(adir / "arm.json", "w"), indent=1, default=str)
        self.worker_export(arm["id"])
        self.sync(adir, f"{arm['id']}/driver")
        self.check_s3_readable(arm, adir)
        self.summary["arms"].append({k: v for k, v in arm.items() if k not in ("plan_stages", "server_at_ready")})
        self.save()
        self.sync(self.meta, "_run")
        self.log(f"=== ARM {arm['id']} done: VRAM {arm['vram']}  kv_tokens={arm.get('kv_tokens')}")

    def check_s3_readable(self, arm, adir):
        """The first result files must be READABLE from S3 (download and compare), not just uploaded."""
        if not self.s3:
            return
        key = f"{self.s3}/{arm['id']}/driver/arm.json"
        r = self.sh(["aws", "s3", "cp", key, "-", "--region", self.a.region], timeout=120)
        local = (adir / "arm.json").read_bytes()
        ok = r.returncode == 0 and r.stdout.encode() == local
        arm["s3_readable"] = ok
        self.log(f"  S3 readable check {key}: {'OK' if ok else 'FAILED'}")
        if not ok:
            raise StageFailed(f"results for {arm['id']} are not readable back from S3 ({(r.stderr or '')[-200:]})")

    def fail_arm(self, arm, adir, err):
        arm.update(status="failed", error=str(err)[:1500], t_end=time.time())
        json.dump({k: v for k, v in arm.items() if k not in ("plan_stages", "server_at_ready")}, open(adir / "arm.json", "w"), indent=1, default=str)
        self.summary["arms"].append({k: v for k, v in arm.items() if k not in ("plan_stages", "server_at_ready")})
        self.save()
        self.sync(adir, f"{arm['id']}/driver")

    # ------------------------------------------------------------------ KV tuning to a shared VRAM budget
    def idle_vram(self, n=6):
        vals = []
        for _ in range(n):
            g = self.w.gpu()
            if "memory_used_mib" in g:
                vals.append(g["memory_used_mib"])
            time.sleep(1.0)
        return statistics.median(vals) if vals else None

    @staticmethod
    def kv_of(cfg):
        if not cfg:
            return None
        try:
            return int(cfg["kv_mib"]) if cfg.get("kv_mib") else int(cfg.get("kv_default_bytes", 0)) // 1048576 or None
        except (TypeError, ValueError):
            return None

    def tune_server(self, arm, adir):
        """Find this mode's LARGEST STABLE KV allocation under the shared VRAM budget (--vram-budget-mib, nvidia-smi total).
        1. measure (or estimate) the non-KV footprint; 2. start at KV = budget - non-KV - margin; 3. verify the measured idle VRAM is within budget;
        4. offload modes: GO gate; 5. stress (distinct long prompts, high concurrency); stable = healthy, errors <= 10%, peak VRAM <= budget.
        On any miss the KV is lowered and the server restarted (at most --tune-attempts starts). Every attempt is recorded in arm['tuning']."""
        a = self.a
        B, mode = a.vram_budget_mib, arm["mode"]
        offload = mode in ("cached", "s3direct")
        base = {k: v for k, v in arm["restart"].items() if k != "kv_mib"}
        att = []
        arm["tuning"] = {"budget_mib": B, "margin_mib": a.kv_margin_mib, "mode": mode, "attempts": att}
        arm["tune_stages"] = []
        arm["_stage_sink"] = arm["tune_stages"]
        nonkv, k_cap, estimate = None, None, None
        st = self.w.status()
        if not offload and st and st["container"]["state"] == "running" and st.get("mode") == mode:
            if not st["healthy"]:
                st = self.wait_ready(mode, 0, a.restart_timeout_min * 60)
            U, kv_run = self.idle_vram(), self.kv_of(st.get("config"))
            if U and kv_run:
                nonkv = U - kv_run + a.seqs_extra_mib
                estimate = {"source": "boot server", "idle_mib": U, "kv_mib": kv_run, "seqs_extra_mib": a.seqs_extra_mib}
        elif offload and self.nonkv.get("resident-eager"):
            nonkv = self.nonkv["resident-eager"] - a.expected_saving_mib
            estimate = {"source": "measured resident non-KV minus the expected offload saving", "resident_nonkv_mib": self.nonkv["resident-eager"],
                        "expected_saving_mib": a.expected_saving_mib}
        arm["tuning"]["estimate"] = estimate
        probe_done = nonkv is not None
        attempts_used = 0
        while attempts_used < a.tune_attempts + (0 if probe_done else 1):
            if nonkv is None:
                k, kind = a.matched_kv_mib, "probe"
            else:
                k, kind = (int((B - nonkv - a.kv_margin_mib) // 64) * 64), "target"
            if k_cap is not None:
                k = min(k, k_cap)
            k = max(a.kv_min_mib, min(a.kv_max_mib, k))
            if kind == "target":
                attempts_used += 1
            rec = {"attempt": len(att) + 1, "kind": kind, "kv_mib": k, "nonkv_estimate_mib": nonkv}
            att.append(rec)
            since = time.time()
            try:
                code, res = self.w.call("POST", "/lab/admin/restart", {"mode": mode, **base, "kv_mib": k}, timeout=60)
                if code != 200 or not res.get("ok"):
                    raise StageFailed(f"restart refused: {code} {str(res)[:160]}")
                self.log(f"  tune {arm['id']} attempt {rec['attempt']} ({kind}): restart at KV {k} MiB")
                st = self.wait_ready(mode, since, a.restart_timeout_min * 60)
            except StageFailed as e:
                rec.update(outcome="start_failed", error=str(e)[:300])
                k_cap = k - a.tune_step_mib
                self.log(f"  tune: start failed at KV {k} MiB ({str(e)[:120]}); lowering to {k_cap}")
                continue
            U = self.idle_vram()
            rec.update(idle_mib=U, nonkv_mib=(U - k) if U else None, kv_tokens=st.get("kv_tokens"), config=st.get("config"))
            if U is None:
                raise StageFailed("no GPU memory reading from the worker while tuning")
            nonkv = U - k
            if kind == "probe":
                rec["outcome"] = "measured non-KV footprint"
                continue
            if U > B:
                rec["outcome"] = "over_budget"
                k_cap = k - int(U - B) - a.kv_margin_mib
                self.log(f"  tune: idle VRAM {U:.0f} MiB > budget {B}; lowering to {k_cap}")
                continue
            ideal = int((B - nonkv - a.kv_margin_mib) // 64) * 64
            if ideal - k > a.refine_tolerance_mib and attempts_used < a.tune_attempts and k_cap is None:
                rec["outcome"] = f"headroom {B - U:.0f} MiB left: refine up to {ideal}"
                continue
            # --- stability: GO gate (offload) + stress under a sampler
            if offload:
                self.gate(arm)
            sp = adir / f"vram_tune{rec['attempt']}.csv"
            self.start_sampler(sp)
            t0 = time.time()
            ok, why = True, ""
            try:
                self.run_stage(arm, f"stress_a{rec['attempt']}", "K", ["--ladder", str(a.stress_conc), "--ctx-tokens", str(a.stress_ctx),
                               "--requests-per-conc", "2", "--min-n", str(a.stress_n), "--max-n", str(a.stress_n), "--warmup-n", "8", "--max-tokens", "32",
                               "--slo-ttft-p95-s", "9999", "--slo-e2e-p95-s", "9999", "--slo-max-error-rate", "1.0", "--stop-after-violations", "99"],
                               a.stress_timeout_min * 60, a.stress_timeout_min * 60)
                lad = json.load(open(adir / f"stress_a{rec['attempt']}" / "ladder.json"))
                step = (lad.get("steps") or [{}])[0]
                if step.get("requests") and step.get("failed", 0) / step["requests"] > 0.10:
                    ok, why = False, f"{step['failed']}/{step['requests']} stress requests failed"
            except Exception as e:                                                  # noqa: BLE001
                ok, why = False, str(e)[:240]
            finally:
                self.stop_sampler()
            alive = self.w.status()
            if not (alive and alive["healthy"]):
                ok, why = False, why or "server unhealthy after the stress"
            vs = self.vram_summary(sp, [(t0, time.time())], (t0, t0))
            peak = vs.get("peak_any_mib")
            rec.update(stress_ok=ok, stress_peak_mib=peak, stress_error=why or None)
            if ok and peak is not None and peak <= B:
                rec["outcome"] = "stable"
                arm["tuning"]["final"] = {"kv_mib": k, "kv_tokens": st.get("kv_tokens"), "idle_mib": U, "stress_peak_mib": peak,
                                          "headroom_to_budget_mib": round(B - peak, 1), "attempts": len(att)}
                self.log(f"  tune: STABLE at KV {k} MiB = {st.get('kv_tokens')} tokens; idle {U:.0f}, stress peak {peak:.0f} MiB (budget {B})")
                return st
            rec["outcome"] = "unstable" if not ok else "peak_over_budget"
            k_cap = k - a.tune_step_mib
            self.log(f"  tune: {rec['outcome']} at KV {k} MiB ({why or 'peak ' + str(peak)}); lowering to {k_cap}")
        raise StageFailed(f"{arm['id']}: no stable KV allocation under the {B} MiB budget after {len(att)} starts: {[r.get('outcome') for r in att]}")

    def sustained_args_kv(self, arm):
        """Sustained load at the highest concurrency of THIS arm's own sweep that met the original targets (every smaller step also met them).
        If none did, the lowest step is used and the run is labelled DIAGNOSTIC."""
        a = self.a
        lad = {}
        try:
            lad = json.load(open(self.dir / arm["id"] / "K_sweep" / "ladder.json"))
        except (OSError, ValueError):
            pass
        steps = sorted(lad.get("steps") or [], key=lambda x: x["concurrency"])
        best = None
        for stp in steps:
            if not stp.get("slo_pass"):
                break
            best = stp["concurrency"]
        diagnostic = best is None
        conc = best if best is not None else (steps[0]["concurrency"] if steps else int(a.ladder_kv.split(",")[0]))
        epoch = a.epoch_min
        room = int((self.usable() - 240) // 60)
        epochs = min(a.sustained_min // epoch, room // epoch)
        arm["sustained_choice"] = {"concurrency": conc, "diagnostic": diagnostic, "targets": lad.get("slo"), "epochs_planned": a.sustained_min // epoch,
                                   "epochs_that_fit": epochs, "sweep": [{k: stp.get(k) for k in ("concurrency", "slo_pass", "ttft_p95_s", "e2e_p95_s", "out_tok_per_s", "failed", "requests")} for stp in steps],
                                   "reason": "highest sweep step meeting the targets (all smaller steps met them too)" if not diagnostic else
                                   "NO sweep step met the targets: the lowest concurrency is used and this sustained run is DIAGNOSTIC"}
        self.log(f"  sustained: concurrency {conc}{' (DIAGNOSTIC: no step met the targets)' if diagnostic else ''}; {epochs} x {epoch}-minute epochs fit (wanted {a.sustained_min // epoch})")
        if epochs < 1:
            return None
        return ["--sustained-minutes", str(epochs * epoch), "--epoch-minutes", str(epoch), "--concurrency", str(conc), "--max-tokens", str(a.max_tokens)]

    def plan_kvcap(self):
        a = self.a
        cached_extra = {"gpu_slots": a.gpu_slots, "host_mib": a.host_mib, "layers": a.layers}
        common = {"max_seqs": a.kv_seqs, "gpu_util": a.kv_gpu_util}
        slo = ["--slo-ttft-p95-s", str(a.slo_ttft_s), "--slo-e2e-p95-s", str(a.slo_e2e_s), "--slo-max-error-rate", str(a.slo_max_error_rate)]
        sweep = ["--ladder", a.ladder_kv, "--requests-per-conc", str(a.kv_per_conc), "--min-n", str(a.kv_min_n), "--max-n", str(a.kv_max_n),
                 "--max-tokens", str(a.max_tokens), "--stop-after-violations", "2"] + slo

        def st(name, exp, args, est_min, tmo_min):
            return {"name": name, "exp": exp, "args": args, "est_s": est_min * 60, "timeout_s": tmo_min * 60}
        qual = lambda e: st("Q_quality", "Q", ["--concurrency", "4", "--quality-max-tokens", str(a.quality_max_tokens)], e, 15)   # noqa: E731
        sust = st("S_sustained", "S", self.sustained_args_kv, a.sustained_min + 5, a.sustained_min + 15)
        return [
            {"group": "T", "id": "T_resident", "mode": "resident-eager", "tune": True, "restart": dict(common), "est_min": 24 + a.sustained_min,
             "plan_stages": [st("K_sweep", "K", sweep, 9, 35), qual(3), sust]},
            {"group": "T", "id": "T_cached", "mode": "cached", "tune": True, "restart": {**common, **cached_extra}, "est_min": 34 + a.sustained_min,
             "plan_stages": [st("K_sweep", "K", sweep, 14, 40), qual(4), sust]},
        ]

    # ------------------------------------------------------------------ all-layer plans (pilot and full run)
    def al_prepare(self):
        """Build the workload files on the driver (CPU only, seconds): identical files are replayed in every arm."""
        a, wd = self.a, self.dir / "_workload"
        wd.mkdir(parents=True, exist_ok=True)
        wl = [sys.executable, str(HERE / "allayer_workload.py")]
        if self.a.plan == "allayer-pilot":
            r = self.sh(wl + ["pilot", "--out", str(wd), "--ladder", a.al_ladder, "--rung-s", str(a.al_rung_s), "--seed", str(a.seed)], timeout=900)
        else:
            r = self.sh(wl + ["build", "--out", str(wd), "--R", str(a.al_R), "--stage-s", str(a.al_stage_s), "--seed", str(a.seed)], timeout=1800)
            (wd / "build.log").write_text(r.stdout + r.stderr)
            if r.returncode != 0:
                raise StageFailed(f"workload sufficiency check failed (corpus or schedule does not cover the run): {(r.stdout + r.stderr)[-500:]}")
        if r.returncode != 0:
            raise StageFailed(f"workload build failed: {(r.stderr or r.stdout)[-400:]}")
        self.al = {"dir": wd, "corpus": str(wd / "corpus.jsonl"), "schedule": str(wd / "schedule.tsv"), "quality": str(wd / "quality.jsonl")}
        self.al_state = {"findings": []}
        if self.a.plan == "allayer":
            with open(wd / "diag_schedule.tsv", "w") as f:
                for l in open(wd / "schedule.tsv"):
                    i, t, st, rid = l.rstrip("\n").split("\t")
                    if int(st) == 0 and float(t) < self.a.al_diag_s:
                        f.write(l)
            self.al["sched_diag"] = str(wd / "diag_schedule.tsv")
        self.log(f"workload ready in {wd} (corpus {(wd / 'corpus.jsonl').stat().st_size / 1e6:.0f} MB, {sum(1 for _ in open(wd / 'schedule.tsv'))} arrivals)")
        self.sync(wd, "_workload")

    def al_finding(self, arm, name, ok, detail, required=True):
        rec = {"arm": arm["id"], "check": name, "ok": bool(ok), "detail": str(detail)[:400], "required": required}
        self.al_state["findings"].append(rec)
        self.summary["findings"] = self.al_state["findings"]
        self.log(f"  CHECK {'PASS' if ok else 'FAIL'} [{arm['id']}] {name}: {str(detail)[:200]}")
        if not ok and required and self.a.plan == "allayer":
            raise StageFailed(f"required check failed in the full run ({arm['id']}): {name}: {detail}")

    def al_record(self, arm, label, checks):
        for c in checks:
            if c.get("info"):
                self.log(f"  info [{arm['id']}] {c['name']}: {c['detail']}")
                continue
            self.al_finding(arm, f"{label}: {c['name']}", c["ok"], c["detail"])
        json.dump(checks, open(self.dir / arm["id"] / f"checks_{label.replace(' ', '_')}.json", "w"), indent=1)

    def al_control(self, cmd, timeout=1800):
        code, res = self.w.call("POST", "/lab/control", cmd, timeout=timeout)
        if code != 200:
            raise StageFailed(f"control {cmd.get('cmd')} failed: {code} {str(res)[:200]}")
        return res

    def al_prep_cached(self, arm):
        """After the server is ready: per-layer coverage/parity/release, then fill the host tier (every expert read once), then the RAM fit."""
        m = self.w.metrics()
        json.dump(m, open(self.dir / arm["id"] / "metrics_after_start.json", "w"))
        self.al_record(arm, "coverage_at_start", AC.coverage(m))
        t0 = time.time()
        self.al_control({"cmd": "reset_counters"})
        self.al_control({"cmd": "origin", "name": "preload"})
        self.al_control({"cmd": "preload", "experts": list(range(256))})
        arm["preload_s"] = round(time.time() - t0, 1)
        self.al_control({"cmd": "origin", "name": "inference"})
        m2 = self.w.metrics()
        code, mem = self.w.call("GET", "/lab/admin/host_mem", timeout=60)
        json.dump({"metrics": {k: m2.get(k) for k in ("activity", "coverage", "gpu")}, "mem": mem}, open(self.dir / arm["id"] / "host_ram.json", "w"))
        arm["host_ram"] = {"preload_s": arm["preload_s"], "mem": mem}
        self.al_record(arm, "host_ram_after_preload", AC.host_ram(m2, mem, slots=self.a.gpu_slots))
        s3 = sum((((m2.get("layers") or {}).get(str(i)) or {}).get("cache") or {}).get("by_origin", {}).get("preload", {}).get("s3_gets", 0) for i in range(40))
        self.log(f"  host tier filled in {arm['preload_s']}s ({s3} S3 GETs); worker MemAvailable {((mem or {}).get('MemAvailable_kib') or 0) / 2**20:.1f} GiB")

    def al_window_pre(self, arm):
        self.al_state["m_before"] = self.w.metrics()

    def al_window_post(self, arm, rec):
        before, after = self.al_state.get("m_before") or {}, self.w.metrics()
        if arm["mode"] == "cached":
            chk, d = AC.steady_misses(before, after)
            arm["window_deltas"] = d
            self.al_record(arm, f"steady_misses {rec['name']}", chk)
            code, mem = self.w.call("GET", "/lab/admin/host_mem", timeout=60)
            arm["mem_after_window"] = mem
            self.al_record(arm, f"coverage_after_{rec['name']}", AC.coverage(after))

    def al_stage_summary(self, arm, name):
        try:
            return json.load(open(self.dir / arm["id"] / name / "stage_summary.json"))
        except (OSError, ValueError):
            return {}

    def al_stage(self, name, schedule, stage_s, est_min, extra=()):
        n_stages = {"full": 4, "ladder": len(self.a.al_ladder.split(","))}.get(schedule, 1)
        total = stage_s * n_stages
        a = self.a
        args = lambda arm: ["replay", "--corpus", self.al["corpus"], "--schedule", self.al.get("sched_" + schedule, self.al["schedule"]), "--stage-s", str(stage_s),   # noqa: E731
                            "--request-timeout-s", str(a.al_req_timeout_s), "--save-text-every", "20", "--hard-stop-s", str(total + a.al_req_timeout_s + 30), *extra]
        return {"name": name, "exp": "AL", "args": args, "est_s": est_min * 60, "timeout_s": int(total + a.al_req_timeout_s + 180)}

    def al_pilot_after_big(self, arm, rec):
        """Resident, large KV: which ladder rung is the highest that meets the targets (every lower rung also meets them)? R for the full run = that rate / 8."""
        summ = self.al_stage_summary(arm, rec["name"]).get("stages", {})
        rates = [float(x) for x in self.a.al_ladder.split(",")]
        best, rows = None, []
        for i, r in enumerate(rates):
            st = summ.get(str(i))
            ok = bool(st) and all(c["ok"] for c in AC.latency_targets(st, self.a.al_ttft_s, self.a.al_itl_ms))
            rows.append({"rate": r, "ok": ok, "ttft_p95": ((st or {}).get("ttft_s") or {}).get("95"), "itl_p95": ((st or {}).get("itl_ms") or {}).get("95"),
                         "completed": (st or {}).get("completed_req_per_s"), "kv_max": ((st or {}).get("telemetry") or {}).get("kv_usage_max"),
                         "waiting_max": ((st or {}).get("telemetry") or {}).get("waiting_max")})
            if ok and (best is None or i == rates.index(best) + 1):
                best = r
            elif not ok:
                break
        self.al_state["ladder_big"] = rows
        self.al_state["best_rate"] = best
        self.al_state["R"] = max(0.025, round((best or rates[0]) / 8, 3))
        arm["pilot_ladder"] = rows
        self.log(f"  pilot ladder (resident, large KV): highest passing rate {best} req/s -> R = {self.al_state['R']} req/s for the full run")
        self.al_finding(arm, "resident meets the targets at the lowest ladder rate (the ladder is usable)", best is not None, json.dumps(rows)[:300])
        sat = [r for r in rows if r["kv_max"] is not None]
        top = rows[-1]
        self.al_finding(arm, "info: KV usage at the highest rung with the LARGE allocation", True, f"{top}", required=False)

    def al_pilot_after_small(self, arm, rec):
        big = self.al_stage_summary(self._al_big, "L_ladder").get("stages", {})
        small = self.al_stage_summary(arm, rec["name"]).get("stages", {})
        kvb, kvs = self._al_big.get("kv_tokens"), arm.get("kv_tokens")
        rows, anyok = [], False
        for i in sorted(small, key=int):
            chk, big_binds = AC.kv_binding(big.get(i), small.get(i), kvb, kvs)
            rows.append({"rung": int(i), "pass": all(c["ok"] for c in chk), "big_binds": big_binds})
            anyok |= rows[-1]["pass"]
        arm["kv_binding"] = rows
        json.dump(rows, open(self.dir / arm["id"] / "kv_binding.json", "w"), indent=1)
        self.al_finding(arm, "shrinking only the resident KV allocation changes serving on at least one rung", anyok, json.dumps(rows)[:300])
        bigb = [r["big_binds"] for r in rows]
        self.al_finding(arm, "KV capacity of the FULL-size resident allocation binds at some ladder rate", any(bigb),
                        f"large-KV allocation reached >=90% usage or preempted on rungs {[r['rung'] for r in rows if r['big_binds']]}; if none, the endurance run cannot test KV capacity at this mix", required=False)

    def al_pilot_cached_pre(self, arm):
        R = self.al_state.get("R") or 0.05
        wd = self.al["dir"]
        sched = wd / "pilot_flat.tsv"
        r = self.sh([sys.executable, str(HERE / "allayer_workload.py"), "flat", "--out", str(sched), "--flat", self.al["corpus"], "--rate", str(R),
                     "--seconds", str(int(self.a.al_flat_min * 60)), "--seed", str(self.a.seed)], timeout=120)
        if r.returncode != 0:
            raise StageFailed(f"flat schedule failed: {(r.stderr or r.stdout)[-300:]}")
        self.al["sched_flat"] = str(sched)
        self.al_window_pre(arm)

    def al_pilot_cached_post(self, arm, rec):
        self.al_window_post(arm, rec)
        s = self.al_stage_summary(arm, rec["name"]).get("stages", {}).get("0")
        self.al_record(arm, f"cached_all_layers_at_lowest_rate", AC.latency_targets(s, self.a.al_ttft_s, self.a.al_itl_ms))

    def al_pilot_after_diag(self, arm, rec):
        pass

    # ------------------------------------------------------------------ slot-budget pilot (authoritative host store)
    def sl_extra_kv(self, slots):
        """KV MiB the freed slot memory buys at this slot count: 40 layers x (256 - slots) experts x 1.6875 MiB, minus a safety margin."""
        return max(0, int(40 * (256 - slots) * 1.6875) - self.a.sl_kv_margin_mib)

    def sl_prepare(self):
        a, wd = self.a, self.dir / "_workload"
        wd.mkdir(parents=True, exist_ok=True)
        wl = [sys.executable, str(HERE / "allayer_workload.py")]
        r = self.sh(wl + ["pilot", "--out", str(wd), "--ladder", a.sl_ladder, "--rung-s", str(a.sl_rung_s), "--seed", str(a.seed)], timeout=900)
        if r.returncode != 0:
            raise StageFailed(f"workload build failed: {(r.stderr or r.stdout)[-400:]}")
        flat = wd / "flat.tsv"
        r = self.sh(wl + ["flat", "--out", str(flat), "--flat", str(wd / "corpus.jsonl"), "--rate", str(a.sl_rate), "--seconds", str(a.sl_low_s), "--seed", str(a.seed)], timeout=300)
        if r.returncode != 0:
            raise StageFailed(f"flat schedule failed: {(r.stderr or r.stdout)[-300:]}")
        self.al = {"dir": wd, "corpus": str(wd / "corpus.jsonl"), "schedule": str(wd / "schedule.tsv"), "sched_flat": str(flat), "quality": None}
        self.al_state = {"findings": []}
        self.log(f"workload ready in {wd}: ladder {a.sl_ladder} req/s x {a.sl_rung_s}s ({sum(1 for _ in open(wd / 'schedule.tsv'))} arrivals), "
                 f"low-rate stage {a.sl_rate} req/s x {a.sl_low_s}s ({sum(1 for _ in open(flat))} arrivals)")
        self.sync(wd, "_workload")

    def sl_host_mem(self, arm):
        code, mem = self.w.call("GET", "/lab/admin/host_mem", timeout=60)
        arm["host_mem"] = mem
        return mem

    def sl_prep_resident(self, arm):
        mem = self.sl_host_mem(arm)
        arm["idle_vram_mib"] = self.idle_vram()
        self.al_state["resident_arm"] = arm
        self.log(f"  resident reference: idle VRAM {arm['idle_vram_mib']} MiB, container RSS {(mem or {}).get('container_rss_mib')} MiB, "
                 f"MemAvailable {((mem or {}).get('MemAvailable_kib') or 0) / 2**20:.1f} GiB")

    def sl_prep_cached(self, arm):
        """After start: per-layer coverage / parity / release, host store complete, ACTUAL host RAM with every expert held, populate cost."""
        m = self.w.metrics()
        json.dump(m, open(self.dir / arm["id"] / "metrics_after_start.json", "w"))
        S = int(arm["restart"]["gpu_slots"])
        self.al_record(arm, "coverage_at_start", AC.coverage(m))
        mem = self.sl_host_mem(arm)
        self.al_record(arm, "host_ram_complete_set", AC.host_ram(m, mem, slots=S, policy="authoritative"))
        pop = {"seconds_sum_over_layers": 0.0, "bytes": 0, "s3_gets": 0}
        for i in range(40):
            c = (((m.get("layers") or {}).get(str(i)) or {}).get("cache") or {}).get("by_origin", {}).get("startup", {})
            pop["seconds_sum_over_layers"] += c.get("populate_seconds", 0)
            pop["bytes"] += c.get("populate_bytes", 0)
            pop["s3_gets"] += c.get("s3_gets", 0)
        arm["populate"] = pop
        arm["idle_vram_mib"] = self.idle_vram()
        res = self.al_state.get("resident_arm") or {}
        if res.get("idle_vram_mib") and arm["idle_vram_mib"]:
            fits = arm["idle_vram_mib"] <= res["idle_vram_mib"] + 256
            self.al_finding(arm, "total VRAM at idle is within 256 MiB of the resident reference (same-VRAM comparison)", fits,
                            f"cached {arm['idle_vram_mib']} MiB vs resident {res['idle_vram_mib']} MiB", required=False)
        self.log(f"  host store: {pop['s3_gets']} S3 GETs, {pop['bytes'] / 2**30:.2f} GiB populated, {pop['seconds_sum_over_layers']:.0f}s summed over layers; "
                 f"container RSS {(mem or {}).get('container_rss_mib')} MiB, MemAvailable {((mem or {}).get('MemAvailable_kib') or 0) / 2**20:.1f} GiB")
        self.al_control({"cmd": "reset_counters"})
        self.al_control({"cmd": "origin", "name": "inference"})

    def sl_window_end(self, arm, rec, label):
        """Counters for exactly this stage's window (before = taken right before the stage, after = after a forced snapshot)."""
        before = self.al_state.get("m_before") or {}
        if arm["mode"] == "cached":
            self.al_control({"cmd": "snapshot"})
            time.sleep(3)
        after = self.w.metrics()
        out = {}
        if arm["mode"] == "cached":
            chk, d = AC.steady_misses(before, after, strict_zero=True)
            tot = AC.phase_totals(before, after)
            json.dump(tot, open(self.dir / arm["id"] / f"phase_totals_{label}.json", "w"), indent=1)
            arm.setdefault("phase_totals", {})[label] = tot
            self.al_record(arm, f"{label} steady-state", chk + AC.no_writebacks(tot))
            out = {"deltas": d, "phase": tot}
        return out

    def sl_post_low(self, arm, rec):
        self.sl_window_end(arm, rec, "A_low")
        st = (self.al_stage_summary(arm, rec["name"]).get("stages") or {}).get("0")
        chk = AC.latency_targets(st, self.a.al_ttft_s, self.a.al_itl_ms)
        self.al_record(arm, "A_low latency targets", chk)
        arm["A_pass"] = all(c["ok"] for c in chk)
        arm["A_low"] = {k: (st or {}).get(k) for k in ("scheduled", "ok", "failed", "timeouts", "offered_req_per_s", "completed_req_per_s", "out_tok_per_s", "ttft_s", "itl_ms", "e2e_s")}
        self.log(f"  A_low [{arm['id']}]: offered {arm['A_low']['offered_req_per_s']}/s, completed {arm['A_low']['completed_req_per_s']}/s, "
                 f"ttft p95 {(arm['A_low']['ttft_s'] or {}).get('95')}, itl p95 {(arm['A_low']['itl_ms'] or {}).get('95')} -> {'MEETS' if arm['A_pass'] else 'MISSES'} the targets")

    def sl_post_ladder(self, arm, rec):
        self.sl_window_end(arm, rec, "B_kv")
        ss = self.al_stage_summary(arm, rec["name"]).get("stages") or {}
        rates = [float(x) for x in self.a.sl_ladder.split(",")]
        rows = []
        for i in sorted(ss, key=int):
            s_ = ss[i]
            t = s_.get("telemetry") or {}
            rows.append({"rung": int(i), "nominal_rate": rates[int(i)] if int(i) < len(rates) else None, "offered_req_per_s": s_["offered_req_per_s"],
                         "completed_req_per_s": s_["completed_req_per_s"], "scheduled": s_["scheduled"], "ok": s_["ok"], "failed": s_["failed"], "timeouts": s_["timeouts"],
                         "out_tok_per_s": s_["out_tok_per_s"], "ttft_p95": (s_["ttft_s"] or {}).get("95"), "itl_p95": (s_["itl_ms"] or {}).get("95"),
                         "kv_usage_max": t.get("kv_usage_max"), "waiting_max": t.get("waiting_max"), "preemptions": t.get("preemptions_in_stage"),
                         "meets_targets": all(c["ok"] for c in AC.latency_targets(s_, self.a.al_ttft_s, self.a.al_itl_ms))})
        arm["B_rungs"] = rows
        json.dump(rows, open(self.dir / arm["id"] / "B_rungs.json", "w"), indent=1)
        self.log(f"  B_kv [{arm['id']}]: " + "; ".join(f"{r['nominal_rate']}/s -> done {r['completed_req_per_s']}/s ttft95 {r['ttft_p95']} itl95 {r['itl_p95']} kv {r['kv_usage_max']}" for r in rows))

    def plan_slots(self):
        a = self.a
        a.al_ladder, a.al_req_timeout_s = a.sl_ladder, a.sl_req_timeout_s
        common = {"max_seqs": a.al_seqs, "max_len": a.al_max_len}
        call = lambda name, fn: {"name": name, "exp": "CALL", "args": fn, "est_s": 120, "timeout_s": 600}   # noqa: E731
        low = lambda: {**self.al_stage("A_low", "flat", a.sl_low_s, a.sl_low_s // 60 + 4), "pre": self.al_window_pre, "post": self.sl_post_low}   # noqa: E731

        def ladder(conditional):
            st = {**self.al_stage("B_kv", "ladder", a.sl_rung_s, 10), "pre": self.al_window_pre, "post": self.sl_post_ladder}
            if conditional:
                inner = st["args"]
                st["args"] = lambda arm: inner(arm) if arm.get("A_pass") else None          # only a configuration that meets the targets is tested under KV pressure
            return st
        res = {"group": "R", "id": "SR_res", "mode": "resident-eager", "restart": {**common, "kv_mib": a.sl_kv_mib}, "est_min": 26,
               "plan_stages": [call("resident_prep", self.sl_prep_resident), low(), ladder(False)]}
        arms = [res]
        for S in [int(x) for x in a.sl_slots.split(",")]:
            arms.append({"group": f"C{S}", "id": f"SC_{S}", "mode": "cached", "slots": S,
                         "restart": {**common, "gpu_slots": S, "host_mib": a.sl_host_mib, "layers": "all", "kv_mib": a.sl_kv_mib + self.sl_extra_kv(S)},
                         "est_min": 28, "plan_stages": [call("cached_prep", self.sl_prep_cached), low(), ladder(True)]})
        return arms

    def plan_allayer(self, pilot):
        a = self.a
        if not pilot:                                    # the tuner's knobs, for 40 offloaded layers and long-context stress
            a.expected_saving_mib, a.kv_max_mib = a.al_expected_saving_mib, 40000
            a.stress_conc, a.stress_ctx, a.stress_n, a.stress_timeout_min = a.al_stress_conc, a.al_stress_ctx, a.al_stress_n, 12
            a.tune_attempts = max(a.tune_attempts, 5)      # the 40-layer saving is only an estimate until measured: allow more starts than the 1-layer run
        cached_extra = {"gpu_slots": a.gpu_slots, "host_mib": a.al_host_mib, "layers": "all"}
        common = {"max_seqs": a.al_seqs, "max_len": a.al_max_len}

        def st(name, exp, args, est_min, tmo_min, **kw):
            return {"name": name, "exp": exp, "args": args, "est_s": est_min * 60, "timeout_s": tmo_min * 60, **kw}
        call = lambda name, fn: {"name": name, "exp": "CALL", "args": fn, "est_s": 60, "timeout_s": 600}   # noqa: E731
        quality = lambda tag: {"name": "Q_quality", "exp": "AL", "est_s": 900, "timeout_s": 2400,             # noqa: E731
                               "args": lambda arm: ["quality", "--quality", self.al["quality"], "--concurrency", "4", "--timeout-s", "900"]}
        if pilot:
            ladder_total = len(a.al_ladder.split(",")) * a.al_rung_s
            big = {"group": "P", "id": "PR_big", "mode": "resident-eager", "restart": {**common, "kv_mib": a.al_pilot_kv_big}, "est_min": 18,
                   "plan_stages": [{**self.al_stage("L_ladder", "ladder", a.al_rung_s, 11), "post": self.al_pilot_after_big}]}
            small = {"group": "P", "id": "PR_small", "mode": "resident-eager", "restart": {**common, "kv_mib": a.al_pilot_kv_small}, "est_min": 17,
                     "plan_stages": [{**self.al_stage("L_ladder", "ladder", a.al_rung_s, 11), "post": self.al_pilot_after_small}]}
            cached = {"group": "P", "id": "PC_cached", "mode": "cached", "restart": {**common, **cached_extra, "kv_mib": a.al_pilot_kv_big}, "est_min": 32,
                      "plan_stages": [call("prep_coverage_preload_ram", self.al_prep_cached),
                                      {**self.al_stage("L_flat", "flat", a.al_flat_min * 60, a.al_flat_min + 3), "pre": self.al_pilot_cached_pre, "post": self.al_pilot_cached_post}]}
            self._al_big = big
            return [big, small, cached]
        full_stage = lambda arm: None   # noqa: E731
        diag = lambda: self.al_stage("D_diag", "diag", a.al_diag_s, a.al_diag_s // 60 + 2)   # noqa: E731
        t_rep = lambda: {**self.al_stage("R_replay", "full", a.al_stage_s, 4 * a.al_stage_s // 60 + 5), "pre": self.al_window_pre, "post": self.al_window_post}   # noqa: E731
        tune_common = {"tune": True}
        return [
            {"group": "A", "id": "D_resident_fixed", "mode": "resident-eager", "restart": {**common, "kv_mib": a.al_fixed_kv_mib}, "est_min": 16, "plan_stages": [diag()]},
            {"group": "A", "id": "T_resident", "mode": "resident-eager", **tune_common, "restart": dict(common), "est_min": 40 + 4 * a.al_stage_s // 60 + 12,
             "plan_stages": [t_rep(), quality("res")]},
            {"group": "B", "id": "D_cached_fixed", "mode": "cached", "restart": {**common, **cached_extra, "kv_mib": a.al_fixed_kv_mib}, "est_min": 34,
             "plan_stages": [call("prep", self.al_prep_cached), {**diag(), "pre": self.al_window_pre, "post": self.al_window_post}]},
            {"group": "B", "id": "T_cached", "mode": "cached", **tune_common, "restart": {**common, **cached_extra}, "est_min": 50 + 4 * a.al_stage_s // 60 + 14,
             "plan_stages": [call("prep", self.al_prep_cached), t_rep(), quality("cached")]},
        ]

    # ------------------------------------------------------------------ plan
    def plan(self):
        if getattr(self.a, "plan", "capacity") == "kvcap":
            return self.plan_kvcap()
        if getattr(self.a, "plan", "capacity") == "allayer":
            return self.plan_allayer(pilot=False)
        if getattr(self.a, "plan", "capacity") == "allayer-pilot":
            return self.plan_allayer(pilot=True)
        if getattr(self.a, "plan", "capacity") == "allayer-slots":
            return self.plan_slots()
        a = self.a
        m_args = ["--concurrency-list", a.matched_conc, "--requests-per-conc", str(a.matched_per_conc), "--min-n", str(a.matched_min_n),
                  "--max-n", str(a.matched_max_n), "--max-tokens", str(a.max_tokens)]
        slo_b = ["--slo-ttft-p95-s", str(a.slo_ttft_s), "--slo-e2e-p95-s", str(a.slo_e2e_s)]
        slo_c = ["--slo-ttft-p95-s", str(a.slo_ttft_long_s), "--slo-e2e-p95-s", str(a.slo_e2e_long_s)]
        k_b = ["--ladder", a.ladder_short, "--requests-per-conc", "8", "--min-n", "32", "--max-n", "256", "--max-tokens", str(a.max_tokens)] + slo_b
        k_c = ["--ladder", a.ladder_long, "--ctx-tokens", str(a.ctx_tokens), "--requests-per-conc", "3", "--min-n", "16", "--max-n", "128",
               "--max-tokens", str(a.max_tokens)] + slo_c
        base = {"max_seqs": a.matched_seqs, "kv_mib": a.matched_kv_mib}
        cached_extra = {"gpu_slots": a.gpu_slots, "host_mib": a.host_mib, "layers": a.layers}

        def st(name, exp, args, est_min, tmo_min):
            return {"name": name, "exp": exp, "args": args, "est_s": est_min * 60, "timeout_s": tmo_min * 60}

        par = lambda e: st("P_parity", "P", [], e, 15)                                    # noqa: E731
        qual = lambda e: st("Q_quality", "Q", ["--concurrency", "4", "--quality-max-tokens", str(a.quality_max_tokens)], e, 15)   # noqa: E731
        sust = st("S_sustained", "S", self.sustained_args, a.sustained_min + 5, a.sustained_min + 15)
        return [
            {"group": "A", "id": "A_resident_matched", "mode": "resident-eager", "restart": dict(base), "est_min": 26,
             "plan_stages": [par(3), qual(5), st("M_matched", "M", m_args, 12, 40)]},
            {"group": "A", "id": "A_cached_matched", "mode": "cached", "restart": {**base, **cached_extra}, "est_min": 32 + a.sustained_min,
             "plan_stages": [par(4), qual(5), st("M_matched", "M", m_args, 19, 45), sust]},
            {"group": "C", "id": "C_resident_kvbound", "mode": "resident-eager", "restart": {"max_seqs": a.sweep_seqs, "kv_mib": a.kvbound_mib},
             "est_min": 14, "plan_stages": [st("K_kvbound", "K", k_c, 7, 35)]},
            {"group": "C", "id": "C_cached_kvbound", "mode": "cached",
             "restart": {"max_seqs": a.sweep_seqs, "kv_mib": "<resident kv + measured saving>", **cached_extra}, "est_min": 20,
             "plan_stages": [st("K_kvbound", "K", k_c, 11, 40)]},
            {"group": "B", "id": "B_cached_util", "mode": "cached", "restart": {"kv": "util", "gpu_util": a.gpu_util, "max_seqs": a.sweep_seqs, **cached_extra},
             "est_min": 23, "plan_stages": [st("K_util", "K", k_b, 13, 40)]},
            {"group": "B", "id": "B_resident_util", "mode": "resident-eager", "restart": {"kv": "util", "gpu_util": a.gpu_util, "max_seqs": a.sweep_seqs},
             "est_min": 15, "plan_stages": [st("K_util", "K", k_b, 8, 35)]},
        ]

    def sustained_args(self, arm):
        """Sustained stage args, decided at run time: concurrency = the highest matched concurrency whose streamed run met the targets
        (fallback: the lowest), duration = a.sustained_min trimmed to what still fits before the export reserve (whole 10-minute epochs)."""
        a = self.a
        slo = {"ttft_p95_s": a.slo_ttft_s, "e2e_p95_s": a.slo_e2e_s, "max_error_rate": a.slo_max_error_rate}
        passing, seen = [], []
        for c in sorted(int(x) for x in a.matched_conc.split(",")):
            d = self.dir / arm["id"] / "M_matched" / f"M_stream_c{c}"
            recs = benchlib.load_jsonl(d / "stream.jsonl")
            ph = {}
            try:
                ph = json.load(open(d / "phase.json"))
            except (OSError, ValueError):
                pass
            if not recs or not ph:
                continue
            stt = benchlib.step_stats(recs, ph["t_end"] - ph["t_start"])
            ok, why = benchlib.slo_check(stt, slo)
            seen.append({"concurrency": c, "pass": ok, "why": why, "ttft_p95_s": stt["ttft_p95_s"], "e2e_p95_s": stt["e2e_p95_s"]})
            if ok:
                passing.append(c)
        conc = max(passing) if passing else (min(int(x) for x in a.matched_conc.split(",")))
        epoch = a.epoch_min
        room = int((self.usable() - 240) // 60)                        # minutes, leaving 4 min for the stage's own setup/teardown
        epochs = min(a.sustained_min // epoch, room // epoch)
        arm["sustained_choice"] = {"concurrency": conc, "targets": slo, "matched_checks": seen, "epochs_planned": a.sustained_min // epoch,
                                   "epochs_that_fit": epochs, "reason": "highest matched concurrency meeting the targets" if passing else "no matched step met the targets: lowest concurrency used"}
        self.log(f"  sustained: concurrency {conc} (matched checks {seen}); {epochs} x {epoch}-minute epochs fit (wanted {a.sustained_min // epoch})")
        if epochs < 1:
            return None
        return ["--sustained-minutes", str(epochs * epoch), "--epoch-minutes", str(epoch), "--concurrency", str(conc), "--max-tokens", str(a.max_tokens)]

    def resolve_c_cached(self, arm):
        """Equal-total-VRAM rule: the cached KV allocation = the resident KV allocation + the VRAM cached mode was MEASURED to save in group A."""
        res, cac = self.vram.get("A_resident_matched", {}), self.vram.get("A_cached_matched", {})
        if res.get("steady_mib") and cac.get("steady_mib"):
            saved = max(0, int(round(res["steady_mib"] - cac["steady_mib"])))
            src = "measured in group A (resident steady - cached steady)"
        else:
            saved, src = self.a.headroom_mib, "fallback --headroom-mib (group A did not complete)"
        saved = min(saved, 1024)
        arm["restart"]["kv_mib"] = self.a.kvbound_mib + saved
        arm["headroom_mib"], arm["headroom_source"] = saved, src
        self.log(f"  C_cached KV = {self.a.kvbound_mib} + {saved} MiB ({src})")

    # ------------------------------------------------------------------ main flow
    def run(self):
        plan = self.plan()
        json.dump([{**{k: v for k, v in p.items() if k != "plan_stages" and not callable(v)},
                    "plan_stages": [{**{k: v for k, v in st.items() if k not in ("pre", "post")}, "args": st["args"] if not callable(st["args"]) else "(decided at run time)"}
                                    for st in p["plan_stages"]]} for p in plan], open(self.meta / "plan.json", "w"), indent=1)
        if self.a.plan in ("allayer", "allayer-pilot"):
            self.al_prepare()
        elif self.a.plan == "allayer-slots":
            self.sl_prepare()
        self.log(f"run id {self.run_id}; S3 prefix {self.s3}; deadline in {self.remaining() / 60:.0f} min (export reserve {self.reserve_s / 60:.0f} min)")
        # 0. the worker proxy must answer (private IP) before anything else
        t0, last_log = time.time(), 0.0
        while self.w.status() is None:
            code, body = getattr(self.w, "last", (None, {}))
            if time.time() - last_log > 120:
                why = ("proxy not answering yet (instance still booting)" if code is None else
                       f"proxy is up but the bundle is not extracted yet (HTTP {code}: {str((body or {}).get('error', ''))[:80]}): the worker is still bootstrapping")
                self.log(f"  waiting for the worker: {why}; {(time.time() - t0) / 60:.0f} min so far (limit {self.a.proxy_timeout_min:.0f})")
                last_log = time.time()
            if time.time() - t0 > self.a.proxy_timeout_min * 60:
                raise StageFailed(f"worker not ready after {self.a.proxy_timeout_min} min: last answer HTTP {code} {str((body or {}).get('error', ''))[:120]}")
            time.sleep(10)
        # the worker's bootstrap (image pull, bundle, start script) takes several minutes after its proxy comes up: wait until it has
        # started the boot server (container exists), so the first arm can ADOPT it instead of racing a missing start script
        t0 = time.time()
        while True:
            st = self.w.status()
            if st and st["container"]["state"] in ("running", "created", "restarting", "exited"):
                self.log(f"worker bootstrap finished: boot server container is {st['container']['state']} (mode {st.get('mode')})")
                break
            if time.time() - t0 > self.a.boot_timeout_min * 60:
                raise StageFailed(f"worker bootstrap did not start the boot server within {self.a.boot_timeout_min} min")
            time.sleep(10)
        groups = []
        for arm in plan:
            if not groups or groups[-1][0] != arm["group"]:
                groups.append((arm["group"], []))
            groups[-1][1].append(arm)
        first = True
        for gname, arms in groups:
            need = sum(x["est_min"] for x in arms) * 60 + (self.a.first_boot_min * 60 if first else 0)
            if gname != "A" and self.usable() < need:
                self.log(f"SKIP group {gname}: needs ~{need / 60:.0f} min, {self.usable() / 60:.0f} min left before the export reserve")
                self.summary["skipped"].append({"group": gname, "reason": "deadline", "need_min": round(need / 60), "left_min": round(self.usable() / 60)})
                continue
            for arm in arms:
                if arm["id"] == "C_cached_kvbound":
                    self.resolve_c_cached(arm)
                self.run_arm(arm)
                first = False
        self.summary["status"] = "completed"

    def finalize(self, status, reason=None):
        self.stop_sampler()
        if self.summary.get("status") == "running" or status != "completed":
            self.summary["status"] = status
        self.summary.update(finished_utc=self.utc(), reason=reason, elapsed_min=round((time.time() - self.t0) / 60, 1))
        self.log(f"FINALIZE status={self.summary['status']} reason={reason}")
        self.save()
        self.worker_export("_final")
        ok = self.sync(self.dir, "driver_all")
        if self.s3:
            r = self.sh(["aws", "s3", "ls", f"{self.s3}/", "--recursive", "--region", self.a.region], timeout=300)
            n = len(r.stdout.splitlines())
            self.summary["s3_objects_under_prefix"] = n
            self.log(f"S3 verification: {n} objects under {self.s3}/ ; final driver sync {'ok' if ok else 'FAILED'}")
        self.save()
        self.sync(self.meta, "_run")
        (self.meta / "FINALIZED").write_text(self.utc())
        keep = Path(os.environ.get("LAB_KEEP_ALIVE", "/opt/lab/KEEP_ALIVE")).exists()
        if self.a.no_shutdown or keep:
            self.log("shutdown skipped (--no-shutdown or /opt/lab/KEEP_ALIVE): instances stay up until the Terraform expiry timers")
            (self.meta / "NO_SHUTDOWN").write_text(self.utc())          # tells the independent guard not to stop them either
            return
        for attempt in range(1, 6):
            code, res = self.w.call("POST", "/lab/admin/shutdown", {"delay_s": 60}, timeout=30)
            self.log(f"worker poweroff requested (try {attempt}): {code} {res}")
            if code == 200:
                break
            time.sleep(20)
        else:
            self.log("WORKER SHUTDOWN COULD NOT BE REQUESTED: the worker will run until its Terraform expiry timer (check EC2 and stop it)")
        self.sync(self.meta, "_run")
        self.sh(["shutdown", "-h", "+2", "bench finished: stopping the driver"], timeout=30)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", default=os.environ.get("LAB_WORKER_IP"), help="worker PRIVATE IP")
    ap.add_argument("--bucket", default=os.environ.get("LAB_BUCKET"))
    ap.add_argument("--region", default=os.environ.get("LAB_REGION", "us-east-1"))
    ap.add_argument("--run-id", default=None, help="default: bench-<UTC timestamp>-<hex>")
    ap.add_argument("--out", default="/opt/lab/results")
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--jmeter-image", default="moelab-jmeter")
    ap.add_argument("--deadline-min", type=float, default=165, help="no new work after this many minutes from driver boot (minus the export reserve)")
    ap.add_argument("--export-reserve-min", type=float, default=20, help="kept free at the end for exports, S3 verification and shutdown")
    ap.add_argument("--anchor", choices=["boot", "now"], default="boot")
    ap.add_argument("--proxy-timeout-min", type=float, default=40, help="how long to wait for the worker to finish its OWN bootstrap (proxy + image pull + bundle); 14-19 min seen")
    ap.add_argument("--boot-timeout-min", type=float, default=25, help="how long to wait for the worker's own bootstrap to start the boot server")
    ap.add_argument("--first-boot-min", type=float, default=18, help="estimate for the first model download + load (used for group fit only)")
    ap.add_argument("--restart-timeout-min", type=float, default=25, help="ceiling for one server (re)start incl. a first-time model download")
    ap.add_argument("--smoke-timeout-min", type=float, default=6)
    ap.add_argument("--idle-seconds", type=int, default=12, help="idle VRAM sampling after ready, before any load")
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--gen-seed", type=int, default=1234)
    ap.add_argument("--max-tokens", type=int, default=64)
    # matched arms
    ap.add_argument("--matched-kv-mib", type=int, default=10240)
    ap.add_argument("--matched-seqs", type=int, default=16)
    ap.add_argument("--matched-conc", default="1,4,8")
    ap.add_argument("--matched-per-conc", type=int, default=15)
    ap.add_argument("--matched-min-n", type=int, default=30)
    ap.add_argument("--matched-max-n", type=int, default=120)
    # sweeps
    ap.add_argument("--sweep-seqs", type=int, default=64)
    ap.add_argument("--gpu-util", type=float, default=0.92)
    ap.add_argument("--ladder-short", default="4,8,16,32,64")
    ap.add_argument("--ladder-long", default="4,8,16,24,32")
    ap.add_argument("--ctx-tokens", type=int, default=2000)
    ap.add_argument("--kvbound-mib", type=int, default=1536, help="resident KV bytes in the KV-bound pair (small, so KV capacity can bind)")
    ap.add_argument("--headroom-mib", type=int, default=238, help="fallback for the VRAM cached mode saves, if group A did not measure it")
    ap.add_argument("--slo-ttft-s", type=float, default=3.0, help="TARGET fixed before the run: p95 time-to-first-token (short prompts)")
    ap.add_argument("--slo-e2e-s", type=float, default=12.0)
    ap.add_argument("--slo-ttft-long-s", type=float, default=10.0)
    ap.add_argument("--slo-e2e-long-s", type=float, default=25.0)
    # offload settings (identical in every cached arm)
    ap.add_argument("--gpu-slots", type=int, default=64)
    ap.add_argument("--host-mib", type=int, default=192)
    ap.add_argument("--layers", default="0", help="offloaded layers; more than '0' needs those shards staged first")
    ap.add_argument("--sustained-min", type=int, default=60, help="sustained cached load (JMeter, closed loop) in minutes; trimmed to whole epochs that fit")
    ap.add_argument("--epoch-min", type=int, default=10)
    ap.add_argument("--quality-max-tokens", type=int, default=700)
    ap.add_argument("--slo-max-error-rate", type=float, default=0.0)
    ap.add_argument("--plan", choices=["capacity", "kvcap", "allayer", "allayer-pilot", "allayer-slots", "mig", "vram"], default="capacity", help="allayer-pilot = short GPU pilot for the all-layer comparison; allayer = the endurance run; capacity = matched + KV-bound + util pairs; kvcap = tune each mode's KV to a shared VRAM budget, sweep, quality, sustained")
    ap.add_argument("--jmeter-host", default=None, help="host the JMeter containers call (default: the worker private IP)")
    ap.add_argument("--vram-budget-mib", type=int, default=44800, help="kvcap: SAME total nvidia-smi budget for both modes (L40S = 46,068 MiB; about 1.2 GiB left for safety)")
    ap.add_argument("--kv-margin-mib", type=int, default=256)
    ap.add_argument("--kv-seqs", type=int, default=64)
    ap.add_argument("--kv-gpu-util", type=float, default=0.97)
    ap.add_argument("--kv-min-mib", type=int, default=2048)
    ap.add_argument("--kv-max-mib", type=int, default=30000)
    ap.add_argument("--seqs-extra-mib", type=int, default=150, help="added to the non-KV footprint measured on the 16-sequence boot server")
    ap.add_argument("--expected-saving-mib", type=int, default=238, help="offload saving assumed ONLY for the first cached start; the measured value replaces it")
    ap.add_argument("--tune-attempts", type=int, default=3, help="max target starts per mode")
    ap.add_argument("--tune-step-mib", type=int, default=512)
    ap.add_argument("--refine-tolerance-mib", type=int, default=300)
    ap.add_argument("--stress-conc", type=int, default=32)
    ap.add_argument("--stress-ctx", type=int, default=2000)
    ap.add_argument("--stress-n", type=int, default=64)
    ap.add_argument("--stress-timeout-min", type=float, default=8)
    ap.add_argument("--ladder-kv", default="1,4,8,16,32,64")
    ap.add_argument("--kv-per-conc", type=int, default=8)
    ap.add_argument("--kv-min-n", type=int, default=32)
    ap.add_argument("--kv-max-n", type=int, default=256)
    # all-layer plans
    ap.add_argument("--al-R", type=float, default=0.1, help="base arrival rate R (req/s); the stages offer R, 2R, 4R, 8R. Set from the pilot's printed R")
    ap.add_argument("--al-stage-s", type=int, default=1800)
    ap.add_argument("--al-seqs", type=int, default=128, help="max_num_seqs: must be high enough that KV, not the sequence cap, can bind")
    ap.add_argument("--al-max-len", type=int, default=36864)
    ap.add_argument("--al-host-mib", type=int, default=13600, help="host mirror: 192 experts/layer x 40 layers x 1.688 MiB = 12,963 MiB, plus 5%%")
    ap.add_argument("--al-fixed-kv-mib", type=int, default=16384, help="identical fixed KV allocation in the memory-saving diagnostic")
    ap.add_argument("--al-diag-s", type=int, default=300)
    ap.add_argument("--al-ladder", default="0.1,0.2,0.4,0.8,1.6,3.2")
    ap.add_argument("--al-rung-s", type=int, default=90)
    ap.add_argument("--al-pilot-kv-big", type=int, default=16384)
    ap.add_argument("--al-pilot-kv-small", type=int, default=2048)
    ap.add_argument("--al-flat-min", type=float, default=8)
    ap.add_argument("--al-ttft-s", type=float, default=3.0)
    ap.add_argument("--al-itl-ms", type=float, default=150.0)
    ap.add_argument("--al-req-timeout-s", type=int, default=900)
    ap.add_argument("--al-expected-saving-mib", type=int, default=11500)
    ap.add_argument("--al-stress-conc", type=int, default=48)
    ap.add_argument("--al-stress-ctx", type=int, default=12000)
    ap.add_argument("--al-stress-n", type=int, default=96)
    # slot-budget pilot (authoritative host store): resident reference vs cached at several slot counts
    ap.add_argument("--sl-slots", default="224,192")
    ap.add_argument("--sl-kv-mib", type=int, default=16384, help="resident reference KV; each cached arm gets this PLUS the VRAM its freed slots buy (same total VRAM)")
    ap.add_argument("--sl-kv-margin-mib", type=int, default=512)
    ap.add_argument("--sl-host-mib", type=int, default=18000, help="host store budget for all 40 layers: 17,280 MiB of experts plus headroom")
    ap.add_argument("--sl-ladder", default="0.8,1.6,3.2", help="KV-bound rungs (resident at 16 GiB KV reached 100%% KV use from about 1.6 req/s in the earlier pilot)")
    ap.add_argument("--sl-rung-s", type=int, default=90)
    ap.add_argument("--sl-rate", type=float, default=0.1, help="the low-rate latency check")
    ap.add_argument("--sl-low-s", type=int, default=240)
    ap.add_argument("--sl-req-timeout-s", type=int, default=240)
    ap.add_argument("--no-shutdown", action="store_true")
    ap.add_argument("--plan-only", action="store_true", help="print the plan and the time/cost fit; touch nothing")
    ap.add_argument("--finalize-only", action="store_true", help="safety net: export + upload + shutdown for an existing --run-id")
    sys.modules.setdefault("bench", sys.modules[__name__])      # mig_bench subclasses THIS module's Bench and raises THIS StageFailed
    import mig_bench
    import vram_bench
    mig_bench.add_args(ap)
    vram_bench.add_args(ap)
    a = ap.parse_args()
    if not a.run_id:
        a.run_id = "bench-" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + os.urandom(2).hex()
    if not a.worker and not a.plan_only:
        ap.error("--worker (private IP) is required")
    b = mig_bench.MigBench(a) if a.plan == "mig" else vram_bench.VramBench(a) if a.plan == "vram" else Bench(a)
    if a.plan_only:
        print_plan(b)
        return 0
    if a.finalize_only:
        b.finalize("aborted", "finalize-only (safety net after the benchmark process ended)")
        return 0

    def on_term(signum, frame):
        raise Interrupted(f"signal {signum}")
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    rc = 0
    try:
        b.run()
        b.finalize("completed")
    except (StageFailed, Interrupted) as e:
        b.log(f"FATAL: {e}")
        b.summary["fatal"] = str(e)
        b.finalize("failed", str(e))
        rc = 2
    except Exception as e:                                                        # noqa: BLE001
        b.log(f"UNEXPECTED {type(e).__name__}: {e}")
        b.summary["fatal"] = f"{type(e).__name__}: {e}"
        b.finalize("failed", f"{type(e).__name__}: {e}")
        rc = 3
    return rc


def print_plan(b):
    plan = b.plan()
    tot = b.a.first_boot_min
    print(f"run id {b.run_id}\ndeadline {b.a.deadline_min:.0f} min from boot, export reserve {b.a.export_reserve_min:.0f} min -> work window "
          f"{b.a.deadline_min - b.a.export_reserve_min:.0f} min\nfirst boot + model download (estimate): {b.a.first_boot_min:.0f} min")
    for arm in plan:
        print(f"  [{arm['group']}] {arm['id']:22s} {arm['mode']:15s} ~{arm['est_min']:3d} min  restart={arm['restart']}")
        for s in arm["plan_stages"]:
            print(f"        stage {s['name']:11s} {s['exp']}  est {s['est_s'] // 60:3d} min  timeout {s['timeout_s'] // 60:3d} min  {' '.join(s['args']) if not callable(s['args']) else '(args decided at run time from the matched results)'}")
        tot += arm["est_min"]
    work = b.a.deadline_min - b.a.export_reserve_min
    print(f"estimated total {tot:.0f} min vs work window {work:.0f} min -> {'FITS' if tot <= work else 'DOES NOT FIT (later groups are skipped whole)'}")


if __name__ == "__main__":
    sys.exit(main())
