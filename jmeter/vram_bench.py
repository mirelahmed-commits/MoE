#!/usr/bin/env python3
"""VRAM-to-compute pilot (bench.py --plan vram): does the GPU memory that all-layer expert offload frees buy more QUALIFYING traffic?

One physical GPU, one long-context workload (same corpus, same seeded arrivals, same generation settings in every arm). Arms, in order:
  R_big     resident, large KV (the best resident setup the GPU can host; compute- or TTFT-bound, not KV-bound)
  R_tight   resident, small fixed KV = the memory BUDGET B (weights + KV_tight)
  -- proof gate: R_tight must be memory-bound (KV use ~100% / queue at the rung where it fails) while R_big qualifies at that rung. If not: stop, report. --
  O<S>_fixed  offload (all 40 layers, host RAM authoritative, S GPU slots per layer) with KV = KV_tight: reclaimed VRAM and the latency/throughput penalty
  O<S>_use    offload with KV = KV_tight + MEASURED reclaimed VRAM (same total budget B): does the extra KV serve more qualifying traffic?
Qualifying = the highest ladder rung such that it and every lower rung meet p95 TTFT <= 3 s, p95 inter-token <= 150 ms and zero errors/timeouts.
A second replica is NOT an arm here: two cached replicas need two pinned host stores (about 2 x 43 GiB container memory) and the 64 GiB host cannot hold them;
the memory arithmetic is recorded in the summary. Every arm is saved to S3 as it finishes (Bench.run_arm); the comparison is built on the Mac by analysis/vram_report.py.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import allayer_checks as AC                                                     # noqa: E402
from bench import Bench, StageFailed                                            # noqa: E402

TOK_PER_MIB = 706087 / 16384            # measured: KV tokens per MiB of fixed KV allocation (resident arm, 16 GiB)


def qualifying(rows):
    """Highest rung such that it and all lower rungs meet the targets."""
    best = None
    for r in rows or []:
        if not r.get("meets_targets"):
            break
        best = r
    return best


class VramBench(Bench):
    # ------------------------------------------------------------------ plan
    def plan(self):
        a = self.a
        a.al_ladder, a.sl_ladder, a.sl_rung_s, a.al_rung_s = a.vr_ladder, a.vr_ladder, a.vr_rung_s, a.vr_rung_s
        a.al_req_timeout_s = a.sl_req_timeout_s = a.vr_req_timeout_s
        common = {"max_seqs": a.al_seqs, "max_len": a.al_max_len}
        n_r = len(a.vr_ladder.split(","))
        ladder_min = (n_r * a.vr_rung_s + a.vr_req_timeout_s) // 60 + 2

        def ladder():
            return {**self.al_stage("L_ladder", "ladder", a.vr_rung_s, ladder_min), "pre": self.al_window_pre, "post": self.vr_post_ladder}

        def quality():
            return {"name": "Q_quality", "exp": "AL", "est_s": 420, "timeout_s": 1200, "post": self.vr_post_quality,
                    "args": lambda arm: ["quality", "--quality", self.al["quality"], "--concurrency", "8", "--timeout-s", "600"]}
        call = lambda name, fn: {"name": name, "exp": "CALL", "args": fn, "est_s": 120, "timeout_s": 900}   # noqa: E731
        res = lambda aid, kv, prep: {"group": "A", "id": aid, "mode": "resident-eager", "restart": {**common, "kv_mib": kv}, "est_min": ladder_min + 8,
                                     "plan_stages": [call("prep", prep), ladder(), quality()]}
        arms = [] if a.vr_reuse_resident else [res("R_big", a.vr_kv_big, self.vr_prep_resident), res("R_tight", a.vr_kv_tight, self.vr_prep_tight)]
        for S in [int(x) for x in a.vr_slots.split(",")]:
            base = {"group": "A", "mode": "cached", "slots": S, "est_min": ladder_min + 10}
            cached = lambda kv: {**common, "gpu_slots": S, "host_mib": a.sl_host_mib, "layers": "all", "kv_mib": kv}   # noqa: E731
            fixed = {**base, "id": f"O{S}_fixed", "restart": cached(a.vr_kv_tight), "gate": self.vr_gate_offload, "variant": "fixed",
                     "plan_stages": [call("prep", self.vr_prep_cached), ladder(), quality()]}
            use = {**base, "id": f"O{S}_use", "restart": cached(a.vr_kv_tight), "gate": lambda arm, S=S: self.vr_gate_use(arm, S), "resolve": lambda arm, S=S: self.vr_resolve_use(arm, S),
                   "variant": "use", "plan_stages": [call("prep", self.vr_prep_cached), ladder(), quality()]}
            arms += [fixed, use]
        if a.vr_arms:                                     # explicit order; resident big last = optional reference that deadline logic may skip
            order = [x.strip() for x in a.vr_arms.split(",") if x.strip()]
            byid = {x["id"]: x for x in arms}
            missing = [x for x in order if x not in byid]
            if missing:
                raise StageFailed(f"--vr-arms names unknown arms {missing}; known: {sorted(byid)}")
            arms = [byid[x] for x in order]
        return arms

    # ------------------------------------------------------------------ workload
    def vr_prepare(self):
        a, wd = self.a, self.dir / "_workload"
        wd.mkdir(parents=True, exist_ok=True)
        wl = [sys.executable, str(HERE / "allayer_workload.py")]
        r = self.sh(wl + ["pilot", "--out", str(wd), "--ladder", a.vr_ladder, "--rung-s", str(a.vr_rung_s), "--seed", str(a.seed), "--mix", a.vr_mix], timeout=900)
        q = self.sh(wl + ["quality", "--out", str(wd), "--seed", str(a.seed)], timeout=600)
        if r.returncode != 0 or q.returncode != 0:
            raise StageFailed(f"workload build failed: {(r.stderr or r.stdout or q.stderr or q.stdout)[-400:]}")
        self.al = {"dir": wd, "corpus": str(wd / "corpus.jsonl"), "schedule": str(wd / "schedule.tsv"), "quality": str(wd / "quality.jsonl")}
        self.al_state = {"findings": []}
        self.summary["workload"] = {"mix": a.vr_mix, "ladder_req_per_s": a.vr_ladder, "rung_s": a.vr_rung_s, "seed": a.seed,
                                    "kv_tokens_per_mib": round(TOK_PER_MIB, 2), "kv_tight_mib": a.vr_kv_tight, "kv_big_mib": a.vr_kv_big,
                                    "kv_tight_tokens_est": int(a.vr_kv_tight * TOK_PER_MIB)}
        self.log(f"workload ready: mix {a.vr_mix}, ladder {a.vr_ladder} req/s x {a.vr_rung_s}s ({sum(1 for _ in open(wd / 'schedule.tsv'))} arrivals); "
                 f"KV tight {a.vr_kv_tight} MiB (~{int(a.vr_kv_tight * TOK_PER_MIB):,} tokens), big {a.vr_kv_big} MiB")
        self.sync(wd, "_workload")

    # ------------------------------------------------------------------ per-arm hooks
    def vr_prep_resident(self, arm):
        arm["host_mem"] = self.sl_host_mem(arm)
        arm["idle_vram_mib"] = self.idle_vram()
        self.log(f"  [{arm['id']}] idle VRAM {arm['idle_vram_mib']} MiB, KV allocation {arm['restart']['kv_mib']} MiB")

    def vr_prep_tight(self, arm):
        self.vr_prep_resident(arm)
        self.al_state["resident_arm"] = arm            # the same-VRAM reference for the offload arms

    def vr_prep_cached(self, arm):
        """Fail in the first minute if the server is not running the policy this experiment is about (a wrong Terraform default once cost a whole arm)."""
        pol = (arm.get("config") or {}).get("host_policy")
        if pol != "authoritative":
            raise StageFailed(f"[{arm['id']}] the server runs host_policy={pol!r}, not 'authoritative': the offload arm would measure the old write-back design. "
                              f"Relaunch with -var host_policy=authoritative -var host_mib=18000.")
        self.sl_prep_cached(arm)

    def vr_post_ladder(self, arm, rec):
        self.sl_post_ladder(arm, rec)
        rows = arm.get("B_rungs") or []
        for r in rows:
            r["queue_or_kv_bound"] = bool((r.get("kv_usage_max") or 0) >= 0.9 or (r.get("waiting_max") or 0) >= 4)
        q = qualifying(rows)
        arm["qualifying"] = {"rung": q["rung"], "offered_req_per_s": q["offered_req_per_s"], "out_tok_per_s": q["out_tok_per_s"]} if q else None
        self.log(f"  [{arm['id']}] qualifying rung: {arm['qualifying']}")

    def vr_post_quality(self, arm, rec):
        try:
            arm["quality"] = json.load(open(self.dir / arm["id"] / "Q_quality" / "quality_summary.json"))
        except (OSError, ValueError):
            arm["quality"] = {"error": "no quality summary"}
        self.log(f"  [{arm['id']}] quality {json.dumps(arm['quality'])[:260]}")

    # ------------------------------------------------------------------ gates and the memory-matched KV
    def arm_by_id(self, aid):
        for x in self.summary["arms"]:
            if x["id"] == aid:
                return x
        return None

    def proof(self):
        """Is the workload memory-bound? tight fails at a rung where big qualifies, and the tight failure shows KV pressure (use >= 0.9 or a queue)."""
        big, tight = self.arm_by_id("R_big"), self.arm_by_id("R_tight")
        if not big or not tight or big.get("status") != "ok" or tight.get("status") != "ok":
            return {"proven": False, "why": "a resident proof arm did not complete"}
        bq, tq = big.get("qualifying"), tight.get("qualifying")
        brows, trows = big.get("B_rungs") or [], tight.get("B_rungs") or []
        first_fail = next((r for r in trows if not r["meets_targets"]), None)
        if first_fail is None:
            return {"proven": False, "why": "R_tight met the targets on every rung: the ladder never reached the KV limit", "big": bq, "tight": tq}
        big_at = next((r for r in brows if r["rung"] == first_fail["rung"]), None)
        ev = {"tight_first_failing_rung": {k: first_fail.get(k) for k in ("rung", "nominal_rate", "ttft_p95", "itl_p95", "kv_usage_max", "waiting_max", "failed", "timeouts", "queue_or_kv_bound")},
              "big_at_that_rung": {k: (big_at or {}).get(k) for k in ("rung", "ttft_p95", "itl_p95", "kv_usage_max", "waiting_max", "meets_targets")},
              "big_qualifying": bq, "tight_qualifying": tq}
        gain = (bq or {}).get("out_tok_per_s", 0) - (tq or {}).get("out_tok_per_s", 0)
        proven = bool(first_fail.get("queue_or_kv_bound") and big_at and big_at.get("meets_targets") and gain > 0)
        ev.update(proven=proven, qualifying_gain_tok_per_s=round(gain, 2),
                  why="" if proven else "tight failed without KV pressure, or big did not qualify where tight failed, or no qualifying gain")
        return ev

    def vr_gate_offload(self, arm):
        if self.a.vr_force:                               # R_big may run after the offload arms: the proof is computed at the end instead
            return True
        if "proof" not in self.summary:
            self.summary["proof"] = self.proof()
            self.log(f"PROOF GATE: {json.dumps(self.summary['proof'])[:600]}")
            self.save()
        return self.summary["proof"].get("proven", False) or bool(self.a.vr_force)

    def vr_gate_use(self, arm, S):
        if self.a.vr_use_ungated:                         # run the reinvestment arm even when fixed-KV offload missed the targets
            fixed = self.arm_by_id(f"O{S}_fixed")
            if not (fixed and fixed.get("status") == "ok" and fixed.get("idle_vram_mib")):
                self.log(f"  {arm['id']}: skipped, O{S}_fixed did not complete, so the reclaimed VRAM was never measured")
                return False
            return True
        fixed = self.arm_by_id(f"O{S}_fixed")
        ok = bool(fixed and fixed.get("status") == "ok" and fixed.get("qualifying"))
        if not ok:
            self.log(f"  {arm['id']}: skipped, O{S}_fixed qualified on no rung, so extra KV cannot fix its latency")
        return ok

    def reclaimed_mib(self, S):
        """Non-KV VRAM resident minus cached (idle VRAM minus that arm's own KV allocation), both measured."""
        res, fixed = self.arm_by_id("R_tight"), self.arm_by_id(f"O{S}_fixed")
        if not res or not fixed or not res.get("idle_vram_mib") or not fixed.get("idle_vram_mib"):
            return None
        return (res["idle_vram_mib"] - res["restart"]["kv_mib"]) - (fixed["idle_vram_mib"] - fixed["restart"]["kv_mib"])

    def vr_resolve_use(self, arm, S):
        rec = self.reclaimed_mib(S)
        arm["reclaimed_mib_measured"] = rec
        extra = max(0, int((rec or 0) - self.a.sl_kv_margin_mib))
        arm["restart"]["kv_mib"] = self.a.vr_kv_tight + extra
        arm["budget_note"] = (f"KV = tight {self.a.vr_kv_tight} + measured reclaimed {rec} - margin {self.a.sl_kv_margin_mib} = {arm['restart']['kv_mib']} MiB "
                              f"(total VRAM target <= R_tight's {(self.arm_by_id('R_tight') or {}).get('idle_vram_mib')} MiB)")
        self.log(f"  {arm['id']}: {arm['budget_note']}")

    def vr_warm(self):
        """A fresh worker has no model on disk. The boot server downloads it (about 5 min); restarting into cached mode before that finishes
        makes the cached engine download it too, and the vLLM frontend gives up after 600 s of engine start-up. Wait for the boot server first."""
        if getattr(self, "_warm", False):
            return
        t0, last = time.time(), 0
        while True:
            st = self.w.status() or {}
            if st.get("healthy"):
                break
            if (st.get("container") or {}).get("state") in ("exited", "dead"):
                raise StageFailed("the boot server exited before it became healthy (model download or start failed)")
            if time.time() - t0 > self.a.boot_timeout_min * 60:
                raise StageFailed(f"boot server not healthy after {self.a.boot_timeout_min} min")
            if time.time() - last > 120:
                self.log(f"  waiting for the boot server (model download) before the first restart: {(time.time() - t0) / 60:.0f} min")
                last = time.time()
            time.sleep(10)
        self._warm = True
        self.log(f"boot server healthy after {(time.time() - t0) / 60:.1f} min: the model is on the worker's disk; restarts will not re-download it")

    def run_arm(self, arm):
        self.vr_warm()
        gate, resolve = arm.get("gate"), arm.get("resolve")
        if self.usable() < arm["est_min"] * 60:
            self.log(f"SKIP {arm['id']}: needs ~{arm['est_min']} min, {self.usable() / 60:.0f} min left before the export reserve")
            self.summary["skipped"].append({"arm": arm["id"], "reason": "deadline", "need_min": arm["est_min"], "left_min": round(self.usable() / 60)})
            self.save()
            return
        if gate and not gate(arm):
            self.log(f"SKIP {arm['id']}: gate not passed")
            self.summary["skipped"].append({"arm": arm["id"], "reason": "gate"})
            self.save()
            return
        if resolve:
            resolve(arm)
        super().run_arm(arm)

    def vr_load_resident(self):
        """--vr-reuse-resident s3://.../bench_summary.json: the two resident arms measured earlier (same GPU type, DIFFERENT instance; flagged in the report)."""
        src = self.a.vr_reuse_resident
        if not src.startswith(("s3://", "/")):                 # Terraform's bench_extra_args rule forbids ':'; a bucket-relative key is accepted
            src = f"s3://{self.a.bucket}/{src.lstrip('/')}"
        r = (self.sh(["cat", src]) if src.startswith("/") else self.sh(["aws", "s3", "cp", src, "-", "--region", self.a.region], timeout=120))
        if r.returncode != 0:
            raise StageFailed(f"cannot read the reused resident summary {src}: {r.stderr[-200:]}")
        prev = json.loads(r.stdout)
        got = [x for x in prev["arms"] if x["id"] in ("R_big", "R_tight") and x.get("status") == "ok"]
        if {x["id"] for x in got} != {"R_big", "R_tight"}:
            raise StageFailed("the reused summary lacks a completed R_big and R_tight")
        for x in got:
            x["reused_from"] = {"s3_summary": src, "run_id": prev.get("run_id"), "note": "measured on a different instance of the same GPU type"}
            self.summary["arms"].append(x)
        self.summary["reused_resident"] = {"from": src, "run_id": prev.get("run_id")}
        self.log(f"reused resident arms R_big and R_tight from {prev.get('run_id')}")
        self.save()

    def run(self):
        self.vr_prepare()
        if self.a.vr_reuse_resident:
            self.vr_load_resident()
        super().run()
        if self.a.vr_force or "proof" not in self.summary:
            self.summary["proof"] = self.proof()
            self.save()


def add_args(ap):
    ap.add_argument("--vr-ladder", default="0.1,0.15,0.2,0.25,0.3,0.4", help="offered req/s per rung (the same for every arm)")
    ap.add_argument("--vr-rung-s", type=int, default=120)
    ap.add_argument("--vr-req-timeout-s", type=int, default=240)
    ap.add_argument("--vr-mix", default="longctx")
    ap.add_argument("--vr-kv-big", type=int, default=16384)
    ap.add_argument("--vr-kv-tight", type=int, default=2048, help="the memory budget: resident weights + this KV allocation")
    ap.add_argument("--vr-slots", default="224,192", help="GPU slots per layer for the offload arms, one fixed+use pair each")
    ap.add_argument("--vr-reuse-resident", default="", help="s3 URL (or a key inside --bucket) of an earlier bench_summary.json whose completed R_big and R_tight arms are reused instead of re-measured")
    ap.add_argument("--vr-arms", default="", help="comma list and ORDER of arms, e.g. R_tight,O224_fixed,O224_use,R_big (default: R_big,R_tight,then each slot count fixed+use)")
    ap.add_argument("--vr-use-ungated", type=int, default=0, help="1 = run the KV-reinvestment arm even if the fixed-KV offload arm qualified on no rung")
    ap.add_argument("--vr-force", type=int, default=0, help="1 = run the offload arms even if the proof gate fails (debug only)")
