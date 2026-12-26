#!/usr/bin/env python3
"""Does stopping or CRASHING the benchmark service still save diagnostics and shut down both instances, through a path independent of that service?

    python3 ops/test_guard.py --bundle build/lab_bundle.tgz --driver-script <rendered driver.sh>

Real: the driver's own bench_inner.sh and guard.sh (extracted from the rendered Terraform template, /opt/lab rebased into a sandbox), bench.py from the
bundle, curl. Fake: the worker's proxy (127.0.0.1:8080), and shims for aws / docker / shutdown / systemctl (systemctl says "lab-bench is active" while the
service's process is alive). The guard runs as a SEPARATE process group from the benchmark service, as the real lab-guard unit is separate from lab-bench.
Scenarios: crash (SIGKILL of the whole service group: no finalize can run inside it), stop (SIGTERM, what `systemctl stop` sends), keepalive.
"""
import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_bench_startup as T  # noqa: E402


def sandbox(base, name, bundle, driver_script):
    root = T.build_sandbox(Path(base) / name, bundle, driver_script)
    txt = Path(driver_script).read_text()
    m = re.search(r"cat > /opt/lab/guard\.sh <<'EOG'\n(.*?)\nEOG\n", txt, re.S)
    assert m, "guard.sh not found in the rendered driver script"
    g = m.group(1).replace("/opt/lab", str(root / "opt/lab")).replace("python3 ", f"{sys.executable} ")
    (root / "guard.sh").write_text(g + "\n")
    os.chmod(root / "guard.sh", 0o755)
    (root / "bin/systemctl").write_text(f'#!/bin/sh\n# only: systemctl is-active --quiet lab-bench\n[ -f {root}/lab-bench.pid ] && kill -0 "$(cat {root}/lab-bench.pid)" 2>/dev/null\n')
    os.chmod(root / "bin/systemctl", 0o755)
    return root


def start(root, run_id, extra):
    env = {**os.environ, "PATH": f"{root}/bin:{os.environ['PATH']}", "PYTHONDONTWRITEBYTECODE": "1", "LAB_KEEP_ALIVE": str(root / "opt/lab/KEEP_ALIVE")}
    (root / "opt/lab/results" / run_id / "_run").mkdir(parents=True, exist_ok=True)
    args = " ".join(["--out", str(root / "opt/lab/results")] + extra)
    svc = subprocess.Popen(["sh", "-c", f"echo $$ > {root}/lab-bench.pid; exec bash {root}/bench_inner.sh {run_id} {args}"], env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)       # its own group, like the lab-bench unit
    time.sleep(0.5)
    guard = subprocess.Popen(["bash", str(root / "guard.sh"), run_id], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)  # separate group = separate unit
    return svc, guard


def wait_log(root, run_id, needle, timeout=90):
    p = root / "opt/lab/results" / run_id / "_run/bench.log"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.exists() and needle in p.read_text():
            return True
        time.sleep(0.5)
    return False


def after_checks(label, root, run_id, fake, expect_shutdown=True):
    rd = root / "opt/lab/results" / run_id
    g = (rd / "_run/guard.log").read_text() if (rd / "_run/guard.log").exists() else ""
    print(f"  --- guard.log ({label}) ---")
    for l in g.splitlines()[:8]:
        print("    ", l[:170])
    shut = [c for c in fake.calls if c["path"] == "/lab/admin/shutdown"]
    exp = [c for c in fake.calls if c["path"] == "/lab/admin/export"]
    s3 = [str(p.relative_to(root / "fake_s3")) for p in (root / "fake_s3").rglob("*") if p.is_file()]
    sd = (root / "shutdown_calls.log").read_text() if (root / "shutdown_calls.log").exists() else ""
    T.check(f"[{label}] guard noticed the benchmark service ended", "no longer active" in g)
    T.check(f"[{label}] diagnostics saved: run finalized (FINALIZED marker)", (rd / "_run/FINALIZED").exists())
    T.check(f"[{label}] worker evidence export requested", len(exp) >= 1, f"{len(exp)} calls")
    T.check(f"[{label}] bench.log + summary uploaded to the run's S3 prefix", any(f"results/{run_id}/_run/bench.log" in u for u in s3) and any("bench_summary.json" in u for u in s3), f"{len(s3)} objects")
    if expect_shutdown:
        T.check(f"[{label}] WORKER shutdown requested", len(shut) >= 1, f"{len(shut)} requests")
        T.check(f"[{label}] DRIVER shutdown requested (shutdown -h +2)", "-h" in sd and "+2" in sd, sd.strip()[:70])
        T.check(f"[{label}] guard.log uploaded to S3", any("guard.log" in u for u in s3))
    else:
        T.check(f"[{label}] NO shutdown requested (KEEP_ALIVE honoured)", len(shut) == 0 and sd.strip() == "", f"worker {len(shut)}, driver '{sd.strip()[:40]}'")
    return g


def scenario(kind, a):
    fake = T.Fake(absent_s=1, loading_s=2)
    srv = T.start_fake(fake)
    run_id = f"bench-test-guard-{kind}"
    root = sandbox(a.sandbox, kind, a.bundle, a.driver_script)
    extra = ["--idle-seconds", "1"]
    try:
        if kind == "keepalive":
            (root / "opt/lab/KEEP_ALIVE").write_text("x")
        svc, guard = start(root, run_id, extra)
        ok = wait_log(root, run_id, "A_resident_matched: server already running with these settings: adopting")
        T.check(f"[{kind}] benchmark service got as far as adopting the server (mid-run)", ok)
        pgid = os.getpgid(svc.pid)
        if kind == "crash":
            os.killpg(pgid, signal.SIGKILL)                          # nothing inside that service can run any more
            print("  service group SIGKILLed (a crash)")
        else:
            os.killpg(pgid, signal.SIGTERM)                          # what `systemctl stop lab-bench` sends
            print("  service group SIGTERMed (systemctl stop)")
        svc.wait(timeout=60)                                         # reap it: a zombie would still answer kill -0 (systemd tracks real unit state)
        t0 = time.time()
        guard.wait(timeout=240)
        print(f"  guard exited after {time.time() - t0:.0f}s")
        after_checks(kind, root, run_id, fake, expect_shutdown=(kind != "keepalive") or False)
    finally:
        for p in (locals().get("svc"), locals().get("guard")):
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:                                        # noqa: BLE001
                pass
        srv.shutdown()
        srv.server_close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--driver-script", required=True)
    ap.add_argument("--sandbox", default="/tmp/guard_sandbox")
    ap.add_argument("--only", default="crash,stop,keepalive")
    a = ap.parse_args()
    shutil.rmtree(a.sandbox, ignore_errors=True)
    for k in a.only.split(","):
        print(f"\n== {k}")
        scenario(k, a)
    bad = [n for n, ok in T.RESULTS if not ok]
    print(f"\n{len(T.RESULTS) - len(bad)}/{len(T.RESULTS)} checks passed" + (f"; FAILED: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
