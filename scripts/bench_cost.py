#!/usr/bin/env python3
"""Runtime + cost of the unattended benchmark at a chosen deadline. PRICES ARE ASSUMPTIONS (third-party figures, not read from AWS).

    python3 scripts/bench_cost.py [--deadline-min 160] [--reserve-min 10] [--expiry-min 180] [--driver-margin-min 4] [--ceiling 15 --target 10]

Scenarios (hours billed per instance; the driver boots about 1.5 min after the worker and both stop together at the end):
  expected   the plan's own time estimate (jmeter/bench.py --plan-only) + finalization; both instances stopped by bench.py
  deadline   work runs to the deadline, then export + shutdown
  backstop   nothing stops them: Terraform's expiry timers terminate the worker at expiry and the driver at expiry - margin
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

P = dict(gpu=2.2421, driver=0.0832, ebs_gb_month=0.08, ipv4=0.005, s3_get_per_1000=0.0004)
ap = argparse.ArgumentParser()
ap.add_argument("--deadline-min", type=float, default=165)
ap.add_argument("--reserve-min", type=float, default=20)
ap.add_argument("--expiry-min", type=float, default=180)
ap.add_argument("--driver-margin-min", type=float, default=4)
ap.add_argument("--finalize-min", type=float, default=4, help="final export + S3 verification + shutdown after the last stage")
ap.add_argument("--driver-lag-min", type=float, default=1.5)
ap.add_argument("--plan", default="capacity", choices=["capacity", "kvcap"], help="which benchmark plan to price")
ap.add_argument("--s3-gets", type=float, default=400_000, help="all arms together (cached arms dominate)")
ap.add_argument("--ceiling", type=float, default=15)
ap.add_argument("--target", type=float, default=10)
a = ap.parse_args()

plan = subprocess.run([sys.executable, str(Path(__file__).resolve().parent.parent / "jmeter" / "bench.py"), "--plan-only", "--anchor", "now",
                       "--plan", a.plan, "--deadline-min", str(a.deadline_min), "--export-reserve-min", str(a.reserve_min), "--out", "/tmp/bench-cost-plan"],
                      capture_output=True, text=True).stdout
m = re.search(r"estimated total (\d+) min", plan)
expected = min(float(m.group(1)) if m else 140.0, a.deadline_min - a.reserve_min + 2)  # groups that do not fit are skipped, so the work stops at the window


def cost(worker_min, driver_min):
    w = worker_min / 60 * (P["gpu"] + P["ipv4"]) + 200 * P["ebs_gb_month"] * (worker_min / 60) / 730
    d = driver_min / 60 * (P["driver"] + P["ipv4"]) + 30 * P["ebs_gb_month"] * (driver_min / 60) / 730
    return w, d


rows = []
for name, driver_run in (("expected (plan estimate)", expected + a.finalize_min), ("deadline reached", a.deadline_min),
                         ("backstop (expiry timers)", a.expiry_min - a.driver_margin_min)):
    drv = min(driver_run, a.expiry_min - a.driver_margin_min)
    wk = min(drv + a.driver_lag_min + (1 if name != "backstop (expiry timers)" else 0), a.expiry_min)
    w, d = cost(wk, drv)
    s3 = a.s3_gets / 1000 * P["s3_get_per_1000"] + 0.05
    rows.append((name, wk, drv, w, d, s3, w + d + s3))
print(f"unattended benchmark: deadline {a.deadline_min:.0f} min from driver boot, export reserve {a.reserve_min:.0f} min, plan estimate {expected:.0f} min\n")
print(f"{'scenario':26s}{'worker min':>11s}{'driver min':>11s}{'worker $':>10s}{'driver $':>10s}{'S3 etc $':>10s}{'TOTAL $':>9s}")
for n, wk, drv, w, d, s3, t in rows:
    print(f"{n:26s}{wk:11.0f}{drv:11.0f}{w:10.2f}{d:10.2f}{s3:10.2f}{t:9.2f}")
worst = max(r[-1] for r in rows)
print(f"\nworst scenario ${worst:.2f}  vs target ${a.target:.0f}: {'FITS' if worst <= a.target else 'OVER'}   vs ceiling ${a.ceiling:.0f}: {'FITS' if worst <= a.ceiling else 'OVER'}")
print("not included: Hugging Face download (inbound, free), S3->EC2 in-region transfer (free), SSM (free). Expected-case plan minutes are estimates, not measurements.")
