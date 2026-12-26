#!/usr/bin/env python3
"""Cost + time-budget estimate for ONE 3-hour window. ALL PRICES ARE ASSUMPTIONS (third-party trackers / public price list
from memory), not read from AWS (the Pricing API and Budgets were denied to this identity). Edit P below and rerun.

    python3 scripts/cost_estimate.py [--driver t3.large|t3.xlarge|none] [--hours 3] [--sustained-minutes 0]

The GPU bill is set by how long the instance lives (it terminates at the cutoff whether or not you are finished), so the
real question is whether the experiment PLAN fits inside the window. The schedule table below is an estimate of the
plan; the minutes are guesses (model download and per-request latency are the big unknowns), so
treat anything that does not fit as the first thing to drop.
"""
import argparse

P = dict(gpu=2.2421, t3_large=0.0832, t3_xlarge=0.1664, ebs_gb_month=0.08, ipv4_hour=0.005,
         s3_get_per_1000=0.0004, s3_put_per_1000=0.005, s3_gb_month=0.023)

ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=3.0)
ap.add_argument("--driver", default="t3.large", choices=["t3.large", "t3.xlarge", "none"])
ap.add_argument("--sustained-minutes", type=int, default=0, help="optional sustained run inside the window (cached mode)")
ap.add_argument("--s3direct-get-per-s", type=float, default=60, help="GETs/s while s3direct phases run")
ap.add_argument("--cached-get-per-s", type=float, default=8, help="GETs/s averaged over cached phases (mostly hits)")
ap.add_argument("--layers", type=int, default=1, help="offloaded layers staged (257 PUTs each)")
ap.add_argument("--budget", type=float, default=10.0, help="USD ceiling to compare the total against")
a = ap.parse_args()
BUDGET = a.budget
H = a.hours

# (step, minutes, s3 mode that generates GETs)
SCHEDULE = [
    ("boot, image pull, model download, first resident start", 25, None),
    ("resident-eager: restart + parity set + M (conc 1,4,8)", 22, None),
    ("cached: restart + verify_offload (GO / NO-GO)", 9, "cached"),
    ("cached: CAL (5 domains x 40 prompts)", 12, "cached"),
    ("cached: W chain tech,tech,travel,travel,tech,mixed (6 x 100 prompts)", 20, "cached"),
    ("cached: E mixed (150 prompts)", 8, "cached"),
    ("cached: F preload arms (2 domains x 3 arms x 30)", 18, "cached"),
    ("cached: M (conc 1,4,8) + P parity", 14, "cached"),
    ("cached: T trace pass (conc 1, 5 domains)", 8, "cached"),
    ("s3direct (last: cheapest to drop): restart + verify + parity + short M", 21, "s3direct"),
    ("export evidence + pull results + teardown margin", 12, None),
]
if a.sustained_minutes:
    SCHEDULE.insert(-1, (f"cached: sustained {a.sustained_minutes} min", a.sustained_minutes, "cached"))
used = sum(m for _, m, _ in SCHEDULE)
print(f"time plan inside the {H * 60:.0f}-minute window")
for k, m, _ in SCHEDULE:
    print(f"  {m:4d} min  {k}")
print(f"  {used:4d} min  TOTAL  -> {'FITS' if used <= H * 60 else 'OVER'} ({H * 60 - used:+.0f} min slack)\n")

rows = [("GPU g6e.2xlarge", H * P["gpu"]), ("worker EBS 200 GB gp3", 200 * P["ebs_gb_month"] * H / 730), ("worker public IPv4", H * P["ipv4_hour"])]
if a.driver != "none":
    rows += [(f"driver {a.driver}", H * (P["t3_large"] if a.driver == "t3.large" else P["t3_xlarge"])),
             ("driver EBS 30 GB gp3", 30 * P["ebs_gb_month"] * H / 730), ("driver public IPv4", H * P["ipv4_hour"])]
g_dir = sum(m for _, m, k in SCHEDULE if k == "s3direct") * 60 * a.s3direct_get_per_s
g_cac = sum(m for _, m, k in SCHEDULE if k == "cached") * 60 * a.cached_get_per_s
rows += [(f"S3 GETs ({g_dir + g_cac:,.0f}: s3direct {g_dir:,.0f} + cached {g_cac:,.0f})", (g_dir + g_cac) / 1000 * P["s3_get_per_1000"]),
         (f"S3 PUTs while staging ({257 * a.layers + 3 * a.layers})", (260 * a.layers) / 1000 * P["s3_put_per_1000"]),
         ("S3 PUTs for results (~2k)", 2 / 1000 * P["s3_put_per_1000"] * 1000 / 1000),
         ("S3 storage ~1 GB (shards + results) for the month", 1.0 * P["s3_gb_month"])]
tot = sum(v for _, v in rows)
for k, v in rows:
    print(f"  {k:<62} ${v:7.3f}")
print(f"  {'TOTAL':<62} ${tot:7.3f}   vs ${BUDGET:.0f} budget: {'FITS' if tot <= BUDGET else 'OVER'} (margin ${BUDGET - tot:+.2f})")
print("  not included: Hugging Face download (inbound, free), S3->EC2 in-region transfer (free), SSM (free), CloudWatch (not used).")
print(f"  S3 sensitivity: every extra 1,000,000 GETs costs ${1000 * P['s3_get_per_1000']:.2f}; an hour of s3direct at 1,000 GET/s would add ${3.6e6 / 1000 * P['s3_get_per_1000']:.2f}.")
print("  The GPU line dominates and is fixed by the cutoff, so S3 only matters if s3direct runs long: keep it to the short M/parity phases.")
