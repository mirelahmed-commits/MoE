#!/usr/bin/env python3
"""Offline release checks. Deploys nothing and calls no AWS API.

    python3 scripts/check_release.py            # everything
    python3 scripts/check_release.py --config   # only: do the examples, variables, scripts and docs agree on how to configure a fresh account
    python3 scripts/check_release.py --list     # only: print the exact file list git would publish

Checks
  config   terraform.tfvars.example lists exactly the variables Terraform requires (no default) and nothing undeclared, with placeholders only;
           every `-var name=` in docs/ exists; every MOE_LAB_* / env var the scripts read is documented in config.env.example;
           the IAM examples are placeholder-only and valid JSON once rendered.
  syntax   py_compile every .py, `bash -n` every .sh, `terraform fmt -check` and `terraform validate` when terraform is available.
  scan     the files `git` would publish (untracked and not ignored, as decided by .gitignore, evaluated in a throwaway git dir so no .git is
           created here) are scanned for credentials, account / network identifiers, personal paths and e-mail addresses, plus every exact value
           listed in local/deny.txt (git-ignored; one value per line, e.g. your account id and bucket name). Matched values are NEVER printed.
Exit status is non-zero when any check fails.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TF = ROOT / "terraform" / "qwen4-moe"
fails, notes = [], []


def ok(msg):
    print(f"  ok    {msg}")


def bad(msg):
    fails.append(msg)
    print(f"  FAIL  {msg}")


def declared_vars():
    t = (TF / "variables.tf").read_text()
    out = {}
    for m in re.finditer(r'variable "(\w+)" \{(.*?)\n\}', t, re.S):
        out[m.group(1)] = "default" not in m.group(2)       # True = required
    return out


def public_files():
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ, GIT_DIR=td, GIT_WORK_TREE=str(ROOT))
        subprocess.run(["git", "init", "-q"], env=env, check=True)
        r = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "-z"], env=env, cwd=ROOT, capture_output=True, text=True, check=True)
    return sorted(p for p in r.stdout.split("\0") if p)


def check_config():
    print("config")
    dv = declared_vars()
    required = {k for k, v in dv.items() if v}
    ex = (TF / "terraform.tfvars.example").read_text()
    keys = set(re.findall(r"^([a-z_]+)\s*=", ex, re.M))
    (ok if keys >= required else bad)(f"tfvars.example sets every required variable (required: {sorted(required)}; missing: {sorted(required - keys)})")
    (ok if keys <= set(dv) else bad)(f"tfvars.example sets only declared variables (undeclared: {sorted(keys - set(dv))})")
    vals = re.findall(r'^[a-z_]+\s*=\s*"([^"]*)"', ex, re.M)
    (ok if vals and all(v.startswith("<") and v.endswith(">") for v in vals) else bad)("tfvars.example holds placeholders only (every value is <...>)")
    if re.search(r'default\s*=\s*"(vpc|subnet|ami)-[0-9a-f]{8,}"', (TF / "variables.tf").read_text()):
        bad("variables.tf still has a hardcoded vpc/subnet/ami default")
    else:
        ok("variables.tf has no hardcoded vpc / subnet / ami defaults")

    used = set()
    for f in [p for p in ROOT.glob("docs/*.md")] + [ROOT / "README.md"]:
        if f.exists():
            used |= set(re.findall(r"-var[ =]\"?([a-z_]+)=", f.read_text()))
    (ok if used <= set(dv) else bad)(f"every `-var name=` in README/docs is a declared variable (unknown: {sorted(used - set(dv))})")

    envex = (ROOT / "config.env.example").read_text()
    documented = set(re.findall(r"export (\w+)=", envex))
    needed = set()
    for f in list((ROOT / "scripts").glob("*")) + list((ROOT / "ops").glob("*.sh")):
        if f.is_file():
            needed |= set(re.findall(r"\$\{?(MOE_LAB_\w+)", f.read_text(errors="ignore")))
    for f in list(ROOT.glob("docs/*.md")) + [ROOT / "README.md"]:
        if f.exists():
            needed |= set(re.findall(r"\$\{?(MOE_LAB_\w+)", f.read_text()))
    (ok if needed <= documented else bad)(f"every MOE_LAB_* variable the scripts/docs read is in config.env.example (missing: {sorted(needed - documented)})")
    (ok if {"MOE_LAB_BUCKET", "AWS_PROFILE", "AWS_REGION"} <= documented else bad)("config.env.example sets bucket, profile and region")
    evals = re.findall(r'export \w+="([^"]*)"', envex)
    (ok if all(v.startswith("<") for v in evals) else bad)("config.env.example holds placeholders only")
    for name in ("shard_bucket_name", "aws_profile", "region"):
        (ok if re.search(rf"^{name}\s*=", ex, re.M) else bad)(f"tfvars.example has {name} (pairs with the env example)")

    for name in ("moe-lab-ssm-session.example.json", "worker-role-policy.example.json"):
        raw = (ROOT / "iam" / name).read_text()
        try:
            json.loads(raw.replace("<ACCOUNT_ID>", "123456789012").replace("<REGION>", "us-east-1").replace("<BUCKET_NAME>", "example-bucket"))
            good = not re.search(r"\b\d{12}\b", raw)
            (ok if good else bad)(f"iam/{name}: valid JSON after rendering, no literal account id")
        except ValueError as e:
            bad(f"iam/{name}: not valid JSON after rendering ({e})")
    for old in (ROOT / "iam").glob("*.json"):
        if not old.name.endswith(".example.json"):
            bad(f"iam/{old.name} is not an .example.json file and would be published")


def check_syntax(files):
    print("syntax")
    pys = [f for f in files if f.endswith(".py")]
    errs = []
    for f in pys:
        try:
            compile((ROOT / f).read_text(), f, "exec")          # in memory: writes no .pyc
        except SyntaxError as e:
            errs.append(f"{f}:{e.lineno}: {e.msg}")
    (ok if not errs else bad)(f"{len(pys)} python files compile" + (f" ({errs[:3]})" if errs else ""))
    shs = [f for f in files if f.endswith(".sh")]
    errs = [f for f in shs if subprocess.run(["bash", "-n", str(ROOT / f)], capture_output=True).returncode]
    (ok if not errs else bad)(f"{len(shs)} shell scripts parse (bash -n)" + (f" ({errs})" if errs else ""))
    tf = shutil.which("terraform")
    if not tf:
        notes.append("terraform not on PATH: fmt/validate skipped")
        print("  skip  terraform not on PATH")
        return
    tfs = [str(ROOT / f) for f in files if f.startswith("terraform/") and f.endswith(".tf")]          # public files only, not local tfvars
    r = subprocess.run([tf, "fmt", "-check", "-diff"] + tfs, cwd=TF, capture_output=True, text=True)
    (ok if r.returncode == 0 else bad)("terraform fmt -check" + ("" if r.returncode == 0 else f" (files: {r.stdout.count('+++')})"))
    r = subprocess.run([tf, "validate", "-no-color"], cwd=TF, capture_output=True, text=True)
    (ok if r.returncode == 0 else bad)("terraform validate" + ("" if r.returncode == 0 else f": {(r.stdout + r.stderr).strip()[:300]}"))


PATTERNS = {
    "aws access key id": r"\b(AKIA|ASIA)[0-9A-Z]{16}\b",
    "aws secret assignment (not the dummy 'testing')": r"(?i)aws_secret_access_key\s*[=:]\s*(?!['\"]?testing)['\"]?[A-Za-z0-9/+=]{16,}",
    "private key block": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "huggingface / github / api token": r"\b(hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|github_pat_\w{20,}|sk-[A-Za-z0-9]{20,})\b",
    "hard-coded secret assignment": r"(?i)\b(api[_-]?key|secret|passwd|password|token)\s*[=:]\s*['\"][^'\"\s<]{8,}['\"]",
    "12-digit account id in an arn": r"arn:aws:[a-z0-9-]+:[a-z0-9-]*:\d{12}:",
    "ec2 / vpc resource id": r"\b(i|vol|subnet|vpc|sg|ami|eni|igw|rtb)-[0-9a-f]{8}(?:[0-9a-f]{9})?\b",
    "personal home path": r"/Users/[A-Za-z0-9._-]+|/home/[a-z][a-z0-9_-]+/",
    "e-mail address": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}\b",
    "bucket name pattern with account id": r"\b[a-z0-9-]+-\d{12}\b",
}


def scan(files):
    print("scan (values are never printed)")
    deny = []
    dp = ROOT / "local" / "deny.txt"
    if dp.exists():
        deny = [l.strip() for l in dp.read_text().splitlines() if len(l.strip()) >= 6]
    else:
        notes.append("local/deny.txt missing: exact-value scan skipped (generic patterns still ran)")
    hits, big, binary = {}, [], []
    for f in files:
        p = ROOT / f
        if p.stat().st_size > 1_000_000:
            big.append((f, p.stat().st_size))
        raw = p.read_bytes()
        if b"\0" in raw[:4096]:
            binary.append(f)
            continue
        t = raw.decode("utf-8", "ignore")
        for name, rx in PATTERNS.items():
            n = len([m for m in re.finditer(rx, t)])
            if n:
                hits.setdefault(name, []).append((f, n))
        n = sum(t.count(v) for v in deny)
        if n:
            hits.setdefault(f"exact value from local/deny.txt", []).append((f, n))
    for name in list(PATTERNS) + ["exact value from local/deny.txt"]:
        if name in hits:
            bad(f"{name}: {', '.join(f'{f} x{n}' for f, n in hits[name])}")
        else:
            ok(f"no {name}")
    (ok if not binary else bad)(f"no binary files in the public list" + (f" ({binary})" if binary else ""))
    (ok if not big else bad)(f"no file over 1 MB in the public list" + (f" ({big})" if big else ""))
    for must in ("README.md", "results-public/SUMMARY.md", "results-public/summary.json", "terraform/qwen4-moe/terraform.tfvars.example", "config.env.example"):
        (ok if must in files else bad)(f"public list contains {must}")
    for never in ("terraform/qwen4-moe/terraform.tfvars", "local/env.sh", "local/deny.txt", "docs/HANDOFF.md"):
        (ok if never not in files else bad)(f"public list does NOT contain {never}")
    (ok if not any(f.endswith((".tfstate", ".tfplan", ".safetensors", ".jsonl", ".log", ".tgz")) or "tfstate" in f for f in files) else bad)(
        "no state, plan, weight, jsonl, log or archive files in the public list")


def main():
    a = set(sys.argv[1:])
    files = public_files()
    if "--list" in a:
        print("\n".join(files))
        print(f"\n{len(files)} files")
        return 0
    check_config()
    if "--config" not in a:
        check_syntax(files)
        scan(files)
        print(f"\n{len(files)} files in the public list")
    for n in notes:
        print("note:", n)
    print("\nRESULT:", "PASS" if not fails else f"FAIL ({len(fails)})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
