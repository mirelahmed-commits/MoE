#!/usr/bin/env python3
"""Worker-side admin actions for the UNATTENDED benchmark (imported by lab_proxy.py; lives in the checksummed lab bundle).

Why: the driver has no SSM shell on the worker, so it needs a narrow, validated way to switch vLLM modes, run the GO/NO-GO check,
export evidence and power the worker off. Enabled only when the proxy runs with LAB_ADMIN=1 (Terraform sets it when the driver exists);
the worker security group admits TCP 8080 from the driver security group only. Nothing here executes caller-supplied shell text:
every parameter is validated and passed as an argv element or an environment value.

    GET  /lab/admin/vllm_metrics  KV usage, running/waiting requests, preemptions, token counters, scraped from vLLM's /metrics (names matched by pattern)
    GET  /lab/admin/host_mem      MemAvailable etc. + the vLLM container's memory (pinned host expert mirror)
    GET  /lab/admin/status    mode, config of the running server, container state, health, KV-cache tokens reported by vLLM
    POST /lab/admin/restart   {"mode","kv_mib"|"kv":"util","gpu_util","max_seqs","gpu_slots","host_mib","layers","max_len"}
    POST /lab/admin/verify    {"mode":"cached"|"s3direct"}  -> runs ops/verify_offload.py, returns GO / NO-GO + output
    POST /lab/admin/export    {"run":"<run id>/<arm id>"}   -> /opt/lab/export_evidence.sh (uploads to results/<run>/worker/)
    POST /lab/admin/shutdown  {"delay_s":30}                -> poweroff (shutdown behaviour = terminate)
"""
import http.client
import json
import os
import re
import subprocess
import time
import urllib.parse

TRACE = "/opt/lab/trace"
MODES = {"resident", "resident-eager", "s3direct", "cached"}
_kv_cache = {}


def _read(path, default=None):
    try:
        return open(path).read().strip()
    except OSError:
        return default


def _num(d, key, lo, hi, kind=float):
    if key not in d or d[key] is None:
        return None
    v = kind(d[key])
    if not (lo <= v <= hi):
        raise ValueError(f"{key}={v} outside [{lo}, {hi}]")
    return v


def _healthy():
    try:
        c = http.client.HTTPConnection("127.0.0.1", 8000, timeout=3)
        c.request("GET", "/health")
        return c.getresponse().status == 200
    except Exception:                                                             # noqa: BLE001
        return False


def _container():
    try:
        out = subprocess.check_output(["docker", "inspect", "-f", "{{.State.Status}}|{{.State.StartedAt}}|{{.State.ExitCode}}", "qwen4"],
                                      timeout=10, stderr=subprocess.DEVNULL).decode().strip().split("|")
        return {"state": out[0], "started_at": out[1], "exit_code": int(out[2])}
    except Exception:                                                             # noqa: BLE001
        return {"state": "absent", "started_at": None, "exit_code": None}


def _kv_tokens(started_at):
    """'GPU KV cache size: N tokens' from the vLLM log of THIS container (cached per container start)."""
    if started_at in _kv_cache:
        return _kv_cache[started_at]
    try:
        txt = subprocess.run(["docker", "logs", "qwen4"], capture_output=True, text=True, timeout=60)
        m = re.findall(r"GPU KV cache size: ([\d,]+) tokens", txt.stdout + txt.stderr)
        val = int(m[-1].replace(",", "")) if m else None
    except Exception:                                                             # noqa: BLE001
        val = None
    if val is not None:
        _kv_cache[started_at] = val
    return val


_METRIC_KEEP = re.compile(r"^vllm:[a-z_]*(kv_cache|cache_usage|preempt|num_requests|queue|prompt_tokens|generation_tokens|prefix_cache|"
                          r"time_to_first|inter_token|request_prefill|request_decode|iteration_tokens|recompute)[a-z_]*(_sum|_count|_total)?(\{[^}]*\})?\s")


def vllm_metrics(port=8000):
    """Raw Prometheus samples (no histogram buckets) whose names match; the driver stores them at 1 Hz. Names differ across vLLM versions, so match by pattern."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", "/metrics")
    r = c.getresponse()
    text = r.read().decode("utf-8", "replace")
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or "_bucket" in line or not _METRIC_KEEP.match(line):
            continue
        name, _, val = line.rpartition(" ")
        try:
            out[name] = float(val)
        except ValueError:
            pass
    return {"ts": time.time(), "http": r.status, "samples": out}


def host_mem():
    """Worker RAM: /proc/meminfo plus the vLLM container's memory use (pinned host expert mirror is inside it)."""
    mi = {}
    for line in open("/proc/meminfo"):
        k, _, v = line.partition(":")
        if k in ("MemTotal", "MemAvailable", "MemFree", "Cached", "Unevictable", "Mlocked"):
            mi[k + "_kib"] = int(v.split()[0])
    try:
        raw = subprocess.check_output(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", "qwen4"], timeout=20, stderr=subprocess.DEVNULL).decode().strip()
        used = raw.split("/")[0].strip()
        num = float(re.match(r"[0-9.]+", used).group(0))
        mi["container_rss_mib"] = round(num * {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024, "B": 1 / 1048576}.get(re.sub(r"[0-9.]+", "", used), 1), 1)
    except Exception:                                                             # noqa: BLE001
        mi["container_rss_mib"] = None
    mi["ts"] = time.time()
    return mi


def status():
    c = _container()
    healthy = _healthy()
    cfg = _read(f"{TRACE}/config.json")
    req = _read(f"{TRACE}/restart_request.json")
    return {"ts": time.time(), "mode": _read(f"{TRACE}/mode"), "config": json.loads(cfg) if cfg else None,
            "restart_request": json.loads(req) if req else None, "container": c, "healthy": healthy,
            "kv_tokens": _kv_tokens(c["started_at"]) if healthy and c["started_at"] else None,
            "uptime_s": float(_read("/proc/uptime", "0 0").split()[0])}


def restart(body):
    mode = body.get("mode")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    env = {}
    if body.get("kv") == "util":
        env["KV"] = "util"
    else:
        kv = _num(body, "kv_mib", 256, 44 * 1024, int)
        if kv is not None:
            env["KV_MIB"] = str(kv)
    for key, name, lo, hi, kind in (("gpu_util", "GPU_UTIL", 0.5, 0.97, float), ("max_seqs", "MAX_SEQS", 1, 256, int),
                                    ("gpu_slots", "GPU_SLOTS", 1, 256, int), ("host_mib", "HOST_MIB", 0, 40000, int),
                                    ("max_len", "MAX_LEN", 1024, 65536, int)):
        v = _num(body, key, lo, hi, kind)
        if v is not None:
            env[name] = str(v)
    if body.get("layers") is not None:
        if str(body["layers"]) != "all" and not re.fullmatch(r"[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*", str(body["layers"])):
            raise ValueError("layers must look like 0 or 0,5,10-12, or 'all' (every routed MoE layer: 0-39, enforced by the plugin)")
        env["LAYERS"] = str(body["layers"])
    if body.get("selftest") in ("strict", "warn", "off"):
        env["SELFTEST"] = body["selftest"]
    ts = time.time()
    with open(f"{TRACE}/restart_request.json", "w") as f:
        json.dump({"ts": ts, "mode": mode, "env": env}, f)
    cmd = ["systemd-run", f"--unit=lab-restart-{int(ts * 1000)}", "--collect", "--property=KillMode=process"]
    cmd += [f"--setenv={k}={v}" for k, v in env.items()] + ["/opt/lab/start_vllm.sh", mode]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    return (200 if r.returncode == 0 else 500), {"ok": r.returncode == 0, "request_ts": ts, "mode": mode, "env": env,
                                                 "systemd_run": (r.stdout + r.stderr).strip()[-400:]}


def verify(body):
    mode = body.get("mode")
    if mode not in ("cached", "s3direct"):
        raise ValueError("verify mode must be cached or s3direct")
    r = subprocess.run(["python3", "/opt/lab/plugin/ops/verify_offload.py", mode], capture_output=True, text=True, timeout=900)
    out = (r.stdout + r.stderr)
    return 200, {"ok": r.returncode == 0 and "NO-GO" not in out, "go": r.returncode == 0 and "NO-GO" not in out,
                 "returncode": r.returncode, "output": out[-7000:]}


def export(body):
    run = str(body.get("run", ""))
    if not re.fullmatch(r"[A-Za-z0-9._/-]{1,140}", run) or ".." in run or run.startswith("/"):
        raise ValueError("run must be a short path-like id (letters, digits, . _ - /)")
    r = subprocess.run(["/opt/lab/export_evidence.sh", run], capture_output=True, text=True, timeout=600)
    return (200 if r.returncode == 0 else 500), {"ok": r.returncode == 0, "run": run, "output": (r.stdout + r.stderr)[-1500:]}


def shutdown(body):
    delay = int(_num(body, "delay_s", 5, 600, int) or 30)
    subprocess.run(["systemd-run", "--unit=lab-admin-poweroff", "--collect", f"--on-active={delay}s", "/usr/sbin/poweroff"],
                   capture_output=True, text=True, timeout=30)
    return 200, {"ok": True, "poweroff_in_s": delay}


def handle(method, path, raw_body):
    """-> (http_status, json_body). Raises nothing the proxy must care about except through the returned status."""
    try:
        body = json.loads(raw_body or b"{}") if method == "POST" else {}
        route = path.split("?")[0]
        if method == "GET" and route == "/lab/admin/host_mem":
            return 200, host_mem()
        if method == "GET" and route == "/lab/admin/vllm_metrics":
            q = urllib.parse.parse_qs(path.partition("?")[2])
            port = int((q.get("port") or ["8000"])[0])
            if port not in (8000, 8001, 8002, 8003):
                raise ValueError("port must be 8000-8003")
            return 200, vllm_metrics(port)
        if method == "GET" and route == "/lab/admin/status":
            return 200, status()
        if method == "POST":
            fn = {"/lab/admin/restart": restart, "/lab/admin/verify": verify, "/lab/admin/export": export,
                  "/lab/admin/shutdown": shutdown}.get(route)
            if fn:
                return fn(body)
        import mig_admin                                   # MIG packing pilot routes (same directory, same bundle)
        r = mig_admin.handle(method, route, urllib.parse.parse_qs(path.partition("?")[2]), body)
        if r is not None:
            return r
        return 404, {"error": f"unknown admin route {method} {route}"}
    except (ValueError, TypeError) as e:
        return 400, {"error": str(e)}
    except subprocess.TimeoutExpired as e:
        return 504, {"error": f"timed out: {e}"}
