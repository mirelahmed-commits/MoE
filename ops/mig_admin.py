#!/usr/bin/env python3
"""Worker-side MIG + multi-replica control for the MIG packing pilot (imported by lab_admin.py; lives in the checksummed lab bundle).

Nothing here executes caller-supplied shell text: profile names, replica names, device ids and numbers are validated against fixed
patterns and passed as argv elements / environment values.

GET  /lab/admin/mig                     MIG mode (current/pending), GPU UUID, MIG devices (profile, uuid, memory) - via NVML, nvidia-smi fallback
POST /lab/admin/mig  {"action": "enable"|"create"|"destroy"|"disable"|"reboot", "profile": "3g.40gb", "count": 2}
GET  /lab/admin/gpu_mem                 whole-GPU + per-MIG-device memory used/total (MiB) right now
GET  /lab/admin/replicas                every replica container: state, health, KV tokens, memory lines from its vLLM log
POST /lab/admin/replicas {"action": "start", "replicas": [{name, device, mode, kv_mib|kv:"util", gpu_util, gpu_slots, host_mib, max_len, max_seqs}]}
                         {"action": "stop"} | {"action": "save_logs"}
POST /lab/admin/replica_control {"name": "r1", "cmd": "snapshot"|"reset_counters"|"origin", ...}  -> the plugin's file protocol, per replica
GET  /lab/admin/replica_metrics?name=r1 the replica's expert-cache snapshot (cache_metrics.json)
GET  /lab/admin/host_mem_all            /proc/meminfo + RSS of every lab container
GET  /lab/admin/smi_text                full `nvidia-smi -q` text (raw evidence; parsers can be checked against it later)
"""
import ctypes
import http.client
import json
import os
import re
import subprocess
import time

TRACE = "/opt/lab/trace"
REPL = f"{TRACE}/replicas"
START_SCRIPT = "/opt/lab/start_vllm.sh"
PORTS = {"r1": 8001, "r2": 8002, "r3": 8003}
PROFILES = {"7g.80gb": 1, "4g.40gb": 1, "3g.40gb": 2, "2g.20gb": 3, "1g.20gb": 4, "1g.10gb": 7}
MODES = {"resident-eager", "resident", "cached"}
GPU_CLIENT_UNITS = ["lab-gpu-sampler", "nvidia-dcgm", "dcgm", "dcgm-exporter", "nvidia-persistenced"]
_kv_cache = {}


def _run(argv, timeout=120):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr)
    except (OSError, subprocess.SubprocessError) as e:
        return 999, f"{type(e).__name__}: {e}"


# ----------------------------------------------------------------------------- NVML (ctypes; init/shutdown per call so no handle is held)
class _Mem(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def nvml_snapshot():
    """{gpus: [{index, uuid, mig_current, mig_pending, total_mib, used_mib, mig: [{index, uuid, total_mib, used_mib}]}]} or {"error"}."""
    try:
        lib = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError as e:
        return {"error": f"libnvidia-ml not loadable: {e}"}
    if lib.nvmlInit_v2() != 0:
        return {"error": "nvmlInit failed"}
    out = {"gpus": []}
    try:
        n = ctypes.c_uint()
        lib.nvmlDeviceGetCount_v2(ctypes.byref(n))
        for i in range(n.value):
            h = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(i), ctypes.byref(h)) != 0:
                continue
            g = {"index": i}
            buf = ctypes.create_string_buffer(96)
            if lib.nvmlDeviceGetUUID(h, buf, ctypes.c_uint(96)) == 0:
                g["uuid"] = buf.value.decode()
            cur, pend = ctypes.c_uint(), ctypes.c_uint()
            if lib.nvmlDeviceGetMigMode(h, ctypes.byref(cur), ctypes.byref(pend)) == 0:
                g["mig_current"], g["mig_pending"] = int(cur.value), int(pend.value)
            m = _Mem()
            if lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(m)) == 0:
                g["total_mib"], g["used_mib"] = round(m.total / 2**20), round(m.used / 2**20)
            g["mig"] = []
            if g.get("mig_current") == 1:
                mx = ctypes.c_uint()
                if lib.nvmlDeviceGetMaxMigDeviceCount(h, ctypes.byref(mx)) == 0:
                    for j in range(mx.value):
                        mh = ctypes.c_void_p()
                        if lib.nvmlDeviceGetMigDeviceHandleByIndex(h, ctypes.c_uint(j), ctypes.byref(mh)) != 0:
                            continue
                        d = {"index": j}
                        b2 = ctypes.create_string_buffer(96)
                        if lib.nvmlDeviceGetUUID(mh, b2, ctypes.c_uint(96)) == 0:
                            d["uuid"] = b2.value.decode()
                        mm = _Mem()
                        if lib.nvmlDeviceGetMemoryInfo(mh, ctypes.byref(mm)) == 0:
                            d["total_mib"], d["used_mib"] = round(mm.total / 2**20), round(mm.used / 2**20)
                        g["mig"].append(d)
            out["gpus"].append(g)
    finally:
        lib.nvmlShutdown()
    return out


# ----------------------------------------------------------------------------- nvidia-smi parsing (fallback + MIG profile names)
_L_GPU = re.compile(r"^GPU (\d+): (.+?) \(UUID: (GPU-[0-9a-fA-F-]+)\)")
_L_MIG = re.compile(r"^\s+MIG (\S+)\s+Device\s+(\d+): \(UUID: (MIG-[0-9a-fA-F-]+)\)")


def parse_smi_L(text):
    """`nvidia-smi -L` -> [{index, name, uuid, mig: [{profile, index, uuid}]}]."""
    gpus = []
    for line in text.splitlines():
        m = _L_GPU.match(line)
        if m:
            gpus.append({"index": int(m.group(1)), "name": m.group(2), "uuid": m.group(3), "mig": []})
            continue
        m = _L_MIG.match(line)
        if m and gpus:
            gpus[-1]["mig"].append({"profile": m.group(1), "index": int(m.group(2)), "uuid": m.group(3)})
    return gpus


def parse_smi_q_memory(text):
    """`nvidia-smi -q` -> {"gpu": {total,used}, "mig": [{index, total, used}]} from the 'FB Memory Usage' blocks (MiB). The first block is the
    GPU's; blocks inside 'MIG Devices' belong to the MIG device whose 'Index' precedes them."""
    out, mig, cur_idx, in_mig = {"gpu": {}, "mig": []}, None, None, False
    lines = text.splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        if s == "MIG Devices":
            in_mig = True
        if in_mig and s.startswith("Index") and ":" in s:
            try:
                cur_idx = int(s.split(":", 1)[1].strip())
            except ValueError:
                cur_idx = None
        if s == "FB Memory Usage":
            blk = {}
            for nxt in lines[i + 1:i + 6]:
                k, _, v = nxt.strip().partition(":")
                mm = re.match(r"\s*(\d+)\s*MiB", v)
                if mm and k.strip() in ("Total", "Used", "Free", "Reserved"):
                    blk[k.strip().lower()] = int(mm.group(1))
            if in_mig and cur_idx is not None:
                mig = {"index": cur_idx, **blk}
                out["mig"].append(mig)
            elif not out["gpu"]:
                out["gpu"] = blk
    return out


def mig_state():
    rc, txt = _run(["nvidia-smi", "-L"], 30)
    q_rc, q = _run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,mig.mode.current,mig.mode.pending", "--format=csv,noheader"], 30)
    nv = nvml_snapshot()
    st = {"ts": time.time(), "smi_L": parse_smi_L(txt) if rc == 0 else [], "smi_L_rc": rc, "query": q.strip()[:400], "nvml": nv}
    st["mig_current"] = "Enabled" in q.split("\n")[0] if q_rc == 0 else None
    fields = [f.strip() for f in q.split("\n")[0].split(",")] if q_rc == 0 else []
    if len(fields) >= 6:
        st["mig_current"], st["mig_pending"] = fields[4], fields[5]
    devs = []
    for g in st["smi_L"]:
        nvmig = {d.get("uuid"): d for gg in nv.get("gpus", []) for d in gg.get("mig", [])}
        for d in g["mig"]:
            devs.append({**d, "total_mib": (nvmig.get(d["uuid"]) or {}).get("total_mib")})
    st["mig_devices"] = devs
    return st


def gpu_mem():
    nv = nvml_snapshot()
    if "gpus" in nv and nv["gpus"]:
        g = nv["gpus"][0]
        return {"ts": time.time(), "source": "nvml", "memory_used_mib": g.get("used_mib"), "memory_total_mib": g.get("total_mib"),
                "mig": [{"uuid": d.get("uuid"), "used_mib": d.get("used_mib"), "total_mib": d.get("total_mib")} for d in g.get("mig", [])]}
    rc, q = _run(["nvidia-smi", "-q"], 30)
    p = parse_smi_q_memory(q) if rc == 0 else {"gpu": {}, "mig": []}
    return {"ts": time.time(), "source": "nvidia-smi -q", "nvml_error": nv.get("error"), "memory_used_mib": p["gpu"].get("used"),
            "memory_total_mib": p["gpu"].get("total"), "mig": [{"index": d["index"], "used_mib": d.get("used"), "total_mib": d.get("total")} for d in p["mig"]]}


# ----------------------------------------------------------------------------- MIG configuration
def _containers():
    rc, out = _run(["docker", "ps", "-a", "--format", "{{.Names}}"], 30)
    return [n for n in out.split() if n == "qwen4" or n.startswith("lab-r")] if rc == 0 else []


def stop_gpu_clients():
    """Remove every lab vLLM container and stop host services that keep a GPU handle open (MIG mode changes need an idle GPU)."""
    log = []
    for n in _containers():
        save_logs(n)
        log.append(("docker rm -f " + n, _run(["docker", "rm", "-f", n], 120)[0]))
    for u in GPU_CLIENT_UNITS:
        rc, _ = _run(["systemctl", "stop", u], 60)
        log.append((f"systemctl stop {u}", rc))
    apps = ""
    for _ in range(30):
        rc, apps = _run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], 30)
        if rc == 0 and not apps.strip():
            break
        time.sleep(2)
    return {"steps": log, "compute_apps_left": apps.strip()[:300]}


def restart_sampler():
    return _run(["systemctl", "start", "lab-gpu-sampler"], 60)[0]


def _mode_pair():
    rc, q = _run(["nvidia-smi", "-i", "0", "--query-gpu=mig.mode.current,mig.mode.pending", "--format=csv,noheader"], 30)
    f = [x.strip() for x in q.strip().split(",")] if rc == 0 else []
    return (f[0], f[1]) if len(f) == 2 else (None, None)


def set_mig(on):
    stop = stop_gpu_clients()
    want = "Enabled" if on else "Disabled"
    steps = [("nvidia-smi -mig", *_run(["nvidia-smi", "-i", "0", "-mig", "1" if on else "0"], 300))]
    cur, pend = _mode_pair()
    if cur != want:
        steps.append(("nvidia-smi -r (GPU reset)", *_run(["nvidia-smi", "-i", "0", "-r"], 300)))
        cur, pend = _mode_pair()
    ok = cur == want
    return {"ok": ok, "current": cur, "pending": pend, "needs_reboot": (not ok and pend == want), "stop": stop,
            "steps": [(a, rc, out[-600:]) for a, rc, out in steps]}


def create_instances(profile, count):
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {sorted(PROFILES)}")
    count = int(count)
    if not 1 <= count <= PROFILES[profile]:
        raise ValueError(f"{profile}: at most {PROFILES[profile]} instances fit on one H100 80GB")
    destroy = [_run(["nvidia-smi", "mig", "-dci"], 120)[0], _run(["nvidia-smi", "mig", "-dgi"], 120)[0]]
    rc, out = _run(["nvidia-smi", "mig", "-cgi", ",".join([profile] * count), "-C"], 300)
    st = mig_state()
    made = [d for d in st["mig_devices"] if d["profile"] == profile]
    return {"ok": rc == 0 and len(made) == count, "rc": rc, "output": out[-1200:], "destroy_rc": destroy, "devices": made, "state": st}


def destroy_instances():
    return {"dci": _run(["nvidia-smi", "mig", "-dci"], 120), "dgi": _run(["nvidia-smi", "mig", "-dgi"], 120)}


def arm_reboot_guard():
    """Before a reboot: the transient expiry timers and the watchdog do not survive it. Install an ENABLED unit that re-arms them from the
    ABSOLUTE deadline written at first boot (powers off at once if it has passed)."""
    status = open("/var/log/lab-status").read() if os.path.exists("/var/log/lab-status") else ""
    m = re.search(r"auto-terminate at (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)", status)
    if not m:
        raise ValueError("cannot find the first-boot deadline in /var/log/lab-status: refusing to reboot without it")
    rc, epoch = _run(["date", "-u", "-d", m.group(1), "+%s"], 10)
    deadline = int(epoch.strip())
    open("/opt/lab/deadline_epoch", "w").write(str(deadline))
    script = """#!/bin/bash
D=$(cat /opt/lab/deadline_epoch); NOW=$(date +%s); LEFT=$((D-NOW))
echo "$(date -u +%FT%TZ) reboot guard: $LEFT s left to the first-boot deadline" >> /var/log/lab-status
if [ $LEFT -le 60 ]; then /usr/sbin/poweroff; exit 0; fi
shutdown -P +$((LEFT/60)) "lab deadline (re-armed after reboot)" || true
systemd-run --unit=lab-expiry2 --on-active=${LEFT}s /usr/sbin/poweroff || true
systemd-run --unit=lab-watchdog2 /opt/lab/watchdog.sh || true
"""
    open("/opt/lab/reboot_guard.sh", "w").write(script)
    os.chmod("/opt/lab/reboot_guard.sh", 0o755)
    open("/etc/systemd/system/lab-reboot-guard.service", "w").write(
        "[Unit]\nDescription=re-arm lab deadline after reboot\nAfter=network-online.target\n[Service]\nType=oneshot\n"
        "ExecStart=/opt/lab/reboot_guard.sh\n[Install]\nWantedBy=multi-user.target\n")
    _run(["systemctl", "daemon-reload"], 30)
    rc2, out2 = _run(["systemctl", "enable", "lab-reboot-guard"], 30)
    return {"deadline_epoch": deadline, "left_s": deadline - int(time.time()), "enabled_rc": rc2}


def mig_post(body):
    act = body.get("action")
    if act == "enable":
        return 200, set_mig(True)
    if act == "disable":
        return 200, set_mig(False)
    if act == "create":
        return 200, create_instances(str(body.get("profile")), body.get("count", 2))
    if act == "destroy":
        return 200, destroy_instances()
    if act == "reboot":
        g = arm_reboot_guard()
        if g["left_s"] < 900:
            return 409, {"ok": False, "error": "less than 15 min to the deadline: not rebooting", **g}
        subprocess.Popen(["systemd-run", "--unit=lab-mig-reboot", "--collect", "--on-active=5s", "/usr/bin/systemctl", "reboot"])
        return 200, {"ok": True, "rebooting_in_s": 5, **g}
    raise ValueError("action must be enable, disable, create, destroy or reboot")


# ----------------------------------------------------------------------------- replicas
def _baked():
    """Values Terraform rendered into the worker's start script (image digest, model, revision, S3 shard location)."""
    t = open(START_SCRIPT).read()

    def grab(rx):
        m = re.search(rx, t)
        if not m:
            raise ValueError(f"start script lacks {rx}")
        return m.group(1)
    return {"image": grab(r"\nIMAGE=(\S+)"), "model": grab(r"\$IMAGE (\S+) \\"), "revision": grab(r"--revision (\S+)"),
            "bucket": grab(r"LAB_S3_BUCKET=(\S+)"), "prefix": grab(r"LAB_S3_PREFIX=(\S+)"), "version": grab(r"LAB_S3_VERSION=(\S+)"),
            "region": grab(r"LAB_S3_REGION=(\S+)")}


_NAME = re.compile(r"^r[1-3]$")
_DEV = re.compile(r"^(all|MIG-[0-9a-fA-F-]{20,60}|GPU-[0-9a-fA-F-]{20,60})$")


def _num(spec, key, lo, hi, kind):
    v = spec.get(key)
    if v is None or v == "":
        return None
    v = kind(v)
    if not lo <= v <= hi:
        raise ValueError(f"{key}={v} outside [{lo}, {hi}]")
    return v


def replica_argv(spec, baked):
    name, dev, mode = str(spec.get("name")), str(spec.get("device")), spec.get("mode")
    if not _NAME.match(name):
        raise ValueError("replica name must be r1, r2 or r3")
    if not _DEV.match(dev):
        raise ValueError("device must be 'all', a GPU- or a MIG- UUID")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    port = PORTS[name]
    max_len = _num(spec, "max_len", 1024, 65536, int) or 36864
    max_seqs = _num(spec, "max_seqs", 1, 256, int) or 128
    gpu_util = _num(spec, "gpu_util", 0.5, 0.97, float) or 0.90
    kv = None if spec.get("kv") == "util" else _num(spec, "kv_mib", 256, 70 * 1024, int)
    d = f"{REPL}/{name}"
    env = ["-e", "VLLM_LOGGING_LEVEL=INFO", "-e", "HF_HUB_ENABLE_HF_TRANSFER=0", "-e", "VLLM_USE_RUST_FRONTEND=1"]
    mounts = ["-v", "/opt/hf:/root/.cache/huggingface", "-v", f"{d}:/opt/lab/trace"]
    image, extra = baked["image"], ["--enforce-eager"] if mode in ("resident-eager", "cached") else []
    if mode == "cached":
        slots = _num(spec, "gpu_slots", 1, 256, int)
        host = _num(spec, "host_mib", 0, 120000, int)
        if slots is None or host is None:
            raise ValueError("cached replicas need gpu_slots and host_mib")
        image = "qwen4-offload"
        mounts += ["-v", "/opt/lab/plugin:/opt/lab/plugin:ro"]
        for k, v in (("PYTHONPATH", "/opt/lab/plugin"), ("VLLM_PLUGINS", "lab_expertcache"), ("LAB_OFFLOAD_MODE", "cached"), ("LAB_OFFLOAD_LAYERS", "all"),
                     ("LAB_GPU_SLOTS", slots), ("LAB_HOST_MIB", host), ("LAB_HOST_POLICY", "authoritative"), ("LAB_MAX_NUM_SEQS", max_seqs),
                     ("LAB_S3_BUCKET", baked["bucket"]), ("LAB_S3_PREFIX", baked["prefix"]), ("LAB_S3_VERSION", baked["version"]),
                     ("LAB_S3_REGION", baked["region"]), ("LAB_EXPECT_REVISION", baked["revision"]), ("LAB_SELFTEST", spec.get("selftest", "warn"))):
            env += ["-e", f"{k}={v}"]
    gpus = ["--gpus", "all"] if dev == "all" else ["--gpus", f"device={dev}"]
    kvflag = ["--kv-cache-memory-bytes", str(kv * 1048576)] if kv else []
    argv = (["docker", "run", "-d", "--name", f"lab-{name}", *gpus, "--network", "host", "--ipc=host", *mounts, *env, image, baked["model"],
             "--revision", baked["revision"], "--served-model-name", "qwen4-int4", "--language-model-only", "--host", "0.0.0.0", "--port", str(port),
             "--max-model-len", str(max_len), "--max-num-seqs", str(max_seqs), "--gpu-memory-utilization", str(gpu_util), *kvflag,
             "--no-enable-prefix-caching", "--enable-log-requests", *extra])
    cfg = {"name": name, "port": port, "device": dev, "mode": mode, "kv": "util" if kv is None else "fixed", "kv_mib": kv, "gpu_util": gpu_util,
           "max_len": max_len, "max_seqs": max_seqs, "gpu_slots": spec.get("gpu_slots"), "host_mib": spec.get("host_mib"),
           "host_policy": "authoritative" if mode == "cached" else None, "image": image, "base_image": baked["image"], "model": baked["model"],
           "revision": baked["revision"], "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    return argv, cfg, d


def start_replicas(specs):
    if not specs or len(specs) > 3:
        raise ValueError("give 1 to 3 replica specs")
    baked = _baked()
    plans = [replica_argv(s, baked) for s in specs]
    if len({c["name"] for _, c, _ in plans}) != len(plans):
        raise ValueError("replica names must be distinct")
    if any(c["mode"] == "cached" for _, c, _ in plans):
        rc, _ = _run(["docker", "image", "inspect", "qwen4-offload"], 30)
        if rc != 0:
            raise ValueError("qwen4-offload image missing (bundle not staged or build failed)")
    for n in _containers():
        save_logs(n)
        _run(["docker", "rm", "-f", n], 120)
    res = []
    for argv, cfg, d in plans:
        os.makedirs(d, exist_ok=True)
        for f in ("cache_metrics.json", "cache_events.jsonl", "control.json", "control_ack.json", "router.jsonl", "vllm.log"):
            try:
                os.remove(f"{d}/{f}")
            except OSError:
                pass
        json.dump(cfg, open(f"{d}/config.json", "w"), indent=1)
        rc, out = _run(argv, 120)
        res.append({"name": cfg["name"], "rc": rc, "output": out.strip()[-500:], "config": cfg})
    return {"ok": all(r["rc"] == 0 for r in res), "replicas": res}


def _health(port):
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        c.request("GET", "/health")
        return c.getresponse().status == 200
    except Exception:                                                            # noqa: BLE001
        return False


def _inspect(cname):
    rc, out = _run(["docker", "inspect", "-f", "{{.State.Status}}|{{.State.StartedAt}}|{{.State.ExitCode}}|{{.State.OOMKilled}}", cname], 20)
    if rc != 0:
        return {"state": "absent"}
    s = out.strip().split("|")
    return {"state": s[0], "started_at": s[1], "exit_code": int(s[2]) if s[2].lstrip("-").isdigit() else None, "oom_killed": s[3] == "true"}


_LOG_PATTERNS = {"kv_tokens": r"GPU KV cache size: ([\d,]+) tokens", "max_concurrency": r"Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x",
                 "model_load_gib": r"Model loading took ([\d.]+) ?GiB", "kv_mem_gib": r"Available KV cache memory: ([\d.]+) ?GiB",
                 "cuda_oom": r"(CUDA out of memory|torch\.OutOfMemoryError|OutOfMemoryError)", "fatal": r"(Traceback \(most recent call last\)|RuntimeError: .{0,160}|ValueError: .{0,160})",
                 "lab_fatal": r"(lab-expertcache.{0,40}(FATAL|parity failed|refus).{0,160})"}


def log_facts(cname, started_at):
    key = (cname, started_at)
    if key in _kv_cache:
        return _kv_cache[key]
    rc, txt = _run(["docker", "logs", cname], 60)
    f = {}
    for k, rx in _LOG_PATTERNS.items():
        m = re.findall(rx, txt)
        if m:
            v = m[-1] if not isinstance(m[-1], tuple) else m[-1][0]
            f[k] = v.replace(",", "") if k in ("kv_tokens",) else v
    if "kv_tokens" in f:
        f["kv_tokens"] = int(f["kv_tokens"])
        _kv_cache[key] = f
    return f


def replicas_status():
    out = {"ts": time.time(), "replicas": {}}
    for name, port in PORTS.items():
        c = _inspect(f"lab-{name}")
        if c["state"] == "absent":
            continue
        cfg = None
        try:
            cfg = json.load(open(f"{REPL}/{name}/config.json"))
        except (OSError, ValueError):
            pass
        healthy = c["state"] == "running" and _health(port)
        out["replicas"][name] = {"container": c, "healthy": healthy, "port": port, "config": cfg,
                                 "log": log_facts(f"lab-{name}", c.get("started_at")) if c["state"] != "absent" else {}}
    return out


def save_logs(cname):
    m = re.match(r"^lab-(r[1-3])$", cname)
    dest = f"{REPL}/{m.group(1)}" if m else TRACE
    os.makedirs(dest, exist_ok=True)
    rc, txt = _run(["docker", "logs", cname], 120)
    tag = time.strftime("%H%M%S")
    with open(f"{dest}/vllm_{tag}.log" if m else f"{dest}/vllm_boot_{tag}.log", "w") as f:
        f.write(txt)
    return rc


def replicas_post(body):
    act = body.get("action")
    if act == "start":
        return 200, start_replicas(body.get("replicas") or [])
    if act in ("stop", "save_logs"):
        names = _containers()
        for n in names:
            save_logs(n)
            if act == "stop":
                _run(["docker", "rm", "-f", n], 120)
        return 200, {"ok": True, "containers": names, "action": act}
    raise ValueError("action must be start, stop or save_logs")


def replica_control(body):
    name = str(body.get("name"))
    if not _NAME.match(name):
        raise ValueError("name must be r1, r2 or r3")
    d = f"{REPL}/{name}"
    if not os.path.exists(f"{d}/cache_metrics.json"):
        return 409, {"error": f"replica {name} has no expert-cache plugin (resident mode?)"}
    cmd = {k: v for k, v in body.items() if k not in ("name", "timeout_s")}
    if cmd.get("cmd") not in ("snapshot", "reset_counters", "origin", "ping"):
        raise ValueError("cmd must be snapshot, reset_counters, origin or ping")
    timeout = float(body.get("timeout_s", 300))
    cid = int(time.time() * 1000)
    cmd.update(id=cid, ts=time.time())
    with open(f"{d}/control.json.tmp", "w") as f:
        json.dump(cmd, f)
    os.replace(f"{d}/control.json.tmp", f"{d}/control.json")
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            ack = json.load(open(f"{d}/control_ack.json"))
            if ack.get("id") == cid:
                return (200 if ack.get("ok") else 500), ack
        except (FileNotFoundError, ValueError):
            pass
        time.sleep(0.1)
    return 504, {"error": f"replica {name} did not acknowledge {cmd.get('cmd')} within {timeout}s"}


def replica_metrics(name):
    if not _NAME.match(name or ""):
        raise ValueError("name must be r1, r2 or r3")
    try:
        return 200, json.load(open(f"{REPL}/{name}/cache_metrics.json"))
    except FileNotFoundError:
        return 200, {"mode": "resident", "note": "no expert-cache plugin in this replica"}
    except ValueError:
        return 200, {"note": "metrics file mid-write"}


def _mib(s):
    m = re.match(r"([0-9.]+)\s*([KMGT]?i?B)", s.strip())
    if not m:
        return None
    return float(m.group(1)) * {"B": 1 / 1048576, "KiB": 1 / 1024, "MiB": 1, "GiB": 1024, "TiB": 1048576, "kB": 1 / 1024, "MB": 1, "GB": 1024}.get(m.group(2), 1)


def host_mem_all():
    mem = {}
    for line in open("/proc/meminfo"):
        k, _, v = line.partition(":")
        if k in ("MemTotal", "MemAvailable", "MemFree", "Cached", "Mlocked", "Unevictable", "Shmem"):
            mem[k + "_kib"] = int(v.split()[0])
    rc, out = _run(["docker", "stats", "--no-stream", "--format", "{{.Name}}|{{.MemUsage}}"], 30)
    cont = {}
    for line in out.splitlines() if rc == 0 else []:
        n, _, u = line.partition("|")
        if n == "qwen4" or n.startswith("lab-r"):
            cont[n] = _mib(u.split("/")[0])
    mem["containers_rss_mib"] = cont
    mem["ts"] = time.time()
    return mem


def smi_text():
    rc, q = _run(["nvidia-smi", "-q"], 60)
    rc2, t = _run(["nvidia-smi"], 30)
    return {"ts": time.time(), "rc": rc, "q": q[-60000:], "table": t[-8000:]}


def handle(method, route, query, body):
    """-> (status, json) or None if the route is not ours."""
    if method == "GET":
        if route == "/lab/admin/mig":
            return 200, mig_state()
        if route == "/lab/admin/gpu_mem":
            return 200, gpu_mem()
        if route == "/lab/admin/replicas":
            return 200, replicas_status()
        if route == "/lab/admin/replica_metrics":
            return replica_metrics((query.get("name") or [""])[0])
        if route == "/lab/admin/host_mem_all":
            return 200, host_mem_all()
        if route == "/lab/admin/smi_text":
            return 200, smi_text()
        return None
    if route == "/lab/admin/mig":
        return mig_post(body)
    if route == "/lab/admin/replicas":
        return replicas_post(body)
    if route == "/lab/admin/replica_control":
        return replica_control(body)
    if route == "/lab/admin/sampler":
        return 200, {"rc": restart_sampler()}
    return None
