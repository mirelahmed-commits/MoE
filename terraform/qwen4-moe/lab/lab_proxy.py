#!/usr/bin/env python3
"""Front end for the Qwen4 lab worker. Never exposed publicly (127.0.0.1 by default; see LAB_PROXY_BIND).

GET  /                 prompt page (lab_ui.html)
GET  /healthz          200 when vLLM answers /health
*    /v1/...           streamed pass-through to vLLM on 127.0.0.1:8000 (+ one JSONL line per request in requests.jsonl)
GET  /lab/metrics      expert-cache plugin snapshot (cache_metrics.json) + live GPU memory from nvidia-smi
GET  /lab/gpu          nvidia-smi memory/utilisation right now
GET  /lab/router_trace routed ids + mixing weights captured by the plugin (only while tracing is ON)
POST /lab/control      {"cmd": "reset_cache"|"reset_counters"|"preload"|"origin"|"trace"|"snapshot"|"ping", ...}
                       -> forwarded to the plugin through a file; waits for its acknowledgement
POST /lab/phase        {"name": "...", "event": "start"|"end", "meta": {...}} -> appended to phases.jsonl together
                       with a metrics snapshot, so every phase boundary has a server-side timestamp and counters

Per-request attribution headers (sent by JMeter / the stream probe, logged, never forwarded to vLLM):
  X-Lab-Phase  X-Lab-Domain  X-Lab-Prompt-Id  X-Lab-Run
Every proxied request is also logged to stderr (journald: journalctl -u lab-proxy -f).
"""
import http.client
import importlib
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

VLLM = ("127.0.0.1", 8000)
TRACE_DIR = "/opt/lab/trace"
PAGE = open("/opt/lab/lab_ui.html", "rb").read()
REQ_LOG = open(f"{TRACE_DIR}/requests.jsonl", "a", buffering=1)
PHASE_LOG = open(f"{TRACE_DIR}/phases.jsonl", "a", buffering=1)
LOG_LOCK = threading.Lock()
CTRL_LOCK = threading.Lock()


def log(msg):
    print(f"[lab-proxy {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def gpu_now():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
            timeout=5).decode().strip().split(",")
        return {"memory_used_mib": float(out[0]), "memory_total_mib": float(out[1]), "util_gpu_pct": float(out[2]),
                "power_w": float(out[3])}
    except Exception as e:                                                       # noqa: BLE001
        return {"error": str(e)}


def read_metrics():
    path = f"{TRACE_DIR}/cache_metrics.json"
    if os.path.exists(path):
        try:
            return json.load(open(path))
        except ValueError:
            return {"note": "metrics file mid-write"}
    return {"mode": "resident", "note": "no expert-cache plugin loaded in this mode"}


def usage_from(body_tail):
    """prompt/completion token counts from a non-streaming JSON body (or the final SSE usage chunk)."""
    try:
        txt = body_tail.decode("utf-8", "replace")
        i = txt.rfind('"usage"')
        if i < 0:
            return None, None
        seg = txt[i:i + 300]
        pt = seg.split('"prompt_tokens"')[1].split(":")[1].split(",")[0].strip().rstrip("}")
        ct = seg.split('"completion_tokens"')[1].split(":")[1].split(",")[0].strip().rstrip("}")
        return int(pt), int(ct)
    except Exception:                                                            # noqa: BLE001
        return None, None


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="text/plain"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    # ---------------------------------------------------------------- pass-through + per-request log
    def _proxy(self):
        body = self._body() or None
        t_start = time.time()
        if body:
            log(f"{self.command} {self.path} request: {body[:300].decode('utf-8', 'replace')}")
        tag = {k: self.headers.get(h) for k, h in (("phase", "X-Lab-Phase"), ("domain", "X-Lab-Domain"),
                                                    ("prompt_id", "X-Lab-Prompt-Id"), ("run", "X-Lab-Run"))}
        try:
            c = http.client.HTTPConnection(*VLLM, timeout=900)
            c.request(self.command, self.path, body=body,
                      headers={"Content-Type": self.headers.get("Content-Type", "application/json")})
            r = c.getresponse()
        except Exception as e:                                                   # noqa: BLE001
            self._send(502, f"vLLM not reachable: {e}".encode())
            return
        self.send_response(r.status)
        self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        tail, total, t_first = b"", 0, None
        while True:
            chunk = r.read1(4096) if hasattr(r, "read1") else r.read(4096)
            if not chunk:
                break
            if t_first is None:
                t_first = time.time()
            total += len(chunk)
            tail = (tail + chunk)[-4096:]
            self.wfile.write(chunk)
            self.wfile.flush()
        self.close_connection = True
        t_end = time.time()
        pt, ct = usage_from(tail) if self.path.startswith("/v1/") else (None, None)
        if self.command == "POST" and self.path.startswith("/v1/"):
            rec = {"t_start": t_start, "t_first_byte": t_first, "t_end": t_end, "status": r.status, "path": self.path,
                   "bytes": total, "prompt_tokens": pt, "completion_tokens": ct, **tag}
            with LOG_LOCK:
                REQ_LOG.write(json.dumps(rec) + "\n")
        log(f"{self.command} {self.path} -> {r.status} {t_end - t_start:.2f}s {tag['phase'] or ''} {tag['domain'] or ''}")

    # ---------------------------------------------------------------- lab endpoints
    def _router_trace(self):
        """Routed ids + mixing weights from the plugin (exists only while LAB_TRACE / the `trace` command is on)."""
        path = f"{TRACE_DIR}/router.jsonl"
        if not os.path.exists(path):
            self._send(404, b"router tracing is off or nothing has been traced yet")
            return
        since = int(parse_qs(urlparse(self.path).query).get("since", ["0"])[0])
        head, steps = 0, []
        with open(path) as f:
            for line in f:
                try:
                    j = json.loads(line)
                except ValueError:
                    continue
                head = max(head, j["step"])
                if since >= 0 and j["step"] > since:
                    steps.append(j)
        self._json(200, {"source": "vllm-moe-apply-wrapper", "head": head, "steps": steps[:2000]})

    def _admin(self, method):
        """Benchmark control from the driver (restart / verify / export / shutdown). Off unless LAB_ADMIN=1; logic is in the bundle."""
        if os.environ.get("LAB_ADMIN") != "1":
            self._json(403, {"error": "admin endpoints are disabled (LAB_ADMIN != 1)"})
            return
        if method == "POST" and self.path.split("?")[0] == "/lab/admin/shutdown":      # must work even if the bundle never arrived
            try:
                delay = max(5, min(600, int(json.loads(self._body() or b"{}").get("delay_s", 30))))
            except (ValueError, TypeError):
                delay = 30
            try:
                subprocess.run(["systemd-run", "--unit=lab-admin-poweroff", "--collect", f"--on-active={delay}s", "/usr/sbin/poweroff"], capture_output=True, timeout=30, check=True)
            except (OSError, subprocess.SubprocessError) as e:
                log(f"ADMIN shutdown FAILED: {e}")
                self._json(500, {"ok": False, "error": f"could not schedule poweroff: {e}"})
                return
            log(f"ADMIN shutdown scheduled in {delay}s")
            self._json(200, {"ok": True, "poweroff_in_s": delay})
            return
        try:
            if "/opt/lab/plugin/ops" not in sys.path:
                sys.path.insert(0, "/opt/lab/plugin/ops")
            importlib.invalidate_caches()        # a failed import is cached per directory: without this a bundle extracted AFTER the first poll is never seen
            import lab_admin
            code, body = lab_admin.handle(method, self.path, self._body() if method == "POST" else b"")
        except ImportError as e:
            code, body = 503, {"error": f"lab_admin not available (bundle not staged?): {e}"}
        except Exception as e:                                                   # noqa: BLE001
            code, body = 500, {"error": f"{type(e).__name__}: {e}"}
        log(f"ADMIN {method} {self.path} -> {code}")
        self._json(code, body)

    def _metrics(self):
        m = read_metrics()
        m["gpu_nvidia_smi"] = gpu_now()
        m["proxy_ts"] = time.time()
        self._json(200, m)

    def _control(self):
        try:
            cmd = json.loads(self._body() or b"{}")
        except ValueError:
            self._json(400, {"error": "body must be JSON"})
            return
        if not os.path.exists(f"{TRACE_DIR}/cache_metrics.json"):
            self._json(409, {"error": "no expert-cache plugin is running in this mode (resident modes have nothing to control)"})
            return
        timeout = float(cmd.pop("timeout_s", 900))
        with CTRL_LOCK:
            cid = int(time.time() * 1000)
            cmd.update(id=cid, ts=time.time())
            ack_path = f"{TRACE_DIR}/control_ack.json"
            tmp = f"{TRACE_DIR}/control.json.tmp"
            with open(tmp, "w") as f:
                json.dump(cmd, f)
            os.replace(tmp, f"{TRACE_DIR}/control.json")
            t0 = time.time()
            while time.time() - t0 < timeout:
                try:
                    ack = json.load(open(ack_path))
                    if ack.get("id") == cid:
                        self._json(200 if ack.get("ok") else 500, ack)
                        return
                except (FileNotFoundError, ValueError):
                    pass
                time.sleep(0.1)
        self._json(504, {"error": f"plugin did not acknowledge command {cid} within {timeout}s"})

    def _phase(self):
        try:
            ph = json.loads(self._body() or b"{}")
        except ValueError:
            self._json(400, {"error": "body must be JSON"})
            return
        rec = {"ts": time.time(), "name": ph.get("name"), "event": ph.get("event"), "meta": ph.get("meta", {}),
               "metrics": read_metrics(), "gpu": gpu_now()}
        with LOG_LOCK:
            PHASE_LOG.write(json.dumps(rec) + "\n")
        log(f"PHASE {rec['event']} {rec['name']}")
        self._json(200, {"ok": True, "ts": rec["ts"]})

    def _touch(self):
        """Record the last request from any NON-loopback client (the driver). The worker's own watchdog powers the box off if this goes stale."""
        if self.client_address[0] not in ("127.0.0.1", "::1"):
            try:
                with open(f"{TRACE_DIR}/last_driver_contact", "w") as f:
                    f.write(str(int(time.time())))
            except OSError:
                pass

    def do_GET(self):
        self._touch()
        if self.path.startswith("/lab/router_trace"):
            self._router_trace()
        elif self.path == "/lab/metrics":
            self._metrics()
        elif self.path == "/lab/gpu":
            self._json(200, gpu_now())
        elif self.path.startswith("/lab/admin/"):
            self._admin("GET")
        elif self.path == "/lab/gpu_csv":
            try:
                self._send(200, open("/opt/lab/trace/gpu.csv", "rb").read(), "text/csv")
            except OSError as e:
                self._send(404, f"no gpu.csv yet: {e}".encode())
        elif self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/healthz":
            try:
                c = http.client.HTTPConnection(*VLLM, timeout=5)
                c.request("GET", "/health")
                self._send(c.getresponse().status, b"vllm health checked")
            except Exception as e:                                               # noqa: BLE001
                self._send(503, f"vllm down: {e}".encode())
        else:
            self._proxy()

    def do_POST(self):
        self._touch()
        if self.path == "/lab/control":
            self._control()
        elif self.path == "/lab/phase":
            self._phase()
        elif self.path.startswith("/lab/admin/"):
            self._admin("POST")
        else:
            self._proxy()


if __name__ == "__main__":
    # 127.0.0.1 unless the optional load driver is enabled; then the private IP, and the security group admits only the driver.
    bind = os.environ.get("LAB_PROXY_BIND", "127.0.0.1")
    log(f"listening on {bind}:8080")
    ThreadingHTTPServer((bind, 8080), H).serve_forever()
