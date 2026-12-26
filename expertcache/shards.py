"""Export one MoE layer's routed experts from the pinned quantized checkpoint into versioned shards.

One object per expert:  <prefix>/<version>/layer_LLL/expert_EEE.safetensors
Plus a manifest:        <prefix>/<version>/layer_LLL/manifest.json  (ids, tensor formats, byte counts, sha256)

Shard tensors keep the CHECKPOINT's own names/dtypes (compressed-tensors "pack-quantized": int32-packed
4-bit weights + per-group scales + shape), i.e. quantized weights and scales are never dequantized or
re-quantized. Conversion to the kernel's (Marlin) layout happens on the GPU at fetch time.

Reads only the needed tensors from Hugging Face with HTTP range requests (no 35 GB download).

    python -m expertcache.shards export --layer 0 --out ./shard_out          # local dir (dry run / inspect)
    python -m expertcache.shards export --layer 0 --bucket B --profile STAGING  # real upload (staging creds)
    python -m expertcache.shards verify --layer 0 --out ./shard_out          # re-read + checksum everything
"""
import argparse
import json
import re
import sys
import time
import urllib.request

import torch
from safetensors.torch import load as st_load
from safetensors.torch import save as st_save

from .store import LocalStore, S3Store, manifest_key, sha256_hex, shard_key

DEFAULT_REPO = "Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16"
DEFAULT_REV = "b1b8a6f06c929b5c54a3ff3054a72bfb04b782ef"
PROJ = ("gate_proj", "up_proj", "down_proj")
FIELDS = ("weight_packed", "weight_scale", "weight_shape")
DTYPES = {"I32": torch.int32, "I64": torch.int64, "BF16": torch.bfloat16, "F16": torch.float16,
          "F32": torch.float32, "U8": torch.uint8, "I8": torch.int8}


class HFRangeReader:
    """Reads individual tensors out of a Hugging Face repo via HTTP Range, pinned to a revision."""

    def __init__(self, repo=DEFAULT_REPO, revision=DEFAULT_REV, token=None):
        self.repo, self.revision, self.token = repo, revision, token
        self.base = f"https://huggingface.co/{repo}/resolve/{revision}"
        self.index = json.loads(self._get("model.safetensors.index.json"))["weight_map"]
        self.headers = {}
        self.bytes_downloaded = 0

    def _get(self, path, rng=None):
        req = urllib.request.Request(f"{self.base}/{path}")
        if rng:
            req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        return data

    def _header(self, fname):
        if fname not in self.headers:
            n = int.from_bytes(self._get(fname, (0, 7)), "little")
            hdr = json.loads(self._get(fname, (8, 8 + n - 1)))
            self.headers[fname] = (8 + n, hdr)
        return self.headers[fname]

    def tensor_name(self, layer, expert, proj, field):
        return f"model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}.{field}"

    def read(self, name):
        fname = self.index[name]
        base, hdr = self._header(fname)
        meta = hdr[name]
        a, b = meta["data_offsets"]
        raw = self._get(fname, (base + a, base + b - 1)) if b > a else b""
        self.bytes_downloaded += len(raw)
        t = torch.frombuffer(bytearray(raw), dtype=DTYPES[meta["dtype"]]).reshape(meta["shape"]) if raw else torch.empty(meta["shape"], dtype=DTYPES[meta["dtype"]])
        return t.clone()

    def num_experts(self, layer):
        pat = re.compile(rf"^model\.language_model\.layers\.{layer}\.mlp\.experts\.(\d+)\.gate_proj\.weight_packed$")
        return 1 + max(int(m.group(1)) for k in self.index if (m := pat.match(k)))


def expert_tensors(reader, layer, expert):
    return {f"{p}.{f}": reader.read(reader.tensor_name(layer, expert, p, f)) for p in PROJ for f in FIELDS}


def shard_bytes(tensors):
    return st_save({k: v.contiguous() for k, v in tensors.items()})


def parse_shard(data: bytes):
    return st_load(data)


def build_manifest(layer, version, checkpoint, entries):
    return {
        "format": "qwen4-expert-shard/1",
        "version": version,
        "layer": layer,
        "checkpoint": checkpoint,
        "weight_format": {"scheme": "compressed-tensors pack-quantized", "bits": 4, "group_size": 32,
                          "symmetric": True, "note": "raw checkpoint tensors; kernel repack happens at load"},
        "num_experts": len(entries),
        "total_bytes": sum(e["bytes"] for e in entries.values()),
        "experts": entries,
    }


def _export_one(reader, store, layer, prefix, version, e):
    tensors = expert_tensors(reader, layer, e)
    data = shard_bytes(tensors)
    key = shard_key(prefix, version, layer, e)
    store.put(key, data)
    return e, {
        "key": key, "bytes": len(data), "sha256": sha256_hex(data),
        "tensors": {k: {"dtype": str(v.dtype).replace("torch.", ""), "shape": list(v.shape),
                        "bytes": v.numel() * v.element_size()} for k, v in tensors.items()},
    }


def export_layer(reader, store, layer, prefix="experts", version="v1", experts=None, log=print, workers=16):
    from concurrent.futures import ThreadPoolExecutor

    n = reader.num_experts(layer)
    experts = list(range(n)) if experts is None else list(experts)
    for f in sorted({reader.index[reader.tensor_name(layer, e, "gate_proj", "weight_packed")] for e in experts}):
        reader._header(f)                      # fetch each file header once, before the threads start
    entries, t0 = {}, time.time()
    with ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(_export_one, reader, store, layer, prefix, version, e) for e in experts]
        for i, fut in enumerate(futs, 1):
            e, ent = fut.result()
            entries[str(e)] = ent
            if i % 32 == 0 or i == len(futs):
                log(f"  layer {layer}: exported {i}/{len(experts)} experts ({time.time() - t0:.0f}s, "
                    f"{reader.bytes_downloaded / 2**20:.0f} MiB read from the checkpoint)")
    entries = {k: entries[k] for k in sorted(entries, key=int)}
    manifest = build_manifest(layer, version, {"repo": reader.repo, "revision": reader.revision}, entries)
    store.put(manifest_key(prefix, version, layer), json.dumps(manifest, indent=1).encode())
    return manifest


def verify_layer(store, layer, prefix="experts", version="v1", log=print):
    """Re-read every object, check sha256 + byte count + tensor dtypes/shapes against the manifest."""
    m = json.loads(store.get(manifest_key(prefix, version, layer)))
    bad = 0
    for e, ent in m["experts"].items():
        data = store.get(ent["key"])
        ok = len(data) == ent["bytes"] and sha256_hex(data) == ent["sha256"]
        if ok:
            t = parse_shard(data)
            for k, meta in ent["tensors"].items():
                ok &= list(t[k].shape) == meta["shape"] and str(t[k].dtype).replace("torch.", "") == meta["dtype"]
        if not ok:
            bad += 1
            log(f"  MISMATCH expert {e}")
    log(f"layer {layer}: {len(m['experts'])} objects checked, {bad} bad, {m['total_bytes'] / 2**20:.1f} MiB total")
    return bad == 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="expertcache.shards")
    ap.add_argument("cmd", choices=["export", "verify"])
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=DEFAULT_REV)
    ap.add_argument("--prefix", default="experts")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--experts", default=None, help="e.g. 0-255 or 0,5,9 (default all)")
    ap.add_argument("--out", help="local output dir (instead of S3)")
    ap.add_argument("--bucket")
    ap.add_argument("--profile", help="AWS profile used for STAGING writes (not the worker's)")
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    if a.out:
        store = LocalStore(a.out)
    elif a.bucket:
        store = S3Store(a.bucket, a.region, a.profile)
    else:
        ap.error("give --out DIR or --bucket NAME")
    ex = None
    if a.experts:
        ex = []
        for part in a.experts.split(","):
            lo, _, hi = part.partition("-")
            ex += list(range(int(lo), int(hi or lo) + 1))
    if a.cmd == "export":
        m = export_layer(HFRangeReader(a.repo, a.revision), store, a.layer, a.prefix, a.version, ex, workers=a.workers)
        print(f"done: layer {a.layer}, {m['num_experts']} experts, {m['total_bytes'] / 2**20:.1f} MiB")
    else:
        sys.exit(0 if verify_layer(store, a.layer, a.prefix, a.version) else 1)


if __name__ == "__main__":
    main()
