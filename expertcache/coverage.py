"""All-layer coverage: enumerate the checkpoint's routed MoE layers, export + checksum every expert shard, write one global manifest.

    python -m expertcache.coverage enumerate [--out build/coverage.json]            # reads only the HF index (no weights)
    python -m expertcache.coverage export --out build/shards_all [--layers 0-39]    # LOCAL dir only; nothing is uploaded
    python -m expertcache.coverage verify --out build/shards_all                    # re-read every file, check sha256/bytes/shapes
    python -m expertcache.coverage sizes --out build/shards_all                     # host-RAM / VRAM arithmetic from the real shard bytes

The global manifest (<out>/<prefix>/<version>/manifest_all.json) lists every layer's per-layer manifest sha256, object count and bytes, plus the
checkpoint revision and the list of tensors that are deliberately NOT sharded (attention, shared expert, router gate, the MTP block) with the reason.
A layer is "eligible" iff it has routed experts in the checkpoint's per-expert pack-quantized form; anything else is listed under `ineligible`
and makes `enumerate --require-all` exit non-zero.
"""
import argparse
import collections
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from .shards import DEFAULT_REPO, DEFAULT_REV, HFRangeReader, PROJ, FIELDS, export_layer, verify_layer
from .store import LocalStore, manifest_key

LAYER_RE = re.compile(r"^(?P<pre>.+?)\.layers\.(?P<l>\d+)\.mlp\.experts\.(?P<e>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.(?P<f>weight_packed|weight_scale|weight_shape)$")
FUSED_RE = re.compile(r"^(?P<pre>.+?)\.layers\.(?P<l>\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
BACKBONE = "model.language_model"


class LocalReader(HFRangeReader):
    """Same interface as HFRangeReader, reading tensors out of locally downloaded checkpoint files (no per-tensor HTTP requests)."""

    def __init__(self, ckpt_dir, repo=DEFAULT_REPO, revision=DEFAULT_REV):
        self.repo, self.revision, self.token, self.ckpt = repo, revision, None, Path(ckpt_dir)
        self.index = json.loads((self.ckpt / "model.safetensors.index.json").read_text())["weight_map"]
        self.headers, self.bytes_downloaded = {}, 0

    def _get(self, path, rng=None):
        with open(self.ckpt / path, "rb") as f:
            if not rng:
                return f.read()
            f.seek(rng[0])
            return f.read(rng[1] - rng[0] + 1)


def make_reader(a):
    return LocalReader(a.ckpt, a.repo, a.revision) if a.ckpt else HFRangeReader(a.repo, a.revision)


def parse_range(s, n):
    if s in (None, "", "all"):
        return list(range(n))
    out = []
    for p in s.split(","):
        a, _, b = p.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return sorted(set(out))


def enumerate_layers(weight_map, num_hidden_layers, num_experts):
    per = collections.defaultdict(lambda: collections.defaultdict(set))   # layer -> expert -> {(proj, field)}
    fused = set()
    for k in weight_map:
        m = LAYER_RE.match(k)
        if m and m["pre"] == BACKBONE:
            per[int(m["l"])][int(m["e"])].add((m["proj"], m["f"]))
        m = FUSED_RE.match(k)
        if m:
            fused.add((m["pre"], int(m["l"])))
    want = {(p, f) for p in PROJ for f in FIELDS}
    eligible, ineligible = [], {}
    for l in range(num_hidden_layers):
        ex = per.get(l, {})
        if not ex:
            ineligible[l] = "no routed experts in per-expert pack-quantized form"
        elif sorted(ex) != list(range(num_experts)):
            ineligible[l] = f"expert ids {len(ex)} != {num_experts} contiguous"
        elif any(v != want for v in ex.values()):
            ineligible[l] = "an expert is missing a gate/up/down tensor"
        else:
            eligible.append(l)
    return eligible, ineligible, sorted(fused)


def do_enumerate(a):
    r = make_reader(a)
    cfg = json.loads(r._get("config.json"))
    t = cfg.get("text_config", cfg)
    L, E = int(t["num_hidden_layers"]), int(t["num_experts"])
    eligible, inel, fused = enumerate_layers(r.index, L, E)
    doc = {"repo": a.repo, "revision": a.revision, "num_hidden_layers": L, "num_experts": E, "top_k": t.get("num_experts_per_tok"),
           "moe_intermediate_size": t.get("moe_intermediate_size"), "hidden_size": t.get("hidden_size"),
           "layer_types": collections.Counter(t.get("layer_types", [])),
           "eligible_layers": eligible, "ineligible": inel,
           "not_sharded": {
               "attention / linear-attention / norms / embeddings": "dense, always resident",
               "mlp.shared_expert.*, mlp.shared_expert_gate, mlp.gate (router)": "tiny, run on every token; stay resident",
               "mtp.* (fused 3-D bf16 experts)": "multi-token-prediction block; instantiated only with a speculative config, which these runs do not set",
           }, "fused_expert_tensors_outside_backbone": [f"{p}.layers.{l}" for p, l in fused]}
    print(json.dumps(doc, indent=1, default=dict))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(doc, indent=1, default=dict))
    ok = len(eligible) == L and not inel
    print(f"\n{len(eligible)}/{L} layers eligible" + ("" if ok else f"; INELIGIBLE {sorted(inel)}"))
    return 0 if ok or not a.require_all else 1


def do_export(a):
    r = make_reader(a)
    cfg = json.loads(r._get("config.json"))
    t = cfg.get("text_config", cfg)
    L, E = int(t["num_hidden_layers"]), int(t["num_experts"])
    eligible, inel, _ = enumerate_layers(r.index, L, E)
    if inel:
        print(f"refusing: ineligible layers {sorted(inel)}", file=sys.stderr)
        return 1
    layers = [l for l in parse_range(a.layers, L) if l in eligible]
    store = LocalStore(a.out)
    t0, rows = time.time(), {}
    for l in layers:
        mk = Path(a.out) / manifest_key(a.prefix, a.version, l)
        if mk.exists() and not a.force:
            m = json.loads(mk.read_text())
            if m.get("num_experts") == E and m["checkpoint"]["revision"] == a.revision:
                print(f"layer {l}: manifest already present, skipping (use --force to redo; `verify` checks bytes)")
                rows[l] = m
                continue
        rows[l] = export_layer(r, store, l, a.prefix, a.version, workers=a.workers, log=lambda s: None)
        print(f"layer {l}: {rows[l]['num_experts']} experts {rows[l]['total_bytes'] / 2**20:.1f} MiB  "
              f"[{time.time() - t0:.0f}s elapsed, {r.bytes_downloaded / 2**30:.2f} GiB read]", flush=True)
    return write_global(a, store, rows, L, E, time.time() - t0)


def write_global(a, store, rows, L, E, secs):
    layers = {}
    for l, m in sorted(rows.items()):
        raw = (Path(a.out) / manifest_key(a.prefix, a.version, l)).read_bytes()
        layers[str(l)] = {"manifest_key": manifest_key(a.prefix, a.version, l), "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                          "objects": m["num_experts"], "bytes": m["total_bytes"]}
    g = {"format": "qwen4-expert-shards-all/1", "checkpoint": {"repo": a.repo, "revision": a.revision}, "prefix": a.prefix, "version": a.version,
         "num_hidden_layers": L, "num_experts": E, "layers_exported": sorted(rows), "complete": sorted(rows) == list(range(L)),
         "objects": sum(v["objects"] for v in layers.values()), "bytes": sum(v["bytes"] for v in layers.values()), "layers": layers}   # no timestamps: reproducible
    p = Path(a.out) / a.prefix / a.version / "manifest_all.json"
    p.write_text(json.dumps(g, indent=1))
    (Path(a.out) / a.prefix / a.version / "export_stats.json").write_text(json.dumps({"export_seconds_this_invocation": round(secs, 1)}))
    print(f"wrote {p}: {g['objects']} objects, {g['bytes'] / 2**30:.2f} GiB, complete={g['complete']}")
    return 0 if g["complete"] else 2


def do_verify(a):
    g = json.loads((Path(a.out) / a.prefix / a.version / "manifest_all.json").read_text())
    store = LocalStore(a.out)
    bad = 0
    for l in sorted(map(int, g["layers"])):
        raw = (Path(a.out) / g["layers"][str(l)]["manifest_key"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != g["layers"][str(l)]["manifest_sha256"]:
            print(f"layer {l}: per-layer manifest changed since the global manifest was written")
            bad += 1
            continue
        bad += 0 if verify_layer(store, l, a.prefix, a.version, log=lambda s: None) else 1
    print(f"verify: {len(g['layers'])} layers, {g['objects']} objects, {bad} layers with problems")
    return 1 if bad else 0


def do_sizes(a):
    g = json.loads((Path(a.out) / a.prefix / a.version / "manifest_all.json").read_text())
    per_layer = g["bytes"] / len(g["layers"])
    per_expert = per_layer / g["num_experts"]
    slots = a.slots
    print(f"shard bytes: {g['bytes'] / 2**30:.2f} GiB over {len(g['layers'])} layers; {per_layer / 2**20:.1f} MiB/layer; {per_expert / 2**20:.3f} MiB/expert on disk")
    print(f"host mirror of every expert (pinned, kernel-ready payload ~ shard bytes): {g['bytes'] / 2**30:.2f} GiB")
    print(f"GPU slots: {slots}/layer x {len(g['layers'])} layers = {slots * per_expert * len(g['layers']) / 2**30:.2f} GiB "
          f"(vs {g['bytes'] / 2**30:.2f} GiB all-resident; gross saving {(g['bytes'] - slots * per_expert * len(g['layers'])) / 2**30:.2f} GiB)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="expertcache.coverage", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["enumerate", "export", "verify", "sizes"])
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=DEFAULT_REV)
    ap.add_argument("--prefix", default="experts")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--out")
    ap.add_argument("--layers", default="all")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--ckpt", help="directory holding the pinned checkpoint's safetensors + index (avoids per-tensor HTTP requests)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--require-all", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd != "enumerate" and not a.out:
        ap.error("--out required")
    return {"enumerate": do_enumerate, "export": do_export, "verify": do_verify, "sizes": do_sizes}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
