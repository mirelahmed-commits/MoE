"""Runs the REAL offload_plugin.py against a fake `vllm` module tree on CPU (python -m expertcache.test_plugin_glue SHARDS_DIR).

The fake mirrors the classes/signatures read from the pinned image (compressed_tensors_moe_wna16 +
oracle.int_wna16) and uses the REAL exported layer-0 shards from a mocked S3. It validates the plugin glue:
patching, shard-vs-resident parity gate, slot replacement, expert_map plumbing, chunking, metrics file.
It does NOT validate Marlin, CUDA, memory release, or vLLM's actual call order.
"""
import importlib
import json
import os
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

import torch

SHARDS = Path(sys.argv[1])
BUCKET = "lab-glue-bucket"
os.environ.update(AWS_ACCESS_KEY_ID="testing", AWS_SECRET_ACCESS_KEY="testing", AWS_DEFAULT_REGION="us-east-1",
                  AWS_SHARED_CREDENTIALS_FILE="/nonexistent", AWS_CONFIG_FILE="/nonexistent")
for k in ("AWS_PROFILE", "AWS_SESSION_TOKEN"):
    os.environ.pop(k, None)


# ---------------------------------------------------------------- fake vllm tree
def mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def convert_to_wna16_moe_kernel_format(backend, layer, quant_config, w13, w2, w13_scale, w2_scale, **kw):
    # stand-in for transpose + gptq_marlin_moe_repack + scale permute: a fixed, per-expert, invertible-ish layout change
    return (w13.transpose(1, 2).contiguous(), w2.transpose(1, 2).contiguous(),
            w13_scale.transpose(1, 2).contiguous(), w2_scale.transpose(1, 2).contiguous(), None, None, None, None)


class FakeKernel:
    def apply(self, x, w13, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map,
              apply_router_weight_on_input, shared_experts, shared_experts_input):
        out = torch.zeros_like(x, dtype=torch.float32)
        for t in range(x.shape[0]):
            for j in range(topk_ids.shape[1]):
                e = int(topk_ids[t, j])
                idx = e if expert_map is None else int(expert_map[e])
                if e < 0 or idx < 0:
                    continue
                out[t] += float(topk_weights[t, j]) * (w13[idx].float().sum() + w2[idx].float().sum()) * 1e-6
        if shared_experts is not None:
            out += 1.0                                            # shared-expert output must be added exactly once
        return out


class Method:
    wna16_backend, weight_quant = "MARLIN", None
    is_marlin, is_monolithic = True, False

    def __init__(self):
        self.setup_calls = 0

    def process_weights_after_loading(self, layer):
        pass

    def _setup_kernel(self, layer):
        self.setup_calls += 1
        self.moe_kernel = FakeKernel()

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        return self.moe_kernel.apply(x, layer.w13_weight, layer.w2_weight, topk_weights=topk_weights, topk_ids=topk_ids,
                                     activation=layer.activation, global_num_experts=layer.global_num_experts,
                                     expert_map=None, apply_router_weight_on_input=False,
                                     shared_experts=shared_experts, shared_experts_input=shared_experts_input)


def replace_parameter(layer, name, new):
    setattr(layer, name, new)


m_w = mod("vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16",
          CompressedTensorsWNA16MoEMethod=Method, replace_parameter=replace_parameter)
pkg = mod("vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe",
          compressed_tensors_moe_wna16=m_w)
mod("vllm.model_executor.layers.fused_moe.oracle.int_wna16",
    convert_to_wna16_moe_kernel_format=convert_to_wna16_moe_kernel_format)
for n in ("vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.quantization",
          "vllm.model_executor.layers.quantization.compressed_tensors", "vllm.model_executor.layers.fused_moe",
          "vllm.model_executor.layers.fused_moe.oracle"):
    sys.modules.setdefault(n, types.ModuleType(n))


def main():
    import boto3
    from moto import mock_aws

    from expertcache.shards import parse_shard

    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket=BUCKET)
        n = 0
        for p in (SHARDS / "experts" / "v1" / "layer_000").iterdir():
            s3.put_object(Bucket=BUCKET, Key=f"experts/v1/layer_000/{p.name}", Body=p.read_bytes())
            n += 1
        print(f"mock S3 holds {n} real layer-0 objects")
        man = json.loads((SHARDS / "experts/v1/layer_000/manifest.json").read_text())
        rev = man["checkpoint"]["revision"]

        # ---- build a "resident" layer exactly the way vLLM would (all 256 experts, converted)
        E = 256
        raws = [parse_shard((SHARDS / man["experts"][str(e)]["key"]).read_bytes()) for e in range(E)]
        def stack(names, dim0=True):
            return torch.stack([torch.cat([r[a] for a in names], 0) for r in raws])
        w13 = stack(["gate_proj.weight_packed", "up_proj.weight_packed"]); w2 = torch.stack([r["down_proj.weight_packed"] for r in raws])
        w13s = stack(["gate_proj.weight_scale", "up_proj.weight_scale"]); w2s = torch.stack([r["down_proj.weight_scale"] for r in raws])
        q = convert_to_wna16_moe_kernel_format(None, None, None, w13, w2, w13s, w2s)
        layer = SimpleNamespace(layer_name="model.language_model.layers.0.mlp.experts", global_num_experts=E,
                                intermediate_size_per_partition=512, activation="silu", apply_router_weight_on_input=False,
                                top_k=8, hidden_size=4, expert_map=None,
                                w13_weight_packed=q[0], w2_weight_packed=q[1], w13_weight_scale=q[2], w2_weight_scale=q[3])
        layer.w13_weight, layer.w2_weight = layer.w13_weight_packed, layer.w2_weight_packed
        method = Method(); method._setup_kernel(layer)

        g = torch.Generator().manual_seed(3)
        steps = []
        for T in (1, 1, 1, 7, 40, 1, 1):
            ids = torch.stack([torch.randperm(E, generator=g)[:8] for _ in range(T)]).to(torch.int32)
            w = torch.softmax(torch.randn(T, 8, generator=g), -1)
            steps.append((torch.randn(T, 4), w, ids))
        ref = [method.apply(layer, x, w, ids, None, None) for x, w, ids in steps]
        ref_shared = method.apply(layer, steps[0][0], steps[0][1], steps[0][2], object(), None)

        tmp = tempfile.mkdtemp()
        for mode, slots in (("cached", 16), ("s3direct", 16), ("cached", 300)):
            for st in list(importlib.import_module("expertcache.offload_plugin")._STATE):
                importlib.import_module("expertcache.offload_plugin")._STATE.pop(st)
            os.environ.update(LAB_OFFLOAD_MODE=mode, LAB_OFFLOAD_LAYER="0", LAB_GPU_SLOTS=str(slots), LAB_HOST_MIB=os.environ.get("GLUE_HOST_MIB", "64"), LAB_HOST_POLICY=os.environ.get("GLUE_HOST_POLICY", "victim"),
                              LAB_S3_BUCKET=BUCKET, LAB_EXPECT_REVISION=rev, LAB_METRICS_FILE=f"{tmp}/m_{mode}_{slots}.json",
                              LAB_EVENTS_FILE=f"{tmp}/ev_{mode}_{slots}.jsonl", LAB_CONTROL_FILE=f"{tmp}/ctl.json", LAB_ACK_FILE=f"{tmp}/ack.json",
                              LAB_SELFTEST="strict")
            # fresh layer + class state each round
            Method.process_weights_after_loading = lambda self, layer: None
            Method.apply = lambda self, layer, x, tw, ti, se, si: self.moe_kernel.apply(
                x, layer.w13_weight, layer.w2_weight, topk_weights=tw, topk_ids=ti, activation=layer.activation,
                global_num_experts=layer.global_num_experts, expert_map=None, apply_router_weight_on_input=False,
                shared_experts=se, shared_experts_input=si)
            plug = importlib.reload(importlib.import_module("expertcache.offload_plugin"))
            plug.register()
            lay = SimpleNamespace(**{**layer.__dict__})
            lay.w13_weight, lay.w2_weight = lay.w13_weight_packed, lay.w2_weight_packed
            meth = Method(); meth._setup_kernel(lay)
            meth.process_weights_after_loading(lay)                       # -> parity gate, slot swap, kernel rebuild
            assert lay.w13_weight_packed.shape[0] == min(slots, E), "resident copy was not replaced by slots"
            assert meth.setup_calls == 2, "kernel was not rebuilt against slot tensors"
            for (x, w, ids), r in zip(steps, ref):
                got = meth.apply(lay, x, w, ids, None, None)
                assert torch.allclose(got, r, atol=1e-6, rtol=1e-5), (mode, slots, float((got - r).abs().max()))
            got_sh = meth.apply(lay, steps[0][0], steps[0][1], steps[0][2], object(), None)
            assert torch.allclose(got_sh, ref_shared, atol=1e-6), "shared expert output added a wrong number of times"
            plug.write_metrics(force=True)                            # the 1 s throttle would show a stale snapshot
            snap = json.load(open(os.environ["LAB_METRICS_FILE"]))
            lay0 = snap["layers"]["0"]
            c = lay0["cache"]
            timing = lay0["stats"]["startup"]                          # origin stays "startup" until a control command changes it
            assert timing["steps"] == len(steps) + 1, timing           # every step was seen by the wrapper
            assert snap["activity"]["apply_offloaded"] == len(steps) + 1 and snap["selftest"]["0"]["status"] == "ok", snap["selftest"]
            assert sum(timing["route"]) == 8 * (sum(x.shape[0] for x, _, _ in steps) + steps[0][0].shape[0]), "routing counts lost ids"
            if slots == 16:
                assert timing["extra_chunks"] > 0, "40-token step needs >16 experts: chunking must have run"
            print(f"PASS mode={mode:8s} slots={slots:3d} | outputs == resident on {len(steps)} steps (+shared-expert step) | "
                  f"gpu h/m {c['gpu_hits']}/{c['gpu_misses']} ram h/m {c['host_hits']}/{c['host_misses']} s3_gets {c['s3_gets']} "
                  f"evict gpu {c['evictions_gpu']} | extra_chunks {timing['extra_chunks']} | pinned {c['pinned_slots']}")
            assert c["pinned_slots"] == 0
            if mode == "s3direct":
                assert c["gpu_hits"] == 0 and c["host_hits"] == 0


main()
print("GLUE OK")
