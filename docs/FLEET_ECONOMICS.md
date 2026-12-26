# Fleet economics: how the benchmark is translated (method only; numbers come from a run)

Generated automatically as section 6 of `analysis/bench_report.py` (code: `analysis/fleet_econ.py`). Nothing in this file is a result.

* **Measured**: VRAM reclaimed per GPU (steady-state nvidia-smi, same KV allocation); output tok/s, p95 TTFT, p95 request latency, errors and S3 GETs/bytes at the highest tested concurrency that met the targets; quality score (40 fixed questions).
* **Projected**: GPUs = ceil(demand x (1 + headroom) / measured capacity); $/1M output tokens = worker $/h / (tok/s x 3600) x 1e6 + S3 GET cost; monthly = GPUs x $/h x 730 + S3 requests + shard storage.
* **GPU-count reduction is claimed only if the offloaded fleet is strictly smaller** at the same demand and the offloaded mode passed the quality gate (default: at most 1 of 40 questions worse than resident). Otherwise the report says both need the same fleet, or that offloading needs more.
* **Break-even**: with the same GPU price the per-token break-even needs offloaded capacity >= resident capacity; otherwise the report prints the GPU price (or the tok/s) at which they would tie. The VRAM reclaimed is far too small to change instance class, so no cheaper-GPU scenario is modelled.
* **Included**: S3 GET requests (scale with tokens served), S3 storage of the layer-0 shards (one copy per fleet), worker EBS and IPv4. **Not needed in production**: the JMeter CPU driver (test tool), the 192 MiB host-RAM tier (inside the instance's RAM), S3->EC2 same-region transfer (free).
* **Not modelled**: autoscaling lag, multi-AZ redundancy, discounts, scaling beyond the tested concurrency (capacity is a lower bound; the ladder stops where it stops).

Run it on a pulled result set:  `.venv-lab/bin/python analysis/bench_report.py results-s3/<run id> --demand 100,300,1000,3000 --headroom 0.3`
