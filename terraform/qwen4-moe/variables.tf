# ======================= where things live (existing infrastructure, looked up only) =======================
variable "region" {
  description = "AWS region."
  type        = string
  default     = "us-east-1"
}

variable "aws_profile" {
  description = "AWS CLI profile Terraform uses (same one checked with sts get-caller-identity)."
  type        = string
  default     = "default"
}

variable "vpc_id" {
  description = "REQUIRED. Existing VPC the security groups are created in (vpc-...)."
  type        = string
}

variable "subnet_id" {
  description = "REQUIRED. Existing subnet for the worker (and driver). Looked up only; must be in vpc_id. With worker_placement=ec2 it is only used for validation and the driver follows the worker."
  type        = string
}

variable "worker_instance_profile_name" {
  description = "REQUIRED. Existing instance profile used by worker and driver. Looked up only; never modified. Its role needs AmazonSSMManagedInstanceCore plus iam/worker-role-policy.example.json."
  type        = string
}

variable "shard_bucket_name" {
  description = "REQUIRED. Globally unique name of the private expert-shard bucket (created by terraform)."
  type        = string
}

variable "force_destroy_bucket" {
  description = "false: `terraform destroy` fails on a non-empty bucket, so staged shards survive a compute teardown."
  type        = bool
  default     = false
}

# ======================= switches: nothing that costs money starts unless you flip these =======================
variable "enable_worker" {
  description = "Launch the GPU worker. Apply once with false (bucket + groups), stage, then apply with true."
  type        = bool
  default     = false
}

variable "enable_driver" {
  description = "PRIMARY execution environment: the CPU-only t3.large driver (JMeter + orchestrator) in the same subnet, talking to the worker over its private IP. On by default; it is only created together with the worker."
  type        = bool
  default     = true
}

# ======================= GPU worker =======================
variable "ami_id" {
  description = "REQUIRED. Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) for your region, pinned by id; the measured runs used the 20261211 release."
  type        = string
}

variable "instance_type" {
  type    = string
  default = "g6e.2xlarge"
}

variable "worker_market" {
  description = "on-demand (default) or spot (one-time, terminate on interruption) for the GPU worker."
  type        = string
  default     = "on-demand"

  validation {
    condition     = contains(["on-demand", "spot"], var.worker_market)
    error_message = "worker_market is on-demand or spot."
  }
}

variable "root_volume_gb" {
  type    = number
  default = 200
}

variable "expiry_minutes" {
  description = "Minutes after boot until BOTH instances power off and are terminated. Model setup is inside this window."
  type        = number
  default     = 180

  validation {
    condition     = var.expiry_minutes >= 30 && var.expiry_minutes <= 540
    error_message = "Maximum lifetime is nine hours (540 minutes, the all-layer endurance run needs about 7); the standard cap is 180 and the pilot uses 120."
  }
}

variable "vllm_image" {
  description = "vLLM image pinned by digest (tag qwen4-x86_64-cu132, vllm commit f247de72, pushed 2026-12-04). Identical to the successful deployment."
  type        = string
  default     = "vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae"
}

variable "model_repo" {
  description = "Community INT4 (compressed-tensors W4A16, group 32) Qwen4-35B-A3B checkpoint."
  type        = string
  default     = "Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16"
}

variable "model_revision" {
  description = "Pinned Hugging Face commit of model_repo. Identical to the successful deployment."
  type        = string
  default     = "b1b8a6f06c929b5c54a3ff3054a72bfb04b782ef"
}

variable "max_model_len" {
  type    = number
  default = 8192
}

# ======================= expert-cache experiment =======================
variable "lab_bundle_sha256" {
  description = "sha256 of lab_bundle.tgz printed by scripts/stage.sh. Empty = resident modes only."
  type        = string
  default     = ""
}

variable "offload_layers" {
  description = "Routed-MoE layer(s) whose experts are served from the GPU/RAM/S3 tiers, e.g. \"0\" or \"0,5,10-12\". Every other layer stays fully resident. Start with \"0\"; more layers need their shards staged first (scripts/stage.sh --layers)."
  type        = string
  default     = "0"

  validation {
    condition     = can(regex("^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$", var.offload_layers))
    error_message = "offload_layers is a comma list of layer numbers or ranges, e.g. 0 or 0,5,10-12."
  }
}

variable "gpu_slots" {
  description = "L1: GPU expert slots PER offloaded layer (of 256). Each slot is about 1.7 MiB."
  type        = number
  default     = 64
}

variable "host_mib" {
  description = "L2: host-RAM tier in MiB, split equally across the offloaded layers (about 1.7 MiB per expert)."
  type        = number
  default     = 192
}

variable "host_policy" {
  description = "victim: L2 holds experts evicted from L1 (exclusive, as specified). writethrough: L2 also keeps every S3-fetched expert (inclusive)."
  type        = string
  default     = "victim"

  validation {
    condition     = contains(["victim", "writethrough", "authoritative"], var.host_policy)
    error_message = "host_policy is victim, writethrough or authoritative (host RAM holds every expert; needs host_mib >= 17,500)."
  }
}

variable "max_num_seqs" {
  description = "vLLM --max-num-seqs, identical in every mode (JMeter concurrency 1/4/8 must stay below it)."
  type        = number
  default     = 16
}

variable "kv_cache_gib" {
  description = "Fixed KV-cache size (--kv-cache-memory-bytes) in GiB, identical in every mode, so freeing expert memory in the offload modes cannot silently enlarge the KV cache."
  type        = number
  default     = 10
}

variable "shard_prefix" {
  type    = string
  default = "experts"
}

variable "shard_version" {
  type    = string
  default = "v1"
}

variable "boto3_version" {
  description = "Only addition in the derived offload image (boto3 for S3 reads)."
  type        = string
  default     = "1.44.23"
}

# ======================= CPU load driver (primary experiment runner) =======================
variable "driver_instance_type" {
  type    = string
  default = "t3.large"

  validation {
    condition     = contains(["t3.large", "t3.xlarge"], var.driver_instance_type)
    error_message = "Driver is t3.large or t3.xlarge."
  }
}

variable "driver_ami_id" {
  description = "REQUIRED. Amazon Linux 2023 x86_64 AMI for your region, pinned by id so the driver does not drift between plan and apply; the measured runs used kernel 6.12, 2023.12.20261217.0."
  type        = string
}

variable "driver_expiry_margin_minutes" {
  description = "The driver is created after the worker (it needs the worker's private IP). It expires this many minutes EARLIER, so both are gone within expiry_minutes of the apply."
  type        = number
  default     = 4
}

variable "driver_root_volume_gb" {
  type    = number
  default = 30
}

# ======================= budget check (estimates; prices are third-party, not AWS-verified) =======================
variable "budget_usd" {
  description = "Hard spending CEILING for the whole experiment (USD). Plan-time check against the worst case."
  type        = number
  default     = 15
}

variable "budget_target_usd" {
  description = "Spending TARGET (USD): a second, softer plan-time warning."
  type        = number
  default     = 10
}

variable "gpu_hourly_usd" {
  description = "GPU worker on-demand USD/h (default: g6e.2xlarge, us-east-1). Pass the price of the instance_type you launch."
  type        = number
  default     = 2.2421
}

variable "driver_hourly_usd" {
  description = "t3.large on-demand us-east-1 (t3.xlarge is double). Third-party figure."
  type        = number
  default     = 0.0832
}

variable "s3_request_allowance_usd" {
  description = "Allowance for S3 GET requests during the run (S3 GETs scale with tokens served; see README)."
  type        = number
  default     = 0.5
}

# ======================= unattended benchmark (driver runs it; see docs/RUNBOOK_BENCH.md) =======================
variable "autostart_mode" {
  description = "vLLM mode the worker starts at boot. The benchmark's PRE-PILOT is resident-eager: the driver's first real chat request goes there, and the matched-run reference arm adopts this server (no wasted restart)."
  type        = string
  default     = "resident-eager"

  validation {
    condition     = contains(["resident", "resident-eager", "cached", "s3direct"], var.autostart_mode)
    error_message = "autostart_mode is resident, resident-eager, cached or s3direct."
  }
}

variable "bench_deadline_minutes" {
  description = "bench.py starts no new work after (deadline - export reserve) minutes counted from DRIVER boot. Must leave room for the final export before the driver's own cutoff."
  type        = number
  default     = 165

  validation {
    condition     = var.bench_deadline_minutes >= 30 && var.bench_deadline_minutes <= 530
    error_message = "bench_deadline_minutes is 30..530."
  }
}

variable "bench_export_reserve_minutes" {
  description = "Minutes kept free at the end of the benchmark window for the final worker export, S3 verification and shutdown."
  type        = number
  default     = 20
}

variable "bench_extra_args" {
  description = "Extra flags the driver passes to bench.py when bench_autorun = true, e.g. \"--plan kvcap\" (tune KV per mode under a shared VRAM budget, sweep, quality, 60-minute sustained run). Plain flags only."
  type        = string
  default     = ""

  validation {
    condition     = can(regex("^[A-Za-z0-9 ._=,/-]*$", var.bench_extra_args))
    error_message = "bench_extra_args may contain only letters, digits, space and . _ = , / -"
  }
}

variable "bench_autorun" {
  description = "true = the driver starts the benchmark by itself at boot (fully hands-off). false (default) = you start it with: sudo /opt/lab/bench_run.sh"
  type        = bool
  default     = false
}

variable "worker_placement" {
  description = "pinned = worker in subnet_id (default). ec2 = no subnet is requested; EC2 picks one default subnet of vpc_id with g6e capacity, and the driver is placed in the worker's actual subnet."
  type        = string
  default     = "pinned"

  validation {
    condition     = contains(["pinned", "ec2"], var.worker_placement)
    error_message = "worker_placement is pinned or ec2."
  }
}
