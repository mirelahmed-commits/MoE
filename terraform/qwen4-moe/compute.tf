# ---------- single GPU worker for the Qwen4 MoE lab ----------
# Inbound is closed except TCP 8080 from the driver's security group (private IP). Operator access is SSM only.
# The instance powers itself off after expiry_minutes and shutdown behaviour is "terminate".

locals {
  # The driver is the primary runner but only exists together with the worker (it needs the worker's private IP).
  driver_on = var.enable_worker && var.enable_driver
  proxy_b64 = base64encode(file("${path.module}/lab/lab_proxy.py"))
  ui_b64    = base64encode(file("${path.module}/lab/lab_ui.html"))
}

resource "aws_instance" "worker" {
  count = var.enable_worker ? 1 : 0

  ami                         = var.ami_id
  instance_type               = var.instance_type
  subnet_id                   = var.worker_placement == "ec2" ? null : data.aws_subnet.worker.id # "ec2": no subnet, EC2 picks a default-VPC subnet itself
  vpc_security_group_ids      = [aws_security_group.worker.id]
  iam_instance_profile        = data.aws_iam_instance_profile.worker.name
  associate_public_ip_address = var.worker_placement == "ec2" ? null : true # default subnets map a public IP on launch

  instance_initiated_shutdown_behavior = "terminate"

  dynamic "instance_market_options" {
    for_each = var.worker_market == "spot" ? [1] : []
    content {
      market_type = "spot"
      spot_options {
        spot_instance_type             = "one-time"
        instance_interruption_behavior = "terminate"
      }
    }
  }

  metadata_options {
    http_tokens                 = "required"
    http_put_response_hop_limit = 2 # containers can reach IMDSv2
  }

  root_block_device {
    volume_size = var.root_volume_gb
    volume_type = "gp3"
  }

  user_data_base64 = base64gzip(templatefile("${path.module}/lab/bootstrap.sh.tftpl", {
    expiry_minutes       = var.expiry_minutes
    proxy_b64            = local.proxy_b64
    ui_b64               = local.ui_b64
    proxy_bind           = local.driver_on ? "0.0.0.0" : "127.0.0.1"
    proxy_admin          = local.driver_on ? "1" : "0" # driver-controlled restart/verify/export/shutdown; reachable only from the driver SG
    autostart_mode       = var.autostart_mode
    image                = var.vllm_image
    model_repo           = var.model_repo
    model_revision       = var.model_revision
    max_model_len        = var.max_model_len
    bucket               = aws_s3_bucket.shards.bucket
    region               = var.region
    prefix               = var.shard_prefix
    version              = var.shard_version
    bundle_sha256        = var.lab_bundle_sha256
    offload_layers       = var.offload_layers
    gpu_slots            = var.gpu_slots
    host_mib             = var.host_mib
    host_policy          = var.host_policy
    max_num_seqs         = var.max_num_seqs
    kv_cache_bytes       = format("%d", var.kv_cache_gib * 1073741824)
    final_export_minutes = var.expiry_minutes - 12
  }))

  tags = {
    Name      = "moe-lab-qwen4-worker"
    ExpiresIn = "${var.expiry_minutes}m after boot"
  }

  depends_on = [aws_s3_bucket_policy.shards]
}

# ---------- CPU-only load driver (PRIMARY experiment runner) ----------
# t3.large in the SAME subnet as the worker. It holds the JMX plan, the prompt corpus and the orchestrator (all from the
# checksummed lab bundle), reaches the worker's lab proxy on its PRIVATE IP, and uploads JMeter results + the worker's GPU
# log to S3. The Mac only runs Terraform, shard staging and SSM sessions to start/stop things.
resource "aws_instance" "driver" {
  count = local.driver_on ? 1 : 0

  ami                         = var.driver_ami_id
  instance_type               = var.driver_instance_type
  subnet_id                   = var.worker_placement == "ec2" ? aws_instance.worker[0].subnet_id : data.aws_subnet.worker.id # follows the worker's ACTUAL subnet
  vpc_security_group_ids      = [aws_security_group.driver[0].id]
  iam_instance_profile        = data.aws_iam_instance_profile.worker.name
  associate_public_ip_address = true # outbound only (SSM, S3, package and image downloads); no inbound rule exists

  instance_initiated_shutdown_behavior = "terminate"

  # "standard" so a busy JMeter can never bill surplus CPU credits (t3 defaults to unlimited)
  credit_specification {
    cpu_credits = "standard"
  }

  metadata_options {
    http_tokens = "required"
  }

  root_block_device {
    volume_size = var.driver_root_volume_gb
    volume_type = "gp3"
  }

  user_data_base64 = base64gzip(templatefile("${path.module}/lab/driver.sh.tftpl", {
    expiry_minutes         = var.expiry_minutes - var.driver_expiry_margin_minutes
    bucket                 = aws_s3_bucket.shards.bucket
    region                 = var.region
    bundle_sha256          = var.lab_bundle_sha256
    worker_ip              = aws_instance.worker[0].private_ip
    final_export_minutes   = var.expiry_minutes - var.driver_expiry_margin_minutes - 12
    bench_deadline_minutes = var.bench_deadline_minutes
    bench_reserve_minutes  = var.bench_export_reserve_minutes
    bench_autorun          = var.bench_autorun
    bench_extra_args       = var.bench_extra_args
  }))

  tags = {
    Name      = "moe-lab-qwen4-driver"
    ExpiresIn = "${var.expiry_minutes - var.driver_expiry_margin_minutes}m after boot"
  }

  lifecycle {
    precondition {
      condition     = var.lab_bundle_sha256 != ""
      error_message = "The driver runs the orchestrator from the staged bundle: pass -var lab_bundle_sha256=<sha printed by scripts/stage.sh>."
    }

    precondition {
      condition     = var.bench_deadline_minutes + 6 <= var.expiry_minutes - var.driver_expiry_margin_minutes
      error_message = "bench_deadline_minutes + 6 must be <= the driver's own cutoff (expiry_minutes - driver_expiry_margin_minutes), or the final export could be cut off."
    }
  }
}
