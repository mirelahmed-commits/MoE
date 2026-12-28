# ---------- lookups of existing infrastructure (read-only) ----------
data "aws_caller_identity" "current" {}

data "aws_region" "current" {}

data "aws_vpc" "target" {
  id = var.vpc_id
}

data "aws_subnet" "worker" {
  id = var.subnet_id

  lifecycle {
    postcondition {
      condition     = self.vpc_id == var.vpc_id
      error_message = "subnet_id is not in vpc_id."
    }
  }
}

data "aws_iam_instance_profile" "worker" {
  name = var.worker_instance_profile_name
}

# ---------- private expert-shard bucket ----------
resource "aws_s3_bucket" "shards" {
  bucket        = var.shard_bucket_name
  force_destroy = var.force_destroy_bucket
}

resource "aws_s3_bucket_public_access_block" "shards" {
  bucket = aws_s3_bucket.shards.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# Staging (your own credentials) writes experts/ and lab/. The worker role's existing IAM policy also allows
# PutObject on this bucket; this RESOURCE policy (not an IAM change) denies it writes there, so the worker can
# read shards but cannot alter or delete them. It may still write results/ (evidence export).
resource "aws_s3_bucket_policy" "shards" {
  bucket     = aws_s3_bucket.shards.id
  depends_on = [aws_s3_bucket_public_access_block.shards]

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid       = "WorkerCannotWriteShardsOrCode"
        Effect    = "Deny"
        Principal = { AWS = data.aws_iam_instance_profile.worker.role_arn }
        Action    = ["s3:PutObject", "s3:PutObjectAcl", "s3:DeleteObject", "s3:AbortMultipartUpload"]
        Resource = [
          "${aws_s3_bucket.shards.arn}/${var.shard_prefix}/*",
          "${aws_s3_bucket.shards.arn}/lab/*",
        ]
      },
      {
        Sid       = "TLSOnly"
        Effect    = "Deny"
        Principal = "*"
        Action    = "s3:*"
        Resource  = [aws_s3_bucket.shards.arn, "${aws_s3_bucket.shards.arn}/*"]
        Condition = { Bool = { "aws:SecureTransport" = "false" } }
      },
    ]
  })
}

# ---------- worker security group: NO inbound (except the optional driver below), HTTPS egress ----------
resource "aws_security_group" "worker" {
  name        = "moe-lab-qwen4-worker"
  description = "qwen4-moe worker: no inbound except the load driver (private IP, proxy port only), HTTPS egress"
  vpc_id      = data.aws_vpc.target.id

  egress {
    description = "HTTPS out"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# ---------- load driver (primary runner): reaches the proxy by private IP; nothing else can ----------
resource "aws_security_group" "driver" {
  count       = local.driver_on ? 1 : 0
  name        = "moe-lab-qwen4-driver"
  description = "qwen4-moe load driver: no inbound"
  vpc_id      = data.aws_vpc.target.id
}

resource "aws_vpc_security_group_egress_rule" "driver_https" {
  count             = local.driver_on ? 1 : 0
  security_group_id = aws_security_group.driver[0].id
  description       = "HTTPS out (SSM, S3, image pulls)"
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
  cidr_ipv4         = "0.0.0.0/0"
}

resource "aws_vpc_security_group_egress_rule" "driver_to_worker" {
  count                        = local.driver_on ? 1 : 0
  security_group_id            = aws_security_group.driver[0].id
  description                  = "lab proxy on the worker"
  ip_protocol                  = "tcp"
  from_port                    = 8080
  to_port                      = 8080
  referenced_security_group_id = aws_security_group.worker.id
}

resource "aws_vpc_security_group_ingress_rule" "worker_from_driver" {
  count                        = local.driver_on ? 1 : 0
  security_group_id            = aws_security_group.worker.id
  description                  = "lab proxy, from the driver security group only"
  ip_protocol                  = "tcp"
  from_port                    = 8080
  to_port                      = 8080
  referenced_security_group_id = aws_security_group.driver[0].id
}

# MIG packing pilot: each replica's vLLM listens on its own port (8001-8003); reachable from the driver security group only
resource "aws_vpc_security_group_egress_rule" "driver_to_worker_replicas" {
  count                        = local.driver_on ? 1 : 0
  security_group_id            = aws_security_group.driver[0].id
  description                  = "vLLM replicas on the worker (MIG pilot)"
  ip_protocol                  = "tcp"
  from_port                    = 8001
  to_port                      = 8003
  referenced_security_group_id = aws_security_group.worker.id
}

resource "aws_vpc_security_group_ingress_rule" "worker_replicas_from_driver" {
  count                        = local.driver_on ? 1 : 0
  security_group_id            = aws_security_group.worker.id
  description                  = "vLLM replicas (MIG pilot), from the driver security group only"
  ip_protocol                  = "tcp"
  from_port                    = 8001
  to_port                      = 8003
  referenced_security_group_id = aws_security_group.driver[0].id
}

# ---------- budget check: warns at plan time, never blocks ----------
locals {
  hours = var.expiry_minutes / 60
  worst_case_usd = (
    (var.enable_worker ? local.hours * (var.gpu_hourly_usd + 0.005) + var.root_volume_gb * 0.08 * local.hours / 730 : 0) +
    (local.driver_on ? local.hours * (var.driver_hourly_usd * (var.driver_instance_type == "t3.xlarge" ? 2 : 1) + 0.005) + var.driver_root_volume_gb * 0.08 * local.hours / 730 : 0) +
    (var.enable_worker ? var.s3_request_allowance_usd : 0)
  )
}

check "budget_target" {
  assert {
    condition     = local.worst_case_usd <= var.budget_target_usd
    error_message = "Worst-case estimate ${format("%.2f", local.worst_case_usd)} USD exceeds the ${var.budget_target_usd} USD TARGET (the ${var.budget_usd} USD ceiling is checked separately)."
  }
}

check "budget" {
  assert {
    condition     = local.worst_case_usd <= var.budget_usd
    error_message = "Worst-case estimate ${format("%.2f", local.worst_case_usd)} USD exceeds the ${var.budget_usd} USD budget (all instances run to the cutoff; third-party prices)."
  }
}

# the subnet EC2 actually chose must be in the intended VPC (checked after apply; also shown in `terraform output worker_subnet_id`)
data "aws_subnet" "placed" {
  count = var.enable_worker ? 1 : 0
  id    = aws_instance.worker[0].subnet_id
}

check "worker_in_intended_vpc" {
  assert {
    condition     = !var.enable_worker || data.aws_subnet.placed[0].vpc_id == var.vpc_id
    error_message = "The worker landed outside vpc_id: stop and terminate it."
  }
}
