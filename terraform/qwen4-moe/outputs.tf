output "shard_bucket" {
  value = aws_s3_bucket.shards.bucket
}

output "worker_security_group_id" {
  value = aws_security_group.worker.id
}

output "worker_subnet_id" {
  value = var.enable_worker ? aws_instance.worker[0].subnet_id : data.aws_subnet.worker.id
}

output "worker_instance_profile_arn" {
  value = data.aws_iam_instance_profile.worker.arn
}

output "worker_instance_id" {
  value = one(aws_instance.worker[*].id)
}

output "worker_private_ip" {
  value = one(aws_instance.worker[*].private_ip)
}

output "driver_private_ip" {
  value = one(aws_instance.driver[*].private_ip)
}

output "driver_instance_id" {
  value = one(aws_instance.driver[*].id)
}

output "worst_case_cost_usd" {
  description = "Estimate if every enabled instance runs to the cutoff (third-party prices)."
  value       = format("%.2f", local.worst_case_usd)
}

output "next_steps" {
  value = join("\n", compact([
    var.enable_worker ? "worker session : aws ssm start-session --target ${one(aws_instance.worker[*].id)}" : "worker not enabled: stage first (scripts/stage.sh), then apply with -var enable_worker=true -var lab_bundle_sha256=<sha>",
    local.driver_on ? "driver session : aws ssm start-session --target ${one(aws_instance.driver[*].id)}   then: sudo /opt/lab/run_experiments.sh cached-w W --chain-n 100 --concurrency 4  (runs detached; see docs/RUNBOOK_DRIVER.md)" : "",
  ]))
}
