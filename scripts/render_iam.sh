#!/bin/bash
# Render the IAM example documents with your values. Prints JSON to stdout; creates nothing in AWS.
#   MOE_LAB_BUCKET=<bucket> AWS_PROFILE=<profile> AWS_REGION=<region> scripts/render_iam.sh iam/moe-lab-ssm-session.example.json
# The account id is read from `aws sts get-caller-identity` unless ACCOUNT_ID is set.
set -euo pipefail
F=${1:?usage: render_iam.sh iam/<name>.example.json}
: "${MOE_LAB_BUCKET:?set MOE_LAB_BUCKET (see config.env.example)}"
REGION=${AWS_REGION:-us-east-1}
ACCOUNT_ID=${ACCOUNT_ID:-$(aws sts get-caller-identity --query Account --output text)}
sed -e "s/<ACCOUNT_ID>/$ACCOUNT_ID/g" -e "s/<REGION>/$REGION/g" -e "s/<BUCKET_NAME>/$MOE_LAB_BUCKET/g" "$F"
