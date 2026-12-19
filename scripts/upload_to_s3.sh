#!/usr/bin/env bash
# Copy trained models and website data from your laptop to the deployed S3 bucket.
# Usage: ./scripts/upload_to_s3.sh <bucket-name>
set -euo pipefail
BUCKET="${1:?usage: $0 <bucket-name>}"

aws s3 sync data/models "s3://${BUCKET}/models"
aws s3 sync frontend/data "s3://${BUCKET}/site-data" --exclude ".gitkeep"
echo "Uploaded models and site data to s3://${BUCKET}"
