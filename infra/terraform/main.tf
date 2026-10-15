# PLACEHOLDER ONLY — see root README.md Gap #13.
# This file intentionally does not define real cloud resources. Actual infra
# (VPC, managed Postgres/RDS with PostGIS, managed Redis, S3 buckets, EKS/GKE
# cluster, GPU node pool) is highly provider-specific (AWS vs GCP vs Azure)
# and a genuine multi-day-to-multi-week task on its own — decide your cloud
# provider first, then write this for real.

terraform {
  required_version = ">= 1.5"
}

# Example of the shape to fill in (AWS-flavored, NOT functional as-is):
# resource "aws_s3_bucket" "imagery_cache" {
#   bucket = "worldcereal-india-imagery-cache"
# }
