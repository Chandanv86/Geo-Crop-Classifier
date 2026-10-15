#!/usr/bin/env bash
# One-shot local dev bootstrap. Does NOT download model checkpoints or set
# up cloud credentials — see README.md "Gaps" for those manual steps.
set -euo pipefail

echo "== Copying .env.example -> .env (edit it before continuing!) =="
if [ ! -f .env ]; then
  cp .env.example .env
fi

echo "== Building and starting docker-compose stack =="
cd infra
docker compose up --build -d postgres redis minio boundary_service imagery_service worldcereal_service

echo "== Done. Services that need a GPU/checkpoint (segmentation_service) were"
echo "   NOT started automatically — start it manually once SAM2's checkpoint"
echo "   is in place: docker compose up --build segmentation_service"
