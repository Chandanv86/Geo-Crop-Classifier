# GAP: this Dockerfile builds a CPU-only image. For real SAM2 throughput you
# need a CUDA base image (e.g. nvidia/cuda:12.1.0-runtime-ubuntu22.04) plus
# the matching torch build — see README.md Gap #5.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    gdal-bin libgdal-dev g++ git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8003
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8003"]
