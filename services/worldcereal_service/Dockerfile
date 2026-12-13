FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
# CPU-only torch keeps the image small; the TempCNN is ~0.5M parameters.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY . .
# Model files are mounted at /models (see infra/docker-compose.yml):
#   /models/crop/tempcnn_{rabi,kharif}.pt
# Season crop model (crop_model.py): weights in /models/crop, and the training preprocessing code
# (scripts/training, mounted read-only) so serving uses exactly the training functions.
ENV WC_CROP_MODEL_DIR=/models/crop \
    WC_TRAINING_CODE=/training_code
ENV WORLDCEREAL_CACHE_DIR=/cache/worldcereal
EXPOSE 8004
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8004"]
