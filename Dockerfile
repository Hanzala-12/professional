FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock.txt ./requirements.lock.txt
RUN pip install --upgrade pip && pip install -r requirements.lock.txt

# Install torch-geometric dependencies (optional - for GNN models)
# RUN pip install torch-scatter torch-sparse torch-cluster torch-geometric

COPY . .

# Default: run smoke test if no data, otherwise run full pipeline
CMD ["bash", "scripts/reproduce.sh"]
