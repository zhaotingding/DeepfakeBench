# Copyright@SCLBD
FROM python:3.10-slim-bookworm

LABEL maintainer="Deepfake"
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake libopenblas-dev liblapack-dev libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
COPY environment/requirements.txt environment/build-constraints.txt /opt/deepfakebench/
RUN python -m pip install --no-cache-dir "pip>=25.3" \
    && python -m pip install --no-cache-dir --index-url "$TORCH_INDEX_URL" torch==2.5.1 torchvision==0.20.1 \
    && python -m pip install --no-cache-dir --build-constraint /opt/deepfakebench/build-constraints.txt -r /opt/deepfakebench/requirements.txt \
    && python -m pip check

WORKDIR /app
ENV MODEL_NAME=deepfakebench
EXPOSE 6000
