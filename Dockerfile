# Dockerfile (CPU) — production-tuned for speech_to_cases pipeline
FROM python:3.11-slim

LABEL maintainer="you <you@example.com>" \
      description="Clinical speech-to-cases pipeline: ASR -> segmentation -> structuring -> summarization (CPU)"

ENV DEBIAN_FRONTEND=noninteractive

# System deps
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ffmpeg \
      libsndfile1 \
      build-essential \
      python3-dev \
      git \
      ca-certificates \
      curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# -------------------------------
# Python dependencies
# -------------------------------
# 1) CPU-only PyTorch
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# 2) Core libs for pipeline
RUN pip install --no-cache-dir \
      openai-whisper \
      pydub \
      soundfile \
      webrtcvad \
      sentence-transformers \
      transformers \
      huggingface_hub \
      datasets \
      sentencepiece \
      accelerate \
      pandas \
      openpyxl \
      scikit-learn \
 && rm -rf /root/.cache/pip

# Copy source
COPY . /app

# -------------------------------
# Non-root user + cache + dirs
# -------------------------------
RUN useradd --create-home --shell /bin/bash appuser \
 && mkdir -p /home/appuser/.cache/whisper \
 && mkdir -p /home/appuser/.cache/huggingface \
 && mkdir -p /app/uploads \
 && mkdir -p /app/pipeline_outputs \
 && chown -R appuser:appuser /home/appuser/.cache /app

USER appuser

# HF + cache env
ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/home/appuser/.cache/huggingface \
    XDG_CACHE_HOME=/home/appuser/.cache

WORKDIR /app

# Default command (you typically override this on docker run)
# Example override:
#   docker run --rm -it -v "${PWD}:/app" -w /app speech_to_cases \
#     python Pipeline/pipeline.py "uploads/patient sample 1.wav" --out-dir pipeline_outputs
CMD ["python", "Pipeline/pipeline.py", "uploads/sample_call.wav"]
