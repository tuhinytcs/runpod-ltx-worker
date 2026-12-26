FROM ghcr.io/astral-sh/uv:0.9.8 AS uv

FROM nvidia/cuda:13.2.0-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    LTX_MODEL_DIR=/runpod-volume/models/ltx-2.5 \
    HF_HOME=/runpod-volume/hf \
    PYTHONPATH=/app

COPY --from=uv /uv /uvx /usr/local/bin/

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        ffmpeg \
        gcc \
        git \
        python3 \
        python3-dev \
        python3-venv \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ARG LTX_COMMIT=c3a7efb18256cba2d76cc32f5b47811d7c9ad642
RUN git clone https://github.com/Lightricks/LTX-2.git /opt/LTX-2 \
    && git -C /opt/LTX-2 checkout "${LTX_COMMIT}" \
    && uv venv --python python3 /opt/ltx-venv \
    && printf 'nvidia-cudnn-cu13==9.20.0.48\n' > /tmp/uv-overrides.txt \
    && uv pip install --python /opt/ltx-venv/bin/python \
        --index-url https://download.pytorch.org/whl/cu132 \
        --extra-index-url https://pypi.org/simple \
        --override /tmp/uv-overrides.txt \
        torch==2.13.0 torchvision==0.28.0 \
        nvidia-cudnn-cu13==9.20.0.48 \
    && uv cache clean

RUN uv pip install --python /opt/ltx-venv/bin/python \
    --index-url https://download.pytorch.org/whl/test/cu132 \
    --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match \
    --override /tmp/uv-overrides.txt \
    torchaudio==2.11.1 \
    && uv cache clean

RUN /opt/ltx-venv/bin/python -c \
    "import torch, torchvision, torchaudio; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'torchaudio', torchaudio.__version__, 'CUDA', torch.version.cuda)"

RUN uv pip install --python /opt/ltx-venv/bin/python \
    --index-url https://pypi.org/simple \
    --override /tmp/uv-overrides.txt \
    /opt/LTX-2/packages/ltx-core \
    /opt/LTX-2/packages/ltx-pipelines \
    && uv cache clean

WORKDIR /app
COPY pyproject.toml ./
COPY worker ./worker
RUN uv pip install --python /opt/ltx-venv/bin/python --override /tmp/uv-overrides.txt . \
    && uv cache clean
RUN uv pip check --python /opt/ltx-venv/bin/python

ENV PATH="/opt/ltx-venv/bin:${PATH}"
ENTRYPOINT ["python", "-m", "worker.main"]
