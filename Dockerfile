# Dockerfile for Fast Anima DiT LoRA Training on Vast.ai
# Image: ghcr.io/ruwwww/anima-fastpath:latest
FROM vastai/pytorch:latest

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TORCHINDUCTOR_CACHE_DIR=/workspace/.cache/torchinductor \
    TRITON_CACHE_DIR=/workspace/.cache/triton \
    PYTHONPATH=/mnt/data/finetune-anima/sd-scripts

# 1. System packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    rsync \
    tmux \
    wget \
    curl \
    git \
    openssh-client \
    openssh-server \
    && rm -rf /var/lib/apt/lists/*

# 2. Python ML & training dependencies pre-installed
RUN pip install --no-cache-dir \
    torchvision \
    opencv-python-headless \
    ftfy \
    sentencepiece \
    accelerate \
    transformers \
    diffusers \
    prodigyopt \
    toml \
    voluptuous \
    einops \
    rich \
    safetensors \
    imagesize \
    bitsandbytes \
    huggingface_hub

# 3. Path compatibility symlinks and workspace layout
RUN mkdir -p /workspace/finetune-anima/models \
             /workspace/finetune-anima/output_lora \
             /workspace/models/text_encoders \
             /workspace/ComfyUI/models/diffusion_models \
             /workspace/ComfyUI/models/vae \
             /workspace/.cache/torchinductor \
             /workspace/.cache/triton \
             /mnt/data \
             /home/kuroko/ComfyUI/models \
             /opt/anima-fastpath \
    && ln -sfn /workspace/finetune-anima /mnt/data/finetune-anima \
    && ln -sfn /workspace/models /mnt/data/models \
    && ln -sfn /workspace/ComfyUI /home/kuroko/ComfyUI \
    && echo "anima-fastpath-ready" > /opt/anima-fastpath/READY

WORKDIR /workspace/finetune-anima
CMD ["/bin/bash"]
