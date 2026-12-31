# GPU training on NVIDIA cards from the V100 on (CUDA 12).
# Build with `make gpu-image`.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 \
  && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126
RUN pip install --no-cache-dir mujoco==3.11.0 mujoco-warp==3.11.0 stable-baselines3==2.9.0 \
  numpy==2.6.0 gymnasium==1.4.0 pytest \
  "https://github.com/NVIDIA/warp/releases/download/v1.19.0/warp_lang-1.19.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl"
