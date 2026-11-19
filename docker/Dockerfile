FROM ubuntu:24.04
ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl wget git unzip pkg-config \
    sudo vim tmux htop swig \
    python3 python3-venv python3-pip \
    libgl1-mesa-dev libosmesa6-dev libegl1-mesa-dev libegl-dev libopengl-dev \
    libglfw3-dev libx11-dev libxrandr-dev libxinerama-dev \
    libxcursor-dev libxi-dev \
    ffmpeg xvfb \
    && rm -rf /var/lib/apt/lists/*

# TARGETARCH is set by BuildKit (amd64, or arm64 for --platform linux/arm64).
ARG TARGETARCH
RUN curl -fsSL -o /usr/local/bin/bazelisk \
      https://github.com/bazelbuild/bazelisk/releases/download/v1.27.0/bazelisk-linux-${TARGETARCH} \
    && chmod +x /usr/local/bin/bazelisk \
    && ln -s /usr/local/bin/bazelisk /usr/local/bin/bazel

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH VIRTUAL_ENV=/opt/venv

RUN pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir \
      numpy==2.2.6 scipy==1.15.3 matplotlib==3.10.9 pandas==3.1.1 plotly==7.1.0 pyyaml==6.0.3 \
      gymnasium==1.3.0 gym==0.26.2 shimmy==2.0.1 stable-baselines3==2.9.0 tensorboard==2.21.0 \
      jax==0.5.3 jaxlib==0.5.3 flax==0.10.6 optax==0.2.8 \
      envpool==1.2.8 pytest==9.2.0

# The arm64 torch wheel bundles BLAS and Arm Compute libraries needed by its
# shared objects. Make those indirect dependencies visible to C++ consumers.
RUN if [ "$TARGETARCH" = arm64 ]; then \
      python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("torch").origin).parent / "lib")' \
        > /etc/ld.so.conf.d/ula-torch.conf && ldconfig; \
    fi

WORKDIR /app
CMD ["bash"]
