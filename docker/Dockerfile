FROM ubuntu:24.04
ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake curl wget git unzip zip pkg-config rsync \
    sudo vim tmux htop swig \
    python3 python3-dev python3-venv python3-pip \
    libgl1-mesa-dev libosmesa6-dev libegl1-mesa-dev libegl-dev libopengl-dev \
    libglfw3-dev libglew-dev libx11-dev libxrandr-dev libxinerama-dev \
    libxcursor-dev libxi-dev \
    libtinyxml2-dev libeigen3-dev libgflags-dev libgoogle-glog-dev libglib2.0-dev \
    ffmpeg xvfb \
    && ln -s /usr/include/eigen3/Eigen /usr/include/Eigen \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /usr/local/bin/bazelisk \
      https://github.com/bazelbuild/bazelisk/releases/download/v1.27.0/bazelisk-linux-amd64 \
    && chmod +x /usr/local/bin/bazelisk \
    && ln -s /usr/local/bin/bazelisk /usr/local/bin/bazel

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH VIRTUAL_ENV=/opt/venv

RUN pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir \
      numpy==2.2.6 scipy==1.15.3 matplotlib==3.10.9 pandas==3.1.1 plotly==7.1.0 pyyaml==6.0.3 \
      gymnasium==1.3.0 gym==0.26.2 shimmy==2.0.1 stable-baselines3==2.9.0 tensorboard==2.21.0 \
      jax==0.5.3 jaxlib==0.5.3 flax==0.10.6 optax==0.2.8 \
      mujoco==3.11.0 envpool==1.2.8 pytest==9.2.0

WORKDIR /app
CMD ["bash"]
