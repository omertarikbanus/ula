SHELL          := /bin/bash
ROOT           := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
APP            := /app
IMAGE          ?= ula:dev
CONTAINER_NAME ?= ula-dev
PLATFORM       ?=
DOCKER_PLATFORM = $(if $(PLATFORM),--platform $(PLATFORM))
DOCKER_GPU_FLAGS ?= #--gpus all -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all
EXTRA_DOCKER_RUN_ARGS ?=
EXEC_CMD       ?= /bin/bash
RUN_CMD        ?=
TTY_FLAGS      := $(shell [ -t 0 ] && echo -it || echo -i)
XAUTH_FILE     := $(shell test -n "$$XAUTHORITY" && echo "$$XAUTHORITY" || echo "/tmp/.Xauthority")

# The repository is mounted at /app.
DOCKER_RUN_FLAGS = $(DOCKER_PLATFORM) --network=host \
	-v $(ROOT):$(APP) \
	-v $(HOME)/.cache:/root/.cache \
	--shm-size=4gb \
	--name $(CONTAINER_NAME) \
	-e DISPLAY=$(DISPLAY) \
	-e QT_X11_NO_MITSHM=1 \
	-e XAUTHORITY=/tmp/.docker.xauth \
	-v /tmp/.X11-unix:/tmp/.X11-unix \
	$(if $(wildcard $(XAUTH_FILE)),-v $(XAUTH_FILE):/tmp/.docker.xauth) \
	$(DOCKER_GPU_FLAGS) $(EXTRA_DOCKER_RUN_ARGS)

# $(call in_container,<command>): run <command> from /app inside the dev container.
# Works both on the host (via docker exec into $(CONTAINER_NAME), start it with
# `make docker-up`) and from a shell already inside the container.
ifeq ($(wildcard /.dockerenv),)
in_container = docker exec $(CONTAINER_NAME) bash -lc "cd $(APP) && $(1)"
else
in_container = bash -lc "cd $(APP) && $(1)"
endif

.DEFAULT_GOAL := help

.PHONY: help
help: ## Show common Make targets
	@echo "Usage: make <target>"
	@echo ""
	@grep -E '^[a-zA-Z0-9_-]+:.*##' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*## "}; {printf "  %-22s %s\n", $$1, $$2}'

# ---------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------

.PHONY: docker-build docker-run docker-up docker-exec docker-exec-run docker-stop docker-rm docker-logs

docker-build: ## Build the dev image $(IMAGE) from docker/Dockerfile
	docker build $(DOCKER_PLATFORM) --network=host -t $(IMAGE) -f docker/Dockerfile docker

docker-run: ## Interactive disposable dev container (bash), repo mounted at /app
	docker run $(DOCKER_RUN_FLAGS) -it --rm $(IMAGE)

# data/ is created here so that it belongs to you: the container runs as root.
docker-up: ## Start the dev container detached (for docker-exec and the build targets)
	@mkdir -p $(ROOT)/data
	-docker rm -f $(CONTAINER_NAME) >/dev/null 2>&1 || true
	docker run $(DOCKER_RUN_FLAGS) -d --rm $(IMAGE) sleep infinity

docker-exec: ## Attach to the running container; override EXEC_CMD to run something else
	docker exec $(TTY_FLAGS) $(CONTAINER_NAME) $(EXEC_CMD)

docker-exec-run: ## Run RUN_CMD (bash -lc, from /app) inside the running container
	@if [ -z "$(RUN_CMD)" ]; then \
		echo "Set RUN_CMD, e.g. make docker-exec-run RUN_CMD='python3 -m pytest'"; \
		exit 1; \
	fi
	docker exec $(TTY_FLAGS) $(CONTAINER_NAME) bash -lc "cd $(APP) && $(RUN_CMD)"

docker-stop: ## Stop the dev container
	docker stop $(CONTAINER_NAME)

docker-rm: ## Force remove the dev container
	-docker rm -f $(CONTAINER_NAME) >/dev/null 2>&1 || true

docker-logs: ## Follow the dev container's logs
	docker logs -f $(CONTAINER_NAME)

# ---------------------------------------------------------------------------
# RL environment: build, install, smoke, run
# ---------------------------------------------------------------------------
# Bazel builds the ula_envs wheel (src/rl_env) against the unmodified EnvPool
# checkout in third-party/envpool; everything runs inside the dev container.

BAZEL_JOBS ?= 6

.PHONY: build install _install-wheel smoke run

build: ## Build the ula_envs wheel with Bazel in the container (BAZEL_JOBS=6)
	$(call in_container,bazel build --jobs=$(BAZEL_JOBS) //src/rl_env:wheel)

install: ## pip-install the built ula_envs wheel into the container's /opt/venv
	$(call in_container,make --no-print-directory _install-wheel)

# Runs inside the container (via install): ask Bazel for the wheel's path.
_install-wheel:
	@wheels=$$(bazel cquery --output=files //src/rl_env:wheel 2>/dev/null | grep '\.whl$$'); \
	test -n "$$wheels" || { echo 'no .whl in the //src/rl_env:wheel output; run make build' >&2; exit 1; }; \
	test $$(printf '%s\n' $$wheels | wc -l) -eq 1 || { echo "ambiguous wheel output: $$wheels" >&2; exit 1; }; \
	pip install --force-reinstall --no-deps $$wheels

smoke: ## Run src/training/env_step.py against the installed wheel (in the container)
	$(call in_container,mkdir -p data/current && python3 src/training/env_step.py)

run: ## build + install + smoke, with timing
	@set -euo pipefail; \
	START=$$(date +%s); \
	fmt() { E=$$(( $$(date +%s) - START )); echo "$$((E/3600))h $$(((E%3600)/60))m $$((E%60))s"; }; \
	$(MAKE) --no-print-directory build; \
	$(MAKE) --no-print-directory install; \
	echo "Total build time: $$(fmt)"; \
	$(MAKE) --no-print-directory smoke; \
	echo "Total execution time: $$(fmt)"

# ---------------------------------------------------------------------------
# Controller: build, install, test
# ---------------------------------------------------------------------------
# Bazel builds the simulation executable in the dev container (the
# same Ubuntu as the host, so they also run natively). The install target puts
# them next to the wrapper scripts in src/controller/bin, where the evaluation
# harness looks for them (it runs `bin/sim.sh`). The Go2 executables go there
# too; their DDS libraries go to src/controller/lib (the binaries' runpath is
# $ORIGIN/../lib) and LibTorch comes from the dev image's venv.

CONTROLLER_BIN := src/controller/bin
CONTROLLER_LIB := src/controller/lib
GO2_TARGETS    := //src/controller:go2robot //src/controller:go2bench //src/controller:go2probe

.PHONY: controller go2 loopback test cuda-check train

controller: ## Build the simulation with Bazel and install it with sim.sh into src/controller/bin
	$(call in_container,bazel build --jobs=$(BAZEL_JOBS) //src/controller:simulation)
	$(call in_container,install -D -m 0755 -t $(CONTROLLER_BIN) bazel-bin/src/controller/simulation src/controller/scripts/sim.sh)

go2: ## Build the Go2 executables (go2robot, go2bench, go2probe) and install them with their launchers into src/controller/bin
	$(call in_container,bazel build --jobs=$(BAZEL_JOBS) $(GO2_TARGETS))
	$(call in_container,install -D -m 0755 -t $(CONTROLLER_BIN) bazel-bin/src/controller/go2robot bazel-bin/src/controller/go2bench bazel-bin/src/controller/go2probe src/controller/scripts/go2*.sh)
	$(call in_container,install -D -m 0755 -t $(CONTROLLER_LIB) third-party/unitree_sdk2/thirdparty/lib/\$$(uname -m)/libddsc.so.0 third-party/unitree_sdk2/thirdparty/lib/\$$(uname -m)/libddscxx.so.0)

loopback: go2 ## Run the Go2 loopback stages 1-7 against the unitree_mujoco simulator (builds it; artefacts in data/loopback/)
	$(call in_container,bazel build --jobs=$(BAZEL_JOBS) @unitree_mujoco//:unitree_mujoco)
	$(call in_container,python3 evaluation/hardware/run_loopback.py --stage all)

test: ## Run all Bazel tests (controller C++ tests) in the container
	$(call in_container,bazel test --jobs=$(BAZEL_JOBS) //...)

CUDA_IMAGE ?= nvidia/cuda:12.6.3-devel-ubuntu24.04

# Eigen and tinyxml2 for nvcc, which runs in another container: the versions that Bazel uses.
# data/gpu is created here so that it belongs to you.
.PHONY: gpu-headers
gpu-headers:
	@mkdir -p data/gpu
	$(call in_container,bazel fetch @eigen//... @tinyxml2//...)
	$(call in_container,install -D -m 0644 -t data/gpu/tinyxml2 \$$(bazel info output_base)/external/*tinyxml2/tinyxml2.h \$$(bazel info output_base)/external/*tinyxml2/tinyxml2.cpp)
	$(call in_container,mkdir -p data/gpu/eigen && cp -rL \$$(bazel info output_base)/external/eigen+/Eigen data/gpu/eigen/)

cuda-check: gpu-headers ## Compile the shared control functions (include/control/core) with nvcc; needs no GPU
	docker run --rm -v $(ROOT):$(APP):ro -w $(APP) $(CUDA_IMAGE) \
		nvcc -std=c++17 --expt-relaxed-constexpr -Werror cross-execution-space-call --diag-suppress=20012 -DEIGEN_DONT_VECTORIZE \
		-I src/controller/include -I data/gpu/eigen -c src/controller/src/tests/core_on_gpu.cu -o /dev/null

# The robots of src/rl_env/gpu, for the GPU and (for tests) for the CPU.
# Architectures: 70 V100, 75 T4, 80 A100, 90 H100 and H200. Each takes most of a minute to build.
GPU_ARCHS    ?= 70 75 80 90
GPU_LIB_RUN   = docker run --rm -v $(ROOT):$(APP) -w $(APP) $(CUDA_IMAGE)
GPU_LIB_FLAGS = -std=c++17 -O3 -shared -DEIGEN_DONT_VECTORIZE -I src/controller/include -I src/controller -I data/gpu/eigen -I data/gpu/tinyxml2
GPU_LIB_SRC   = src/rl_env/gpu/batch.cu data/gpu/tinyxml2/tinyxml2.cpp

.PHONY: gpu-library gpu-library-cpu gpu-library-cuda gpu-image gpu-bundle kicks-bundle
gpu-library: gpu-headers ## Build the GPU environment's robot library into data/gpu (GPU_ARCHS="70 75 80 90")
	$(MAKE) --no-print-directory -j2 gpu-library-cpu gpu-library-cuda

gpu-library-cpu:
	$(GPU_LIB_RUN) g++ $(GPU_LIB_FLAGS) -march=x86-64-v3 -fopenmp -fPIC -x c++ $(GPU_LIB_SRC) -o data/gpu/libula_batch_cpu.so

gpu-library-cuda:
	$(GPU_LIB_RUN) nvcc $(GPU_LIB_FLAGS) --extended-lambda --expt-relaxed-constexpr --diag-suppress=20012 -Werror cross-execution-space-call \
		-Xcompiler -fPIC,-static-libstdc++,-static-libgcc --threads 3 $(foreach arch,$(GPU_ARCHS),-gencode arch=compute_$(arch),code=sm_$(arch)) \
		$(GPU_LIB_SRC) -o data/gpu/libula_batch.so

gpu-image: ## Build the image for GPU training (V100 and newer) from docker/gpu.Dockerfile
	docker build -t ula:gpu -f docker/gpu.Dockerfile docker

# The commit of what is packed, marked if something is not committed.
PACKED_COMMIT = $$(git rev-parse HEAD)$$(git diff --quiet HEAD || echo ' (dirty)')

gpu-bundle: ## Pack the GPU trainer and its libraries (from gpu-library) into data/gpu/ula-gpu.tgz; START=<run> adds its policy
	echo "$(PACKED_COMMIT)" > data/gpu/COMMIT
	tar -czf data/gpu/ula-gpu.tgz --exclude=__pycache__ data/gpu/COMMIT data/gpu/libula_batch.so data/gpu/libula_batch_cpu.so \
		src/rl_env/gpu src/training/gpu src/training/common src/training/rollout.py src/controller/config src/controller/models/go2 \
		$(if $(START),$(addprefix data/$(START)/quadruped_ppo_model,.zip _vecnormalize.pkl _manifest.json))

kicks-bundle: build ## Pack the kick test and the environments' wheel for experiments/ula-kicks.slurm into data/ula-kicks.tgz
	$(call in_container,cp -f \$$(bazel cquery --output=files //src/rl_env:wheel 2>/dev/null | grep whl) data/ula_envs.whl)
	echo "$(PACKED_COMMIT)" > data/COMMIT
	git ls-files evaluation src | tar -czf data/ula-kicks.tgz -T - data/ula_envs.whl data/COMMIT

# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

train: ## Run experiments/train.sh NAME=<run> ARGS="..." (e.g. ARGS="--total-timesteps 2048")
	@if [ -z "$(NAME)" ]; then \
		echo "Usage: make train NAME=<run> ARGS=\"[train.py args]\""; \
		echo "Writes output under data/<run>/ inside the container."; \
		exit 1; \
	fi
	CONTAINER_NAME=$(CONTAINER_NAME) bash experiments/train.sh $(NAME) $(ARGS)
