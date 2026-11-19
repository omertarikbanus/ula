SHELL          := /bin/bash
ROOT           := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
APP            := /app
IMAGE          ?= ula:dev
CONTAINER_NAME ?= ula-dev
PLATFORM       ?=
DOCKER_PLATFORM = $(if $(PLATFORM),--platform $(PLATFORM))
DOCKER_GPU_FLAGS ?= #--gpus all -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all
EXTRA_DOCKER_RUN_ARGS ?=
NOTEBOOK_PORT  ?= 8888
JUPYTER_CMD    ?= jupyter lab
JUPYTER_ARGS   ?= --ip=0.0.0.0 --port=$(NOTEBOOK_PORT) --no-browser --allow-root --ServerApp.allow_remote_access=1 --ServerApp.token= --ServerApp.password=
EXEC_CMD       ?= /bin/bash
RUN_CMD        ?=
TTY_FLAGS      := $(shell [ -t 0 ] && echo -it || echo -i)
XAUTH_FILE     := $(shell test -n "$$XAUTHORITY" && echo "$$XAUTHORITY" || echo "/tmp/.Xauthority")

# ~/ula is mounted at /app.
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

.PHONY: docker-build docker-run docker-up docker-exec docker-exec-run docker-stop docker-rm docker-logs docker-run-jupyter docker-up-jupyter

docker-build: ## Build the dev image $(IMAGE) from docker/Dockerfile
	docker build $(DOCKER_PLATFORM) --network=host -t $(IMAGE) -f docker/Dockerfile docker

docker-run: ## Interactive disposable dev container (bash), repo mounted at /app
	docker run $(DOCKER_RUN_FLAGS) -it --rm $(IMAGE)

docker-up: ## Start the dev container detached (for docker-exec and the build targets)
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

docker-run-jupyter: ## Disposable container running Jupyter Lab on NOTEBOOK_PORT
	docker run $(DOCKER_RUN_FLAGS) -it --rm $(IMAGE) bash -lc "cd $(APP) && $(JUPYTER_CMD) $(JUPYTER_ARGS)"

docker-up-jupyter: ## Detached container running Jupyter Lab on NOTEBOOK_PORT
	-docker rm -f $(CONTAINER_NAME) >/dev/null 2>&1 || true
	docker run $(DOCKER_RUN_FLAGS) -d --rm $(IMAGE) bash -lc "cd $(APP) && $(JUPYTER_CMD) $(JUPYTER_ARGS)"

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
# Bazel builds the simulation and robot executables in the dev container (the
# same Ubuntu as the host, so they also run natively). The install target puts
# them next to the wrapper scripts in src/controller/bin, where the evaluation
# harness looks for them (it runs `bin/sim.sh`). The Go2 executables go there
# too; their DDS libraries go to src/controller/lib (the binaries' runpath is
# $ORIGIN/../lib) and LibTorch comes from the dev image's venv.

CONTROLLER_BIN := src/controller/bin
CONTROLLER_LIB := src/controller/lib
GO2_TARGETS    := //src/controller:go2robot //src/controller:go2bench //src/controller:go2probe

.PHONY: controller go2 loopback test train

controller: ## Build simulation + robot with Bazel and install them with sim.sh/robot.sh into src/controller/bin
	$(call in_container,bazel build --jobs=$(BAZEL_JOBS) //src/controller:simulation //src/controller:robot)
	$(call in_container,install -D -m 0755 -t $(CONTROLLER_BIN) bazel-bin/src/controller/simulation bazel-bin/src/controller/robot src/controller/scripts/sim.sh src/controller/scripts/robot.sh)

go2: ## Build the Go2 executables (go2robot, go2bench, go2probe) and install them with their launchers into src/controller/bin
	$(call in_container,bazel build --jobs=$(BAZEL_JOBS) $(GO2_TARGETS))
	$(call in_container,install -D -m 0755 -t $(CONTROLLER_BIN) bazel-bin/src/controller/go2robot bazel-bin/src/controller/go2bench bazel-bin/src/controller/go2probe src/controller/scripts/go2*.sh)
	$(call in_container,install -D -m 0755 -t $(CONTROLLER_LIB) third-party/unitree_sdk2/thirdparty/lib/\$$(uname -m)/libddsc.so.0 third-party/unitree_sdk2/thirdparty/lib/\$$(uname -m)/libddscxx.so.0)

loopback: go2 ## Run the Go2 loopback stages 1-7 against the unitree_mujoco simulator (builds it; artefacts in data/loopback/)
	$(call in_container,bazel build --jobs=$(BAZEL_JOBS) @unitree_mujoco//:unitree_mujoco)
	$(call in_container,python3 evaluation/hardware/run_loopback.py --stage all)

test: ## Run all Bazel tests (controller C++ tests) in the container
	$(call in_container,bazel test --jobs=$(BAZEL_JOBS) //...)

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
