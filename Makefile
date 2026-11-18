SHELL          := /bin/bash
ROOT           := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
APP            := /app
IMAGE          ?= ula:dev
CONTAINER_NAME ?= ula-dev
DOCKER_GPU_FLAGS ?= #--gpus all -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all
EXTRA_DOCKER_RUN_ARGS ?=
NOTEBOOK_PORT  ?= 8888
JUPYTER_CMD    ?= jupyter lab
JUPYTER_ARGS   ?= --ip=0.0.0.0 --port=$(NOTEBOOK_PORT) --no-browser --allow-root --ServerApp.allow_remote_access=1 --ServerApp.token= --ServerApp.password=
EXEC_CMD       ?= /bin/bash
RUN_CMD        ?=
TTY_FLAGS      := $(shell [ -t 0 ] && echo -it || echo -i)
XAUTH_FILE     := $(shell test -n "$$XAUTHORITY" && echo "$$XAUTHORITY" || echo "/tmp/.Xauthority")

# ~/ula is mounted at /app. The image's entrypoint ignores commands, so every
# non-interactive run overrides it with --entrypoint.
DOCKER_RUN_FLAGS = --network=host \
	-v $(ROOT):$(APP) \
	-v $(HOME)/.cache:/root/.cache \
	-v /:/host \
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

.PHONY: docker-run docker-up docker-exec docker-exec-run docker-stop docker-rm docker-logs docker-run-jupyter docker-up-jupyter

docker-run: ## Interactive disposable dev container (bash), repo mounted at /app
	docker run $(DOCKER_RUN_FLAGS) -it --rm $(IMAGE)

docker-up: ## Start the dev container detached (for docker-exec and the build targets)
	-docker rm -f $(CONTAINER_NAME) >/dev/null 2>&1 || true
	docker run $(DOCKER_RUN_FLAGS) -d --rm --entrypoint sleep $(IMAGE) infinity

docker-exec: ## Attach to the running container; override EXEC_CMD to run something else
	docker exec $(TTY_FLAGS) $(CONTAINER_NAME) $(EXEC_CMD)

docker-exec-run: ## Run RUN_CMD (bash -lc, from /app) inside the running container
	@if [ -z "$(RUN_CMD)" ]; then \
		echo "Set RUN_CMD, e.g. make docker-exec-run RUN_CMD='python3 -m pytest'"; \
		exit 1; \
	fi
	docker exec $(TTY_FLAGS) $(CONTAINER_NAME) bash -lc "cd $(APP) && $(RUN_CMD)"

docker-run-jupyter: ## Disposable container running Jupyter Lab on NOTEBOOK_PORT
	docker run $(DOCKER_RUN_FLAGS) -it --rm --entrypoint bash $(IMAGE) -lc "cd $(APP) && $(JUPYTER_CMD) $(JUPYTER_ARGS)"

docker-up-jupyter: ## Detached container running Jupyter Lab on NOTEBOOK_PORT
	-docker rm -f $(CONTAINER_NAME) >/dev/null 2>&1 || true
	docker run $(DOCKER_RUN_FLAGS) -d --rm --entrypoint bash $(IMAGE) -lc "cd $(APP) && $(JUPYTER_CMD) $(JUPYTER_ARGS)"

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
ENV_WHEEL  := bazel-bin/src/rl_env/ula_envs-0.1.0-cp312-cp312-linux_x86_64.whl

.PHONY: build install smoke run

build: ## Build the ula_envs wheel with Bazel in the container (BAZEL_JOBS=6)
	$(call in_container,bazel build --jobs=$(BAZEL_JOBS) //src/rl_env:wheel)

install: ## pip-install the built ula_envs wheel into the container's /opt/venv
	$(call in_container,pip install --force-reinstall --no-deps $(ENV_WHEEL))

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
# harness looks for them (it runs `bin/sim.sh`).

CONTROLLER_BIN := src/controller/bin

.PHONY: controller test train

controller: ## Build simulation + robot with Bazel and install them with sim.sh/robot.sh into src/controller/bin
	$(call in_container,bazel build --jobs=$(BAZEL_JOBS) //src/controller:simulation //src/controller:robot)
	$(call in_container,install -D -m 0755 -t $(CONTROLLER_BIN) bazel-bin/src/controller/simulation bazel-bin/src/controller/robot src/controller/scripts/sim.sh src/controller/scripts/robot.sh)

test: ## Run all Bazel tests (controller C++ tests) in the container
	$(call in_container,bazel test --jobs=$(BAZEL_JOBS) //...)

# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

train: ## Run experiments/run_$(EXP).sh on the host, e.g. make train EXP=v9
	@if [ -z "$(EXP)" ]; then \
		echo "Usage: make train EXP=<name>   (runs experiments/run_<name>.sh)"; \
		echo "Available:"; ls experiments/run_*.sh 2>/dev/null | sed 's|experiments/run_||; s|\.sh$$||; s|^|  |'; \
		exit 1; \
	fi
	@test -f experiments/run_$(EXP).sh || { echo "experiments/run_$(EXP).sh not found"; exit 1; }
	bash experiments/run_$(EXP).sh
