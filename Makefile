SHELL          := /bin/bash
ROOT           := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
APP            := /app
IMAGE          ?= envpool:may
CONTAINER_NAME ?= ula-dev
BAZEL_VERSION  := 6.5.0
ENVPOOL        := third-party/envpool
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
	-e USE_BAZEL_VERSION=$(BAZEL_VERSION) \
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
# RL environment (envpool overlay): setup, build, install, smoke, run
# OWNER: agent A
# ---------------------------------------------------------------------------
# third-party/envpool stays pristine upstream in git; `setup` resets its tracked
# files to the pinned commit, applies patches/envpool/*.patch and copies the env
# headers from src/rl_env (the source of truth) into the envpool tree.
# build/install/smoke run inside the dev container (via $(call in_container,...)
# re-invoking the _env-* targets below).

ENV_PATCHES   := $(sort $(wildcard patches/envpool/*.patch))
RL_ENV_GYM    := quadruped_wbc.h quadruped_pd.h quadruped_domain_rand.h
RL_ENV_MUJOCO := mbc_interface.h wbc_logger.h
BAZEL_JOBS    ?= 6
BUILD_LOG     := $(APP)/data/build.log
WHEEL_DIR     := $(ENVPOOL)/bazel-bin/setup.runfiles/envpool/dist
SMOKE_SCRIPT  ?= src/training/env_step.py

.PHONY: setup sync-env build install smoke run _env-build _env-install

setup: ## Init submodules, reset third-party/envpool to its pinned commit, apply patches, sync src/rl_env
	git submodule update --init
	@pinned=$$(git ls-files -s $(ENVPOOL) | awk '{print $$2}'); \
	echo "Resetting $(ENVPOOL) tracked files to $$pinned"; \
	git -C $(ENVPOOL) reset -q --hard $$pinned
	@for p in $(ENV_PATCHES); do echo "Applying $$p"; git -C $(ENVPOOL) apply --whitespace=nowarn $(ROOT)/$$p || exit 1; done
	@# Bazel's @pip_requirements reads requirements.txt (gitignored upstream, see
	@# upstream's bazel-pip-requirement-release target).
	ln -sf requirements-release.txt $(ENVPOOL)/third_party/pip_requirements/requirements.txt
	@$(MAKE) --no-print-directory sync-env

sync-env: ## Copy src/rl_env/*.h into the envpool tree (picked up by build)
	rsync -c $(addprefix src/rl_env/,$(RL_ENV_GYM)) $(ENVPOOL)/envpool/mujoco/gym/
	rsync -c $(addprefix src/rl_env/,$(RL_ENV_MUJOCO)) $(ENVPOOL)/envpool/mujoco/

build: sync-env ## Build the envpool wheel with Bazel in the container (log: data/build.log, BAZEL_JOBS=6)
	$(call in_container,$(MAKE) --no-print-directory _env-build BAZEL_JOBS=$(BAZEL_JOBS))

_env-build:
	@mkdir -p $(dir $(BUILD_LOG))
	@echo "Building envpool wheel (jobs=$(BAZEL_JOBS)), log: $(BUILD_LOG)"
	@cd $(ENVPOOL) && USE_BAZEL_VERSION=$(BAZEL_VERSION) bazel run --config=release --jobs=$(BAZEL_JOBS) \
		//:setup -- bdist_wheel > $(BUILD_LOG) 2>&1 \
		|| { tail -n 40 $(BUILD_LOG); echo "Error: Bazel build failed, see $(BUILD_LOG)"; exit 1; }
	@echo "Build completed."

install: ## pip-install the built envpool wheel in the container
	$(call in_container,$(MAKE) --no-print-directory _env-install)

_env-install:
	@set -euo pipefail; \
	PY=$$(python3 -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")'); \
	PLATFORM=linux_$$(uname -m); \
	echo "Detected Python: $$PY, platform: $$PLATFORM"; \
	WHEEL=$$(ls -t $(WHEEL_DIR)/envpool-*-$$PY-$$PY-$$PLATFORM.whl 2>/dev/null | head -n 1); \
	if [ -z "$$WHEEL" ]; then \
	  echo "Error: no wheel for $$PY/$$PLATFORM in $(WHEEL_DIR). Available:"; \
	  ls $(WHEEL_DIR)/*.whl 2>/dev/null || true; \
	  exit 1; \
	fi; \
	echo "Installing wheel: $$WHEEL"; \
	pip3 uninstall -y envpool || true; \
	pip3 install "$$WHEEL"

smoke: ## Run src/training/env_step.py against the installed wheel (in the container)
	$(call in_container,mkdir -p $(APP)/data/current && python3 $(SMOKE_SCRIPT))

run: ## build + install + smoke, with timing (the old `make run`)
	@set -euo pipefail; \
	START=$$(date +%s); \
	fmt() { E=$$(( $$(date +%s) - START )); echo "$$((E/3600))h $$(((E%3600)/60))m $$((E%60))s"; }; \
	$(MAKE) --no-print-directory build; \
	$(MAKE) --no-print-directory install; \
	echo "Total build time: $$(fmt)"; \
	echo "Running example..."; \
	$(MAKE) --no-print-directory smoke; \
	echo "Total execution time: $$(fmt)"

# ---------------------------------------------------------------------------
# Controller (CMake) and experiments: controller, train
# OWNER: agent B
# ---------------------------------------------------------------------------

.PHONY: rtrobot controller train

rtrobot: ## Build third-party/rtrobot out-of-tree into build/rtrobot (host-native)
	cmake -S $(ROOT)/third-party/rtrobot -B $(ROOT)/build/rtrobot -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$(ROOT)/build/rtrobot/install
	cmake --build $(ROOT)/build/rtrobot -j4

controller: rtrobot ## Build src/controller natively on the host into build/controller (-j4), install bin/ lib/ into src/controller
	RTROBOT_DIR=$(ROOT)/third-party/rtrobot RTROBOT_BUILD_DIR=$(ROOT)/build/rtrobot cmake -S $(ROOT)/src/controller -B $(ROOT)/build/controller -DCMAKE_INSTALL_PREFIX=$(ROOT)/src/controller
	cmake --build $(ROOT)/build/controller -j4
	cmake --install $(ROOT)/build/controller

train: ## Run experiments/run_$(EXP).sh on the host, e.g. make train EXP=v9
	@if [ -z "$(EXP)" ]; then \
		echo "Usage: make train EXP=<name>   (runs experiments/run_<name>.sh)"; \
		echo "Available:"; ls experiments/run_*.sh 2>/dev/null | sed 's|experiments/run_||; s|\.sh$$||; s|^|  |'; \
		exit 1; \
	fi
	@test -f experiments/run_$(EXP).sh || { echo "experiments/run_$(EXP).sh not found"; exit 1; }
	bash experiments/run_$(EXP).sh
