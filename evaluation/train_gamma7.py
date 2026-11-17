"""Gamma5's recipe, rebuilt from scratch, with the one thing it never had:
a disturbance ceiling that grows.

gamma5_stage2 was trained from scratch for 30M steps -- 20M at 1e-5 then 10M at
1e-6 -- against a fixed 100 N per-axis box sampler (20 N.s per axis at the 0.2 s
pulse), a push every 0.8 s for the whole episode, randomised walking speed, and
no curriculum whatsoever. Measured directly it beats the WBIC baseline in all
six directions, despite training at roughly a quarter of the impulse it is
tested at.

This run holds every one of those choices fixed and changes exactly one thing:
the ceiling starts low and ratchets up while the policy keeps coping. If a
ramped ceiling beats a fixed one under otherwise identical conditions, the
curriculum idea earns its place. If it does not, gamma5's plain recipe is the
thing to defend.

Progress signal: with the box sampler every episode lands in the "noforce" bin
(that bin keys off the cardinal sampler's direction, which the box sampler never
sets), so `rollout/recovery_noforce` is simply the overall episode survival
rate. That is the right signal here -- there are no per-direction pushes to
attribute, by construction.

Run on the host. Training is serialized under the simulator lock.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # ula/ repo root (host side of /app)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "controller"))  # simulator_lock.py
from simulator_lock import SimulatorLock

# Gamma5's own ceiling was a flat 100 N/axis. Start well under it so a cold
# start spends its early steps inside what it can actually survive, and allow
# it past 100 so the run can answer whether Gamma5 was leaving headroom on the
# table rather than only whether it can be matched.
START_FORCE_N = 40.0
CAP_FORCE_N = 160.0
UP_AT, DOWN_AT = 0.80, 0.50
UP_FACTOR, DOWN_FACTOR = 1.25, 0.85

# name, blocks, steps_per_block, learning_rate, curriculum_active
# 20M at 1e-5 then 10M at 1e-6, matching Gamma5's split and total budget. The
# settle stage freezes the ceiling: Gamma5's second stage existed to consolidate
# at a lower rate, and moving the task underneath it would confound that.
STAGES = [
    ("explore", 10, 2_000_000, "1e-5", True),
    ("settle", 2, 5_000_000, "1e-6", False),
]


def host_path(path):
    return ROOT / Path(path).relative_to("/app")


def container_path(path):
    return "/app/" + str(Path(path).resolve().relative_to(ROOT))


def copy_policy(source, destination):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    shutil.copy2(source.with_name(source.stem + "_vecnormalize.pkl"),
                 destination.with_name(destination.stem + "_vecnormalize.pkl"))


def survival_rate(progress_csv):
    """Overall episode survival over the back half of the block."""
    rows = list(csv.DictReader(progress_csv.open()))
    total = success = 0.0
    for row in rows[len(rows) // 2:]:
        n = float(row.get("rollout/episodes_noforce") or 0)
        rate = float(row.get("rollout/recovery_noforce") or 0)
        total += n
        success += n * rate
    return (success / total if total else None), total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--config", default="/app/src/controller/config/robots/sim/envpool_train_Gamma5.toml",
                    help="Gamma5's own overlay: same pulse cadence, frame, speed "
                         "distribution and spawn noise. Only the ceiling is overridden.")
    args = ap.parse_args()
    output = Path(args.output).resolve()
    container_path(output)
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    output.mkdir(parents=True)

    force_n = START_FORCE_N
    state = {"recipe": "gamma5 from scratch + ramped disturbance ceiling",
             "config": args.config, "seed": args.seed,
             "start_force_N": START_FORCE_N, "cap_force_N": CAP_FORCE_N,
             "stages": [{"name": s[0], "blocks": s[1], "steps": s[2],
                         "learning_rate": s[3], "curriculum": s[4]} for s in STAGES],
             "blocks": [], "status": "running"}

    def save():
        (output / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    save()

    index = 0
    previous = None
    for stage_name, blocks, steps, learning_rate, curriculum in STAGES:
        print(f"STAGE {stage_name}: {blocks} x {steps} steps @ LR {learning_rate}, "
              f"curriculum={'on' if curriculum else 'frozen'}", flush=True)
        for _ in range(blocks):
            index += 1
            block = output / f"block_{index:02d}"
            block.mkdir(parents=True, exist_ok=True)
            model_path = block / "model.zip"
            if previous is None:
                mode = "--force-new"      # cold start: this is the point of the run
            else:
                copy_policy(previous, model_path)
                mode = "--continue-training"
            command = [
                "docker", "exec", "-w", "/app", "ula-dev", "python3", "-u",
                "src/training/train.py",
                "--sim-config-path", args.config,
                "--model-save-path", container_path(model_path.with_suffix("")),
                "--tb-log-dir", container_path(block / "tb"),
                "--total-timesteps", str(steps), "--checkpoint-freq", str(steps),
                mode,
                # Gamma5's optimiser settings, unchanged.
                "--adaptive-lr", "0", "--target-kl", "0.01",
                "--learning-rate", learning_rate,
                # Gamma5 predates the std clamp; bound it rather than repeat
                # Gamma4's entropy divergence, which is a known failure of this
                # codebase and not part of what is being tested.
                "--std-min", "0.05", "--std-max", "0.30",
                "--max-episode-steps", "1000", "--eval-episodes", "0",
                "--seed", str(args.seed + index),
                "--force-seed", str(2000 + args.seed + index),
                "--force-max", f"{force_n},{force_n},{force_n}",
            ]
            record = {"block": index, "stage": stage_name, "force_max_N": force_n,
                      "impulse_per_axis_Ns": round(force_n * 0.2, 2),
                      "learning_rate": learning_rate, "steps": steps, "command": command}
            print(f"TRAIN block {index} [{stage_name}]: force_max={force_n} N "
                  f"({force_n * 0.2:.0f} N.s/axis), LR {learning_rate}", flush=True)
            with SimulatorLock(purpose="gamma5-recipe curriculum run", command=tuple(command)):
                with (block / "train.log").open("w") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            rate, n = survival_rate(block / "tb/progress.csv")
            record["survival"], record["episodes"] = rate, n
            previous = model_path
            if curriculum and rate is not None and n >= 25:
                factor = (UP_FACTOR if rate > UP_AT else
                          DOWN_FACTOR if rate < DOWN_AT else 1.0)
                force_n = round(min(CAP_FORCE_N, max(10.0, force_n * factor)), 1)
            record["next_force_max_N"] = force_n
            state["blocks"].append(record)
            save()
            print(f"  survival {rate:.0%} over {n:.0f} episodes -> next ceiling "
                  f"{force_n} N ({force_n * 0.2:.0f} N.s/axis)", flush=True)

    copy_policy(previous, output / "final_model.zip")
    state["status"] = "complete"
    state["total_steps"] = sum(b["steps"] for b in state["blocks"])
    save()
    print(f"Completed {state['total_steps']} steps; final: {output / 'final_model.zip'}",
          flush=True)


if __name__ == "__main__":
    main()
