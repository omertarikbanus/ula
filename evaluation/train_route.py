"""Run the phased six-direction continuation defined in PHASES.

Blocks train in order: a "rejection" phase of dense impulse trains, then an
"impulse" phase of one push per episode matching the evaluation protocol. Each
block trains, screens six directions, and ratchets its phase's per-direction
ceilings from that block's training recovery rates.

Run on the host after `run.py select`. Training and evaluation are serialized.
Each block has its own model, normalization, config manifest and logs, and every
block checkpoint is kept: the between-block screen is a tripwire, not a
selector, so the choice between checkpoints is made afterwards on a full ladder.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # ula/ repo root (host side of /app)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src" / "controller"))  # simulator_lock.py
from simulator_lock import SimulatorLock
from core import results as R  # noqa: E402

DIRS = ["fwd", "back", "left", "right", "up", "down"]
TARGETS = [55., 70., 25., 25., 45., 95.]

# Two training phases, run in order.
#
# "rejection" is a train of impulses: a fresh direction and magnitude every
# off_duration seconds, so one episode carries roughly a dozen pushes instead of
# one. That is the cheap way to buy disturbance exposure -- at 0.8 s spacing it
# is about 7x the pushes per environment step -- and episodes stay long because
# an episode reset rebuilds every control module, so the cost is amortised over
# more pushes. Ceilings start low: the robot is usually still recovering when
# the next push lands, so the effective difficulty is well above the nominal
# impulse.
#
# "impulse" is the benchmark task itself: one 0.2 s push per episode, scored
# over the 5.5 s recovery window the evaluation uses, at ceilings drawn from the
# measured J50. It runs last because a policy tuned only for continuous
# buffeting is not necessarily the one that best survives a single large hit.
#
# The recovery thresholds differ by phase on purpose: "survived the episode"
# means surviving a dozen pushes under "rejection" and exactly one under
# "impulse", so a single number would not mean the same thing in both.
# ceiling_scale sets where a phase starts; cap_scale sets how far its ratchet
# may climb, both as multiples of the reference (J50-derived) ceilings. The
# rejection phase starts below the single-push boundary but may ratchet all the
# way up to it: measured at 0.45x, recovery was 1.00 in all six directions with
# ~7 pushes per episode, so repeated pushes compound difficulty far less than
# assumed, and a cap scaled down alongside the start left the ratchet nowhere to
# go. Let it find its own level instead of pinning it at a guess.
# per_direction says whether a block's recovery rates can be attributed to one
# direction. Under "impulse" each episode carries exactly one push, so they can.
# Under "rejection" an episode carries roughly a dozen pushes spanning about four
# distinct directions, and VecMonitor reports only the last window's draw -- so
# every bin, including "noforce", is labelled by whichever direction happened to
# come last and measures mixed buffeting either way. Attributing that to a
# direction would ratchet on a label that does not mean what it says, so the
# rejection phase moves all six ceilings together on the pooled rate instead.
PHASES = [
    # name, blocks, off_duration_s, ceiling_scale, cap_scale, episode_steps, up/down, per_direction
    ("rejection", 2, 0.8, 0.75, 1.00, 1550, 0.70, 0.40, False),
    ("impulse", 3, 100.0, 1.00, 1.00, 800, 0.80, 0.50, True),
]

# A no-force phase is deliberately absent: this route continues from a policy
# that already screens at 100% no-force survival, so a block of it would re-learn
# what the policy can do. The 20% no-force episodes the sampler draws in every
# block are what prevent that from decaying. Train from scratch and phase 1 of
# the plan becomes a real block.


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


def recovery_rates(path):
    rows = list(csv.DictReader(path.open()))
    rates = {}
    # Use the final half of the block; weight by actual episode counts.
    for direction in ["noforce"] + DIRS:
        total = success = 0.0
        for row in rows[len(rows)//2:]:
            n = float(row.get("rollout/episodes_" + direction) or 0)
            rate = float(row.get("rollout/recovery_" + direction) or 0)
            total += n
            success += n * rate
        rates[direction] = {"n": total, "success": success / total if total else None}
    return rates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection-run", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--steps-per-block", type=int, default=1_000_000)
    ap.add_argument("--start-model", default=None, metavar="NAME=/app/path/model.zip",
                    help="Resume from this policy instead of the selection winner.")
    ap.add_argument("--eval-runs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    output = Path(args.output).resolve()
    # Fail before copying anything if the destination is outside the mount.
    container_path(output)
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    selection = json.loads((R.RESULTS_DIR / args.selection_run / "selection.json").read_text())
    if not selection.get("selected"):
        raise RuntimeError("No candidate passed the noforce screen")
    best = next(x for x in selection["candidates"] if x["name"] == selection["selected"])
    if args.start_model:
        name, model = args.start_model.split("=", 1)
        # Ceilings and caps still come from the selection winner's screen: they
        # describe where the failure boundary sits, and a resumed policy is a
        # continuation of that same one.
        current = {"name": name, "model": model}
    else:
        current = best
    baseline = {r["direction"]: float(r["J50_Ns"])
                for r in csv.DictReader(Path(selection["baseline"]).open())}
    ceilings = []
    for direction in DIRS:
        # Start each ceiling at the screened J50 -- the impulse this policy
        # survives half the time -- so the sampler's [0.5, 1.0] band straddles
        # the failure boundary from block 1. The highest >=80% rung sits far
        # below it on this coarse grid (gamma5_stage2 fwd: 24 N.s against a J50
        # near 44) and would burn blocks ratcheting up through pushes the policy
        # already survives every time.
        estimate = best["directions"][direction]["screen_J50_ratio"] * baseline[direction]
        ceilings.append(round(max(1., estimate), 2))
    # TARGETS say where extra robustness stops being worth training capacity, so
    # they cap the ratchet -- but never below where the policy already is, or a
    # direction that beat its target would be trained easier than it can handle
    # and be free to drift back down.
    caps = [max(target, ceiling) for target, ceiling in zip(TARGETS, ceilings)]
    output.mkdir(parents=True)
    reference_ceilings, reference_caps = ceilings, caps
    total_blocks = sum(phase[1] for phase in PHASES)
    state = {"selection_run": args.selection_run, "initial": best,
             "started_from": current["model"],
             "reference_ceilings_Ns": reference_ceilings, "ceiling_caps_Ns": reference_caps,
             "phases": [{"name": p[0], "blocks": p[1], "off_duration_s": p[2],
                         "ceiling_scale": p[3], "cap_scale": p[4],
                         "episode_steps": p[5], "per_direction_ratchet": p[8]}
                        for p in PHASES],
             "blocks": [], "status": "running"}
    def save():
        (output / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    save()
    index = 0
    for (phase_name, phase_blocks, off_duration, scale, cap_scale,
         episode_steps, up_at, down_at, per_direction) in PHASES:
        # Each phase ratchets its own ceilings from its own recovery rates,
        # so the scaled-down rejection levels never leak into the impulse
        # phase, and 'survived the episode' keeps one meaning within a phase.
        ceilings = [round(max(1., scale * c), 2) for c in reference_ceilings]
        caps = [round(max(1., cap_scale * c), 2) for c in reference_caps]
        print(f'PHASE {phase_name}: {phase_blocks} blocks, push every {off_duration} s, '
              f'{episode_steps}-step episodes, ceilings={ceilings}', flush=True)
        for _ in range(phase_blocks):
            index += 1
            block = output / f"block_{index:02d}"
            model_path = block / "model.zip"
            copy_policy(host_path(current["model"]), model_path)
            command = ["docker", "exec", "-w", "/app", "ula-dev", "python3", "-u", "src/training/train.py",
                "--sim-config-path", "/app/src/controller/config/robots/sim/envpool_train_Gamma6.toml",
                "--model-save-path", container_path(model_path.with_suffix("")),
                "--tb-log-dir", container_path(block / "tb"),
                "--total-timesteps", str(args.steps_per_block), "--checkpoint-freq", str(args.steps_per_block),
                "--continue-training", "--adaptive-lr", "0", "--learning-rate", "1e-5", "--target-kl", "0.01",
                "--ent-coef", "0.001", "--std-min", "0.05", "--std-max", "0.30",
                # Set by the phase. The impulse phase uses 8.0 s: onset lands by
                # ~2.0 s, the pulse is 0.2 s and the evaluation scores 5.5 s of
                # recovery, so the episode ends once the protocol is covered and
                # rollout/recovery_* is directly comparable to eval survival. The
                # rejection phase keeps long episodes instead, because a reset
                # rebuilds every control module and there are many pushes to
                # amortise that over.
                "--max-episode-steps", str(episode_steps), "--eval-episodes", "0",
                "--force-off-duration", str(off_duration),
                "--seed", str(args.seed + index), "--force-seed", str(1000 + args.seed + index),
                "--force-impulses", ",".join(str(x) for x in ceilings)]
            record = {"block": index, "phase": phase_name, "from": current["model"],
                       "ceilings_Ns": ceilings.copy(), "off_duration_s": off_duration,
                       "episode_steps": episode_steps, "command": command}
            print(f"TRAIN block {index}/{total_blocks} [{phase_name}]: ceilings={ceilings}", flush=True)
            with SimulatorLock(purpose="six-direction training continuation", command=tuple(command)):
                with (block / "train.log").open("w") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            progress = list(csv.DictReader((block / "tb/progress.csv").open()))
            record["steps"] = int(progress[-1]["time/total_timesteps"])
            record["recovery_rates"] = rates = recovery_rates(block / "tb/progress.csv")
            evaluation = output.name + f"_block_{index:02d}"
            cmd = [sys.executable, "-u", str(HERE / "run.py"), "select", "--candidate",
                   f"block_{index:02d}={container_path(model_path)}", "--runs", str(args.eval_runs),
                   "--run-dir", evaluation]
            with (block / "evaluation.log").open("w") as log:
                subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, check=True)
            result = json.loads((R.RESULTS_DIR / evaluation / "selection.json").read_text())["candidates"][0]
            record["evaluation"] = result
            # This screen is 16 episodes on a 3-rung ladder. Bootstrapping its own
            # rungs puts the 95% CI on a direction's ratio near +/-0.2 -- several
            # times the effect one 1M-step block at LR 1e-5 produces -- and left and
            # right are censored (every rung stays above 50% survival), so they
            # cannot move at all. Block 1 was rejected on a two-episode difference
            # at a single rung, from a ladder that was itself non-monotone. Gating
            # on it would discard real training on measurement noise, so it is
            # recorded and not obeyed: the chain always continues, and the choice
            # between checkpoints is made once at the end, on a proper ladder.
            # Only losing no-force stability is unambiguous enough to stop.
            record["noforce_ok"] = ok = result["noforce"] == 1.0
            current = result
            if not ok:
                state["blocks"].append(record)
                state["status"] = f"stopped after block {index}: no-force regression"
                save()
                raise RuntimeError(
                    f"block {index} dropped no-force survival to {result['noforce']:.0%}; stopping")
            # Ceilings ratchet on TRAINING recovery (order 100 episodes per
            # direction per block), which is far better powered than the screen
            # above. These are observed rates over mixed strengths, not estimates of
            # J50 or publication claims. The health gate is the screen's no-force
            # cell, not the training "noforce" bin: the training bin counts
            # undisturbed episodes only in the impulse phase, and blocking the
            # ratchet on it in the rejection phase froze every ceiling for a block
            # on a number that did not mean what it said.
            if per_direction:
                measured = {d: (rates[d]["success"], rates[d]["n"]) for d in DIRS}
            else:
                pooled_n = sum(rates[d]["n"] for d in DIRS)
                pooled = (sum(rates[d]["n"] * rates[d]["success"] for d in DIRS
                              if rates[d]["success"] is not None) / pooled_n
                          if pooled_n else None)
                measured = {d: (pooled, pooled_n) for d in DIRS}
            record["ratchet_input"] = {d: {"rate": v[0], "n": v[1]} for d, v in measured.items()}
            for i, direction in enumerate(DIRS):
                rate, n = measured[direction]
                if n >= 25 and rate is not None:
                    # A rate at or near 1.0 says only "not measurably hard yet",
                    # so 15% steps would spend whole blocks crawling up to the
                    # regime that actually teaches something.
                    factor = (1.5 if rate > .95 else 1.15 if rate > up_at
                              else .8 if rate < down_at else 1.0)
                    ceilings[i] = round(min(caps[i], max(1., ceilings[i] * factor)), 2)
            state["blocks"].append(record)
            state["latest"] = result
            state["next_ceilings_Ns"] = ceilings
            save()
            print(f"VALIDATE block {index} [{phase_name}]: screen worst ratio="
                  f"{result['worst_ratio']:.3f} (informational), noforce={result['noforce']:.0%}, "
                  f"next ceilings={ceilings}", flush=True)
    copy_policy(host_path(current["model"]), output / "final_model.zip")
    state["status"] = "complete"
    state["total_training_steps"] = sum(b["steps"] for b in state["blocks"])
    save()
    print(f"Completed {state['total_training_steps']} steps; final: {output / 'final_model.zip'}\n"
          f"Every block checkpoint is kept. Select between them with a full-ladder "
          f"evaluation -- the per-block screens above cannot resolve the difference.", flush=True)


if __name__ == "__main__":
    main()
