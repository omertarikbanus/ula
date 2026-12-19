#!/usr/bin/env python3
"""
_rl_eval.py — In-container RL policy evaluator (invoked by runner.run_rl).

Runs INSIDE ula-dev. Takes a base64-encoded force-config STUB (which does
`%include envpool.toml` then a [simulation] force override) instead of a
committed rl_<profile>.toml. It evaluates the PPO policy for N episodes and
writes summary.csv using the shared survival, tracking, and effort schema.

The impulse test always uses a FIXED force (deterministic per episode), so one
native environment is reused for the whole batch (no per-episode env rebuild).
"""

import argparse
import base64
import csv
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

# Reuse EnvPool source helpers; do NOT add the source root (shadows the wheel).
EXAMPLES_DIR = Path("/app/src/training")
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))
# The evaluation core lives alongside this file; import metrics for shared logic.
# Put the evaluation/ dir on the path so `core.*` imports resolve (matches how
# runner.py references its siblings), consistent host- and container-side.
EVAL_DIR = Path(__file__).resolve().parent.parent   # .../evaluation
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from common import setup_environment, load_model_and_normalization  # noqa: E402
from core import metrics as M  # noqa: E402
from core import results as R  # noqa: E402
from core import trace as T  # noqa: E402
from core import initstate as I  # noqa: E402
from core.forces import RL_BASE_CONFIG  # noqa: E402
from core._obs_adapter import ObsWidthAdapter, checkpoint_obs_dim  # noqa: E402

RL_LOG_SRC = Path("/app/data/current/logs.csv")
# One env step is frame_skip(5) x 2 ms = 10 ms of sim time, so the horizon must
# cover the latched onset + T_EVAL with margin or compute_metrics scores a
# late-onset episode as a fall purely because the log ends early. Onset is
# gated to ONSET_CYCLE whole gait cycles, which lands near 7.5 s and needs
# 7.5 + 5.5 + margin.
EVALUATION_MAX_STEPS = 1550
# Policy rate: controller_dt = 0.002 s with decimation 5 -> 100 Hz, so the
# 1550-step evaluation window is 15.5 s.
EVAL_STEPS_PER_SECOND = 100.0
CONFIG_DIR = Path("/app/src/controller/config/robots/sim")


def _split_stub(stub_text):
    """`%include base.toml` + overrides -> (base config path, override text).

    The overrides used to be written to a fixed temp file that was then passed
    as sim_config_path. That file had to sit in CONFIG_DIR (the included
    envpool.toml does a RELATIVE `%include simulation.toml`, which only resolves
    from there) and its fixed NAME meant two evaluation processes silently
    overwrote each other's force settings -- so evaluations had to run one at a
    time. Passing the override text through env_config removes both problems:
    the base config is loaded from its own directory, so relative includes
    resolve, and nothing is written to disk.
    """
    base, body = RL_BASE_CONFIG, []
    for line in stub_text.splitlines():
        if line.startswith("%include") and not body:
            base = line.split(None, 1)[1].strip()
        else:
            body.append(line)
    return str(CONFIG_DIR / base), "\n".join(body).strip() + "\n"

PREPUSH_COLS = list(R.PREPUSH_FIELDS)
SUMMARY_COLS = (["episode"] + M.METRIC_KEYS + M.RL_ACTION_KEYS
                + ["ep_reward", "ep_steps"] + PREPUSH_COLS)


# Observation width -> task id. The WBIC env serves both natively, so a
# checkpoint is evaluated on the env whose width it was trained on and the
# adapter never engages. Anything else (a pre-Gamma1 46-dim checkpoint, say)
# falls back to the default env plus the adapter, as before.
OBS_DIM_TO_ENV = {
    48: "QuadrupedPD-v1",
    54: "QuadrupedWBC-v0",
    61: "QuadrupedWBC-v1",
    93: "QuadrupedWBC-v2",
    105: "QuadrupedWBC-v3",
}
DEFAULT_ENV_NAME = "QuadrupedWBC-v0"
ACTION_ABLATIONS = ("none", "zero_action", "zero_grf", "no_velocity",
                    "no_footsteps", "fixed_height", "fixed_gait")


def _ref_speed(args):
    """Commanded forward speed for scoring: the override, else the constant."""
    v = getattr(args, "nominal_speed", None)
    return I.NOMINAL_SPEED if v is None else float(v)


def apply_action_ablation(action, name):
    """Replace one learned command group with its neutral/zero command."""
    if name == "none":
        return action
    out = np.asarray(action).copy()
    if name == "zero_action":
        out[...] = 0.0
    elif name == "zero_grf":
        # User decision 2026-09-14: the GRF group is held at ACTION 0, not at
        # zero Newtons. Action 0 maps Fx/Fy to 0 N and Fz to the midpoint of
        # [0, _force_z_max], i.e. 125 N per leg -- against a per-leg static
        # share of about 73.7 N in trot (15.017 kg * 9.81 / 2 stance legs).
        #
        # There is no true "remove the learned force" neutral in this path:
        # MdlRLLocomotionState assigns cmd.Fr_des[leg] = the policy's force
        # directly, so the channel REPLACES the stance force rather than adding
        # a residual to a model-based solution, and no MPC force is wired in to
        # fall back on. The previous mapping (Fz action -1 -> 0 N) commanded the
        # WBIC to produce no stance reaction force at all, which is not a
        # neutral command but a physically absurd one. This keeps zero_grf a
        # strict subset of zero_action so the two stay consistent.
        out[..., 3:15] = 0.0
    elif name == "no_velocity":
        out[..., 0:3] = 0.0
    elif name == "no_footsteps":
        out[..., 15:23] = 0.0
    elif name == "fixed_height":
        out[..., 23] = 0.0
    elif name == "fixed_gait":
        out[..., 24] = 0.0
    else:
        raise ValueError(f"unknown action ablation: {name}")
    return out


def _env_name_for_obs_dim(want):
    return OBS_DIM_TO_ENV.get(want, DEFAULT_ENV_NAME)


def _v2_env_settings(model_path):
    """Read QuadrupedWBC-v2 observation settings from the run's manifest."""
    manifest_path = Path(model_path).parent / "quadruped_ppo_model_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"QuadrupedWBC-v2 evaluation requires {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    args = manifest.get("args") if isinstance(manifest, dict) else None
    if not isinstance(args, dict):
        raise ValueError(f"{manifest_path} is missing 'args'")
    # obs_blocks may be empty (no extra blocks); contact_flags may not.
    missing = [k for k in ("obs_blocks", "contact_flags")
               if not isinstance(args.get(k), str) or (k == "contact_flags" and not args[k])]
    if missing:
        raise ValueError(
            f"{manifest_path} is missing required setting(s): {', '.join(missing)}")
    return {"obs_blocks": args["obs_blocks"],
            "contact_flags": args["contact_flags"]}


def _make_env(config_path, overlay, seed, model_path, vecnorm_path, num_envs=1,
              terminate_when_unhealthy=True, randomize_init=False):
    # Resolved before the env is built, because it selects the env.
    want = checkpoint_obs_dim(model_path, vecnorm_path)
    env_name = _env_name_for_obs_dim(want)
    env = setup_environment(
        env_name=env_name, num_envs=num_envs, seed=seed,
        env_config={"sim_config_path": str(config_path),
                    "sim_config_overlay": overlay,
                    "max_episode_steps": EVALUATION_MAX_STEPS,
                    # Evaluation runs on the MJCF plant. Never let the
                    # training randomiser touch the friction the
                    # robustness cells control explicitly.
                    "wbc_randomize_friction": False,
                    # Per-episode initial-state perturbation. Only meaningful
                    # on the pooled path: the serial path gets the same
                    # variation by rebuilding the env per episode with
                    # initstate's TOML.
                    #
                    # TWO knobs, deliberately independent in the env, and both
                    # needed to reproduce what initstate.lines_for() does per
                    # run. wbc_randomize_init perturbs the STATE (base x/y,
                    # attitude, joint angles); wbc_init_speed_jitter perturbs
                    # the COMMAND. Passing the speed jitter explicitly matters:
                    # its env default is 0.0, so relying on the default would
                    # silently drop the only perturbation initstate.py measured
                    # as surviving to push time.
                    "wbc_randomize_init": bool(randomize_init),
                    "wbc_init_speed_jitter": (
                        float(I.SPEED) if randomize_init else 0.0),
                    "wbc_init_pos_jitter": float(I.POS_XY),
                    "wbc_init_rp_jitter": float(I.ROLL),
                    "wbc_init_yaw_jitter": float(I.YAW),
                    "wbc_init_joint_jitter": float(
                        I.LEG_DEG * math.pi / 180.0),
                    # Diagnostic escape hatch, default unchanged. The env
                    # normally ends the episode the instant z leaves the health
                    # band, so a trace stops AT the violation and cannot show
                    # whether the robot was actually falling or merely dipped
                    # and recovered. WBIC has no such cutoff -- its log runs to
                    # the end of the window and metrics.py scores the band post
                    # hoc -- so leaving this on makes the two controllers'
                    # traces incomparable for failure-shape analysis. Survival
                    # scoring is unaffected either way: it is computed from the
                    # common truth-based evaluator rule, not EnvPool's done flag.
                    "terminate_when_unhealthy": terminate_when_unhealthy,
                    **(_v2_env_settings(model_path)
                       if env_name in ("QuadrupedWBC-v2", "QuadrupedWBC-v3")
                       else {})},
    )
    # Reconcile observation width before VecNormalize is applied. With the env
    # chosen by width above this is normally a no-op; it remains as the fallback
    # for a checkpoint whose width no task id serves. The actor provably ignores
    # 54-60, so padding reproduces its true input exactly.
    have = int(env.observation_space.shape[0])
    if want is not None and want != have:
        print(f"[obs] checkpoint expects {want}, env emits {have}; "
              f"{'padding' if want > have else 'slicing'} to {want}.", flush=True)
        env = ObsWidthAdapter(env, want)

    model, env = load_model_and_normalization(
        model_path=model_path, env=env, vecnormalize_path=vecnorm_path,
        auto_detect_vecnorm=False,
    )
    return model, env


# --- End-to-end joint-PD arm (rsl_rl checkpoints, QuadrupedPD-v1) ----------
#
# The Rudin arm is trained with vendored rsl_rl v1.0.2 and saved as a .pt
# state dict, not an SB3 zip. It is evaluated like legged_gym's play.py (actor
# mean; observation noise, pushes, friction randomisation off) under this
# harness's protocol: nominal command, one impulse after three phase cycles of
# the simulator's fallback clock, nominal friction, default pose at rest.
RSL_TASK_ID = "QuadrupedPD-v1"
RSL_POLICY_CFG = {"init_noise_std": 1.0, "actor_hidden_dims": [512, 256, 128],
                  "critic_hidden_dims": [512, 256, 128], "activation": "elu"}
RSL_POLICY_DT = 0.02
# Same period as the WBIC arms' nominal gait; invisible to the policy.
RSL_FALLBACK_PHASE_PERIOD = 0.4


def is_rsl_checkpoint(model_path) -> bool:
    return str(model_path).endswith(".pt")


class _RslPolicy:
    """SB3-style predict() over an rsl_rl ActorCritic's inference mean."""

    def __init__(self, model_path):
        import torch
        sys.path.insert(0, "/app/third-party/rsl_rl")  # pinned submodule
        from rsl_rl.modules import ActorCritic
        self._torch = torch
        ac = ActorCritic(48, 48, 12, **RSL_POLICY_CFG)
        state = torch.load(model_path, map_location="cpu", weights_only=False)
        ac.load_state_dict(state["model_state_dict"])
        ac.eval()
        self._act = ac.act_inference
        self.env = None
        self._vec_normalize_env = None

    def predict(self, obs, deterministic=True):
        with self._torch.no_grad():
            act = self._act(self._torch.as_tensor(obs, dtype=self._torch.float32))
        return act.numpy().astype(np.float64), None


class _RslVecEnv:
    """EnvPool QuadrupedPD-v1 with the (obs, reward, done, infos) step contract.

    No auto-reset handling: each env plays one episode and the caller stops
    reading an env once it finishes.
    """

    INFO_KEYS = ("force_onset", "sim_time", "force_applied", "body_height",
                 "x_velocity", "fall")

    def __init__(self, config_path, overlay, seed, n, speed):
        import envpool
        import ula_envs  # noqa: F401  (registers the Quadruped* task ids)
        self._env = envpool.make(
            RSL_TASK_ID, env_type="gymnasium", num_envs=n, seed=seed,
            num_threads=min(n, os.cpu_count() or 1),
            sim_config_path=str(config_path), sim_config_overlay=overlay,
            pd_fixed_command=True, pd_command_vx=speed,
            # Same per-run commanded-speed jitter the other two arms get from
            # initstate.perturbation(): without it this arm's reset is fully
            # deterministic (obs noise, pushes, friction and reset
            # randomisation are all off below), so the episodes of a cell
            # differ only in push onset and the survival rate would carry an
            # interval it has not earned -- and one not comparable with kim's
            # or ours'.
            pd_command_vx_jitter=float(I.SPEED),
            pd_command_vy=0.0, pd_command_heading=0.0, pd_obs_noise=False,
            pd_push_robots=False, pd_randomize_friction=False,
            pd_init_at_random_ep_len=False, pd_randomize_reset=False,
            # Run every episode through the whole window: survival is scored
            # by the shared simulator-truth rule from info["fall"].
            terminate_when_unhealthy=False)

    def reset(self):
        obs, _ = self._env.reset()
        return np.asarray(obs)

    def step(self, action):
        obs, rew, term, trunc, info = self._env.step(action)
        n = len(rew)
        infos = [{k: (np.asarray(info[k][i]) if k == "force_applied"
                      else float(info[k][i])) for k in self.INFO_KEYS}
                 for i in range(n)]
        return np.asarray(obs), np.asarray(rew), np.logical_or(term, trunc), infos

    def close(self):
        self._env.close()
        del self._env


def _rsl_overlay(stub_body: str) -> str:
    """Force overlay plus the fallback phase clock that places the onset."""
    marker = "[simulation]"
    assert marker in stub_body, "force stub has no [simulation] table"
    return stub_body.replace(
        marker, f"{marker}\nexternal_force_fallback_phase_period = "
                f"{RSL_FALLBACK_PHASE_PERIOD}", 1)


def _release(model, env):
    if env is not None:
        env.close()
    if model is not None:
        model.env = None
        model._vec_normalize_env = None


def _metrics_from_rows(rows, ep_reward, ep_steps, vx_desired):
    """Shared compute_metrics + RL action metrics, then attach RL extras."""
    if rows:
        m = M.compute_metrics(rows, vx_desired)
        m.update(M.action_metrics(rows, m["onset_time"]))
    else:
        m = M.empty_metrics()
        m.update({k: float("nan") for k in M.RL_ACTION_KEYS})
    m["ep_reward"] = ep_reward
    m["ep_steps"] = ep_steps
    return m


def _validate(metrics, episode):
    if not np.isfinite(metrics["onset_time"]):
        raise RuntimeError(f"non-finite onset time in episode {episode}")
    if metrics["survival_time"] > 0.0:
        required = ("survival_time", "mean_z", "std_z", "mean_roll", "mean_pitch",
                    "mean_vx", "vx_rmse", "contact_duty_fl", "contact_duty_fr",
                    "contact_duty_rl", "contact_duty_rr")
        bad = [n for n in required if not np.isfinite(metrics[n])]
        bad += M.nonfinite_required_journal_metrics(metrics)
        if bad:
            raise RuntimeError(f"non-finite metrics in ep {episode}: {', '.join(bad)}")


def _run_vectorised(args, stub_text, model_path, vecnorm, sw, sf, out_dir):
    """All --runs episodes at once, scored on the common post-onset window.

    Per-episode variation comes from the simulator's own per-env force seed
    (`external_force_seed + env_id`), which gives every env a different push
    onset and spawn height. What this path does NOT do is vary the commanded
    speed per episode the way initstate.py does for the serial path -- one
    config serves the whole pool -- so treat the run count as a sample over
    push phase, not over (phase, speed). initstate.py's own docstring calls
    gait phase the dominant free variable at push time.
    """
    n = args.runs
    # Logging is gated to env_id == 0 in RLPipelineRuntime, so a pooled run
    # cannot produce per-episode logs at all; disable the server outright so N
    # envs do not contend for UDP 5500. Appended last so it wins.
    # The commanded speed MUST be pinned here exactly as the serial path pins
    # it via initstate.lines_for(): envpool.toml leaves
    # policy_random_velocity_enabled on, which redraws the command in [0, 1.0]
    # every reset. Left at the default this cell measures a different task
    # (survival came out 6-7/20 against the serial path's 2/20 before this was
    # added). One config serves the whole pool, so the speed is the nominal
    # value for every env rather than initstate's per-episode +-0.05 jitter.
    rsl = is_rsl_checkpoint(model_path)
    if rsl:
        # Command, noise and resets are env options for this task; the stub
        # already includes envpool_train_rudin.toml (logserver off).
        base, body = _split_stub(stub_text)
        model = _RslPolicy(model_path)
        env = _RslVecEnv(base, _rsl_overlay(body), args.seed, n, _ref_speed(args))
        step_dt = RSL_POLICY_DT
    else:
        base, body = _split_stub(
            stub_text.rstrip("\n") + "\n"
            + "\n".join(I.speed_lines(
                "rl", I.NOMINAL_SPEED if args.nominal_speed is None
                else float(args.nominal_speed))) + "\n"
            + "\n[logserver]\nenabled = false\n")
        model, env = _make_env(
            base, body, args.seed, model_path, vecnorm, num_envs=n,
            terminate_when_unhealthy=False,
            randomize_init=args.randomize_init)
        step_dt = 0.01
    print(f"  [rl] vectorised: {n} episodes in one env pool")
    try:
        obs = env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        steps = np.zeros(n, dtype=np.int64)
        rewards = np.zeros(n, dtype=np.float64)
        finished = np.zeros(n, dtype=bool)
        onsets = np.full(n, -1.0)
        times = np.zeros(n)
        last_times = np.full(n, np.nan)
        delivered = np.zeros(n)
        common_fall_free = np.ones(n, dtype=bool)
        completed = np.zeros(n, dtype=bool)
        # Lightweight tracking diagnostics from existing telemetry. These are
        # over the observed portion of the scoring window (falls have shorter
        # windows); compare noforce cells to check preserved nominal walking.
        samples = np.zeros(n, dtype=np.int64)
        vx_sum = np.zeros(n)
        vx_error_sq = np.zeros(n)
        z_sum = np.zeros(n)
        z_sq_sum = np.zeros(n)
        # Common controller-independent fall rule inside the scoring window.
        fell = np.zeros(n, dtype=bool)
        fall_times = np.full(n, np.nan)
        while not finished.all():
            action, _ = model.predict(obs, deterministic=True)
            action = apply_action_ablation(action, args.action_ablation)
            obs, reward, done_arr, infos = env.step(action)
            for i in np.flatnonzero(~finished):
                info = infos[i]
                if "force_onset" not in info:
                    raise RuntimeError("Force telemetry missing: rebuild EnvPool with make run")
                t = float(info["sim_time"])
                dt = step_dt if not np.isfinite(last_times[i]) else t - last_times[i]
                if dt <= 0 or dt > step_dt * 2.0 + 1e-9:
                    raise RuntimeError(f"invalid per-environment time increment: {dt}")
                last_times[i] = times[i] = t
                onsets[i] = float(info["force_onset"])
                steps[i] += 1
                rewards[i] += float(reward[i])
                delivered[i] += float(np.linalg.norm(info["force_applied"])) * dt
                z = float(info["body_height"])
                if onsets[i] >= 0 and onsets[i] <= t <= onsets[i] + M.T_EVAL:
                    vx = float(info["x_velocity"])
                    samples[i] += 1
                    vx_sum[i] += vx
                    vx_error_sq[i] += (vx - _ref_speed(args)) ** 2
                    z_sum[i] += z
                    z_sq_sum[i] += z * z
                if (not fell[i] and info["fall"] and onsets[i] >= 0
                        and onsets[i] <= t <= onsets[i] + M.T_EVAL):
                    fell[i] = True
                    fall_times[i] = t
                    common_fall_free[i] = False
                completed[i] = onsets[i] >= 0 and t >= onsets[i] + M.T_EVAL
                finished[i] = bool(done_arr[i]) or completed[i]
        for i in range(n):
            m = M.empty_metrics()
            m.update({k: float("nan") for k in M.RL_ACTION_KEYS})
            m["episode"] = args.episode_offset + i + 1
            m["ep_steps"] = int(steps[i])
            m["ep_reward"] = float(rewards[i])
            m["onset_time"] = float(onsets[i]) if onsets[i] >= 0 else float("nan")
            m["survived"] = int(completed[i] and common_fall_free[i])
            m["failure_criterion"] = M.COMMON_FALL_VERSION
            m["completed_horizon"] = int(completed[i])
            m["failure_reason"] = ("none" if m["survived"] else
                                   "common_fall" if fell[i] else
                                   "incomplete_horizon")
            survival_end = fall_times[i] if fell[i] else times[i]
            m["survival_time"] = (
                max(0.0, min(M.T_EVAL, survival_end - onsets[i])) if onsets[i] >= 0 else 0.0)
            if samples[i]:
                m["mean_vx"] = vx_sum[i] / samples[i]
                m["vx_rmse"] = float(np.sqrt(vx_error_sq[i] / samples[i]))
                m["mean_z"] = z_sum[i] / samples[i]
                m["std_z"] = float(np.sqrt(max(0., z_sq_sum[i] / samples[i] - m["mean_z"] ** 2)))
            sw.writerow(m)
        (out_dir / "force_audit.json").write_text(json.dumps({
            "scoring": M.COMMON_FALL_VERSION, "score_window_s": M.T_EVAL,
            "initialization": "nominal", "speed_mps": _ref_speed(args),
            "integration": (f"{1.0 / step_dt:.0f} Hz rectangular magnitude integral; "
                            "allow one sample tolerance"),
            "episodes": [dict({"episode": int(i+1), "onset_time": float(onsets[i]),
                               "end_time": float(times[i]),
                               "delivered_impulse_Ns": float(delivered[i]),
                               "survived": bool(completed[i] and common_fall_free[i]),
                               "failure_criterion": M.COMMON_FALL_VERSION},
                              **({"recipe_fall_in_window": bool(fell[i]),
                                  "survived_recipe_rule": bool(completed[i] and not fell[i])}
                                 if rsl else {}))
                         for i in range(n)]
        }, indent=2) + "\n")
        sf.flush(); os.fsync(sf.fileno())
    finally:
        sf.flush(); os.fsync(sf.fileno()); sf.close()
        _release(model, env)
        gc.collect(); time.sleep(2.0)
    n_surv = int(np.sum(completed & common_fall_free))
    print(f"\nSummary -> {out_dir / 'summary.csv'}")
    print(f"  Survival: {100.0 * n_surv / n:.1f}%  ({n_surv}/{n})")
    if rsl:
        n_rec = int(np.sum(completed & ~fell))
        print(f"  Survival (legged_gym fall rule): {100.0 * n_rec / n:.1f}%  ({n_rec}/{n})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub-b64", required=True, help="base64 of the force stub TOML")
    ap.add_argument("--runs", type=int, default=25)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="container output dir")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trace-runs", type=int, default=3,
                    help="archive a subset timeseries for the first N episodes")
    ap.add_argument("--randomize-init", action="store_true",
                    help="perturb the initial state per episode (rebuilds the "
                         "env each episode; the runtime reads the config once)")
    ap.add_argument("--episode-offset", type=int, default=0,
                    help="number the episodes from here, append to an existing "
                         "summary.csv, and offset the per-episode seeds")
    ap.add_argument("--survival-only", action="store_true",
                    help="run all --runs episodes SIMULTANEOUSLY in one "
                         "vectorised env (num_envs=runs) and record survival "
                         "only, using force telemetry and the common post-onset window. No "
                         "logs.csv, so no traces and no journal metrics -- use "
                         "for J50 and checkpoint probes, not for the tracking/"
                         "torque/CoT tables or left/right mirror validation "
                         "(which needs the pre-push fingerprint).")
    ap.add_argument("--nominal-speed", type=float, default=None,
                    help="commanded forward speed in m/s. Default None keeps "
                         "initstate.NOMINAL_SPEED (0.8) so every existing "
                         "caller is byte-identical; the paper's nominal "
                         "anchor is 0.7.")
    ap.add_argument("--action-ablation", choices=ACTION_ABLATIONS,
                    default="none", help="neutralize one learned command group")
    ap.add_argument("--run-past-unhealthy", action="store_true",
                    help="deprecated compatibility flag; paper evaluations "
                         "always run the full common scoring window")
    args = ap.parse_args()

    stub_text = base64.b64decode(args.stub_b64).decode()

    if is_rsl_checkpoint(args.model):
        # rsl_rl v1.0.2 consumes the env's scaled observations directly; there
        # is no normaliser to load. Only the pooled path supports this arm.
        model_path, vecnorm = args.model, None
        if not os.path.exists(model_path):
            print(f"ERROR: model not found: {model_path}")
            sys.exit(1)
        if not args.survival_only:
            print("ERROR: rsl_rl checkpoints are evaluated with --survival-only only")
            sys.exit(2)
    else:
        model_path = args.model if args.model.endswith(".zip") else args.model + ".zip"
        if not os.path.exists(model_path):
            print(f"ERROR: model not found: {model_path}")
            sys.exit(1)
        vecnorm = model_path.replace(".zip", "_vecnormalize.pkl")
        if not os.path.exists(vecnorm):
            vecnorm = None
            print("WARNING: VecNormalize not found; evaluating without normalization.")

    if (args.action_ablation != "none"
            and not OBS_DIM_TO_ENV.get(checkpoint_obs_dim(model_path, vecnorm), "").startswith("QuadrupedWBC")):
        raise ValueError("learned-command ablations apply only to the WBC policy interface")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.csv"
    appending = args.episode_offset > 0
    if not appending:
        summary_path.unlink(missing_ok=True)

    sf = open(summary_path, "a" if appending else "w", newline="")
    sw = csv.DictWriter(sf, fieldnames=SUMMARY_COLS, extrasaction="ignore")
    if not appending:
        sw.writeheader(); sf.flush(); os.fsync(sf.fileno())

    print(f"Running {args.runs} episodes -> {out_dir}")
    print("=" * 60)

    all_metrics = []
    model = env = None

    if args.survival_only:
        _run_vectorised(args, stub_text, model_path, vecnorm, sw, sf, out_dir)
        return

    try:
        RL_LOG_SRC.unlink(missing_ok=True)
        obs = None
        if not args.randomize_init:
            # Shared-env path: build once and reuse for the whole batch.
            # Training configs disable LogServer for throughput. Full
            # evaluation requires its simulator/controller columns for the
            # tracking, torque, and CoT metrics, so enable it last here.
            # The speed is pinned for the reason given in _run_vectorised.
            base, body = _split_stub(
                stub_text.rstrip("\n") + "\n"
                + "\n".join(I.speed_lines("rl", _ref_speed(args)))
                + "\n[logserver]\nenabled = true\n")
            model, env = _make_env(
                base, body, args.seed, model_path, vecnorm,
                terminate_when_unhealthy=False)
            obs = env.reset()

        for ep_i in range(args.runs):
            global_i = args.episode_offset + ep_i
            # The EnvPool runtime reads the sim config when the env is built and
            # Reset() is deliberately deterministic, so a per-episode initial
            # state can only be applied by rebuilding. Without it every episode
            # replays one trajectory and only the onset differs.
            if args.randomize_init:
                if env is not None:
                    _release(model, env)
                # Rebuilding re-reads the config, which re-seeds the force RNG
                # from scratch. Without advancing the seed here every episode
                # would draw the FIRST value of the same stream and land on an
                # identical onset -- destroying the only pre-push variation the
                # batch had. Mirrors run_wbic's per-run `seed + i`.
                episode_seed = args.seed + global_i + 1
                base, body = _split_stub(
                    stub_text.rstrip("\n") + "\n"
                    + f"external_force_seed = {episode_seed}\n"
                    + "\n".join(
                        I.lines_for("rl", episode_seed)
                        if args.nominal_speed is None else
                        I.lines_for("rl", episode_seed,
                                    float(args.nominal_speed))) + "\n"
                    + "[logserver]\nenabled = true\n")
                model, env = _make_env(
                    base, body, episode_seed, model_path, vecnorm,
                    terminate_when_unhealthy=False)
                obs = env.reset()
            ep_reward, ep_steps, done = 0.0, 0, False
            while not done:
                if not np.isfinite(np.asarray(obs)).all():
                    raise RuntimeError(f"non-finite obs in ep {ep_i+1}")
                action, _ = model.predict(obs, deterministic=True)
                action = apply_action_ablation(action, args.action_ablation)
                obs, reward, done_arr, _ = env.step(action)
                r = float(reward[0]) if isinstance(reward, np.ndarray) else float(reward)
                if not np.isfinite(r):
                    raise RuntimeError(f"non-finite reward in ep {ep_i+1}")
                ep_reward += r
                ep_steps += 1
                done = bool(done_arr[0]) if isinstance(done_arr, np.ndarray) else bool(done_arr)

            # Let VecAdapter flush the episode CSV. Usually ready within
            # 100ms, but under load (e.g. a concurrent training/eval run)
            # the flush can lag; poll briefly before declaring it missing
            # rather than failing on the first check.
            for _ in range(20):
                if RL_LOG_SRC.exists():
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError(f"logs.csv missing after ep {ep_i+1}")
            rows = M.load_rows(RL_LOG_SRC)
            m = _metrics_from_rows(rows, ep_reward, ep_steps, _ref_speed(args))
            m.update(R.prepush_fingerprint(rows))
            # Early termination = fall even if last logged z was marginally healthy.
            if ep_steps < EVALUATION_MAX_STEPS and m["survival_time"] < M.T_EVAL - M.WINDOW_TOL:
                m["survived"] = 0
            _validate(m, global_i + 1)
            m["episode"] = global_i + 1
            all_metrics.append(m)
            # Archive a subset trace (with the RL action) for the first few eps.
            if global_i < args.trace_runs and rows:
                T.write_trace(rows, out_dir / f"trace_run{global_i+1:02d}.csv",
                              onset=m["onset_time"], include_rl=True)
            sw.writerow(m); sf.flush(); os.fsync(sf.fileno())
            print(f"  ep {global_i+1:3d} reward={ep_reward:8.2f} "
                  f"steps={ep_steps:5d} survived={m['survived']} "
                  f"t_surv={m['survival_time']:.2f}s vx={m['mean_vx']:.3f}")
    finally:
        sf.flush(); os.fsync(sf.fileno()); sf.close()
        if env is not None:
            _release(model, env)
        model = None
        gc.collect(); time.sleep(2.0)

    if all_metrics:
        # Stdlib only: this runs inside ula-dev, which has no pandas, and it
        # only computes three means for a console line -- summary.csv itself is
        # written incrementally above.
        def _mean(key):
            vals = [float(m[key]) for m in all_metrics if m.get(key) is not None]
            return sum(vals) / len(vals) if vals else float("nan")

        print(f"\nSummary -> {summary_path}")
        print(f"  Survival: {_mean('survived')*100:.1f}%  "
              f"mean t_surv {_mean('survival_time'):.2f}s  "
              f"mean vx {_mean('mean_vx'):.3f}")
    print("Done.")


if __name__ == "__main__":
    main()
