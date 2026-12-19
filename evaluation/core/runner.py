#!/usr/bin/env python3
"""
runner.py — Execute one evaluation cell for a controller and write summary.csv.

Two backends, one interface (`run_cell`):
  * WBIC (controller "kim") runs on the HOST native binary via `sim.sh -c <toml>`.
    Config is injected as a -c override string (no per-cell file).
  * RL (controllers "X"/"Y") runs INSIDE the container via `docker exec`, calling
    the in-container evaluator `_rl_eval.py`. Force config is injected through a
    temporary %include stub beside the sim configs (EnvPool has no -c mechanism).

Ordinary WBIC and RL runs share LogServer UDP 5500 and must serialize.  The
explicit WBIC worker mode overrides both port and CSV path per native process.
"""

from __future__ import annotations

import base64
import csv
import concurrent.futures
import hashlib
import io
import json
import pickle
import os
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Optional

from . import results as R
from . import metrics as M
from . import trace as T
from . import initstate as I
from . import controllers as C
from .forces import ForceSpec

BIN_DIR = R.QUADCONTROL_DIR / "bin"
CONTAINER = "ula-dev"
# In-container path to the RL evaluator shipped with this package.
RL_EVAL_CONTAINER = "/app/evaluation/core/_rl_eval.py"

WBIC_INDEX_COL = "run"
RL_INDEX_COL = "episode"
ACTION_ABLATIONS = frozenset(("none", "zero_action", "zero_grf", "no_velocity",
                              "no_footsteps", "fixed_height", "fixed_gait"))


def _sha256_file(path: Path) -> Optional[str]:
    """Hash an artifact visible on the host, or return None if unavailable."""
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _host_path_for_container(path: str) -> Optional[Path]:
    """Map the repository's /app container mount back to the host workspace."""
    candidate = Path(path)
    try:
        relative = candidate.relative_to("/app")
    except ValueError:
        return candidate if candidate.is_file() else None
    return R.REPO_ROOT / relative


# The WBIC arm's canonical key. This used to be compared against the bare
# literal "B", which resolve_controllers never produces -- it always returns
# "kim" -- so the baseline was silently routed down the RL branch and failed
# with "RL controller requires model_path". Dispatch through the shared
# spelling test instead, so this file and run.py cannot drift apart.
def _is_wbic(controller: str) -> bool:
    return C.is_wbic_spec(controller)


def _controller_artifact(controller: str,
                         model_path: Optional[str]) -> dict:
    """Return immutable controller provenance used by skip-existing checks."""
    if _is_wbic(controller):
        binary = BIN_DIR / "simulation"
        return {
            "kind": "wbic_binary",
            "path": str(binary),
            "sha256": _sha256_file(binary),
        }

    if not model_path:
        raise ValueError("RL controller requires model_path")
    normalized = model_path if model_path.endswith(".zip") else model_path + ".zip"
    model_host = _host_path_for_container(normalized)
    vecnorm = normalized.replace(".zip", "_vecnormalize.pkl")
    vecnorm_host = _host_path_for_container(vecnorm)
    return {
        "kind": "rl_model",
        "model_path": normalized,
        "model_sha256": _sha256_file(model_host) if model_host else None,
        "vecnormalize_path": vecnorm if vecnorm_host and vecnorm_host.is_file() else None,
        "vecnormalize_sha256": _sha256_file(vecnorm_host) if vecnorm_host else None,
    }


class _StubUnpickler(pickle.Unpickler):
    """Unpickle a saved gym space without importing gym, SB3 or torch.

    runner.py runs on the HOST, which has none of them -- they live in the
    container. Reading the observation space through the real classes therefore
    fails silently and records nothing, which defeats the point of recording it.
    Substituting stubs for every non-numpy class yields the attribute dict,
    which is all that is wanted, and never constructs a foreign object.
    """

    class _Stub:
        def __init__(self, *a, **k):
            pass

        def __setstate__(self, state):
            if isinstance(state, dict):
                self.__dict__.update(state)

    def find_class(self, module, name):
        if module.startswith("numpy"):
            try:
                import numpy
                return getattr(numpy, name, _StubUnpickler._Stub)
            except Exception:
                return _StubUnpickler._Stub
        return _StubUnpickler._Stub


def _checkpoint_obs_dim(model_path: Optional[str]) -> Optional[int]:
    """Observation width a checkpoint was trained against, or None.

    Read from the observation space stored in the model zip's `data` member,
    which is plain JSON wrapping a base64 pickle -- available without the RL
    stack installed.
    """
    if not model_path:
        return None
    normalized = model_path if model_path.endswith(".zip") else model_path + ".zip"
    host = _host_path_for_container(normalized)
    if not host or not host.is_file():
        return None
    try:
        with zipfile.ZipFile(host) as archive:
            blob = json.loads(archive.read("data"))
        payload = blob["observation_space"][":serialized:"]
        space = _StubUnpickler(io.BytesIO(base64.b64decode(payload))).load()
        shape = getattr(space, "_shape", None) or space.__dict__.get("_shape")
        return int(shape[0]) if shape else None
    except Exception:
        return None


def _audit_cell_traces(spec: ForceSpec, out_dir: Path, runs: int,
                       trace_runs: int) -> None:
    """Require and audit every archived applied-force trace for a force cell."""
    count = min(runs, trace_runs)
    if count < 1:
        raise RuntimeError(
            "force cells, including no-force controls, require --trace-runs "
            ">= 1 so delivery or absence can be verified"
        )
    reports = []
    for i in range(1, count + 1):
        trace_path = out_dir / f"trace_run{i:02d}.csv"
        if not trace_path.is_file():
            raise RuntimeError(f"required force trace is missing: {trace_path}")
        report = T.audit_applied_force(M.load_rows(trace_path), spec)
        report["trace"] = trace_path.name
        reports.append(report)
    audit_path = out_dir / "force_audit.json"
    audit_path.write_text(json.dumps({"traces": reports}, indent=2) + "\n")

# --- WBIC (host) ----------------------------------------------------------

def _run_wbic_once(config_text: str, timeout: int = 60) -> bool:
    """Run the native simulator once with a -c override. True on clean exit."""
    cmd = ["./sim.sh", "-c", config_text]
    try:
        proc = subprocess.Popen(
            cmd, cwd=str(BIN_DIR),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except FileNotFoundError:
        print(f"  [error] simulation binary not found in {BIN_DIR}", file=sys.stderr)
        return False
    try:
        _, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        print("  [warn] simulation timed out", file=sys.stderr)
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
        return False
    if proc.returncode not in (0, 1):
        detail = stderr.decode(errors="replace").strip()
        suffix = f": {detail[-500:]}" if detail else ""
        print(f"  [error] simulation exited {proc.returncode}{suffix}", file=sys.stderr)
        return False
    return True


def _wbic_isolated_override(port: int, log_path: Path) -> str:
    """Return per-process settings needed for concurrent native simulations."""
    if not 1024 <= port <= 65535:
        raise ValueError(f"WBIC LogServer port must be in [1024, 65535], got {port}")
    return ("\n[logserver]\n"
            f"server_port = {port}\n\n"
            "[supervisor.log]\n"
            f"file_name = {json.dumps(str(log_path.resolve()))}\n")


def _wbic_episode(spec: ForceSpec, run_index: int, randomize_init: bool,
                  log_path: Path, port: Optional[int] = None,
                  nominal_speed: Optional[float] = None) -> tuple[int, bool, dict, list[dict]]:
    """Execute one WBIC episode and return its scored rows.

    An explicit port means the process owns both its LogServer endpoint and
    CSV, allowing several native simulators to coexist safely.
    """
    run_cfg = (spec.to_wbic_override()
               + f"external_force_seed = {spec.seed + run_index}\n")
    if randomize_init:
        run_cfg += "\n".join(
            I.lines_for("wbic", spec.seed + run_index)
            if nominal_speed is None else
            I.lines_for("wbic", spec.seed + run_index, float(nominal_speed))) + "\n"
    elif nominal_speed is not None:
        run_cfg += "\n".join(I.speed_lines("wbic", float(nominal_speed))) + "\n"
    source_log = R.HOST_LOG if port is None else log_path
    if port is not None:
        run_cfg += _wbic_isolated_override(port, log_path)
    source_log.unlink(missing_ok=True)
    ok = _run_wbic_once(run_cfg, timeout=60)
    if not ok or not source_log.exists():
        source_log.unlink(missing_ok=True)
        return run_index, False, {}, []
    log_rows = M.load_rows(source_log)
    # Metrics and the optional trace below use the in-memory rows.  Keeping
    # every full CSV would turn a long parallel ladder into many GB of
    # duplicate data; only the requested traces are archival artifacts.
    source_log.unlink(missing_ok=True)
    m = M.compute_metrics(
        log_rows, I.NOMINAL_SPEED if nominal_speed is None else float(nominal_speed))
    bad = M.nonfinite_required_journal_metrics(m)
    if bad:
        raise RuntimeError(
            f"non-finite journal metrics in WBIC run {run_index}: {', '.join(bad)}"
        )
    m.update(R.prepush_fingerprint(log_rows, method="last_state_v2"))
    return run_index, True, m, log_rows


def run_wbic(spec: ForceSpec, runs: int, out_dir: Path,
             trace_runs: int = 3, randomize_init: bool = True,
             workers: int = 1, port_base: int = 5600,
             nominal_speed: Optional[float] = None) -> bool:
    """Run WBIC `runs` times for one force cell; write summary.csv. True on success."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if workers < 1:
        raise ValueError(f"WBIC workers must be positive, got {workers}")
    if workers > 1 and port_base + workers - 1 > 65535:
        raise ValueError("WBIC port range exceeds 65535")
    summary = out_dir / "summary.csv"
    summary.unlink(missing_ok=True)

    fieldnames = [WBIC_INDEX_COL] + M.METRIC_KEYS + list(R.PREPUSH_FIELDS)
    rows = []
    if workers == 1:
        for i in range(1, runs + 1):
            print(f"  run {i:3d}/{runs} ...", end=" ", flush=True)
            t0 = time.time()
            i, ok, m, log_rows = _wbic_episode(spec, i, randomize_init, R.HOST_LOG,
                                               nominal_speed=nominal_speed)
            if not ok:
                print(f"[error] no log for run {i}; aborting cell", file=sys.stderr)
                return False
            rows.append({WBIC_INDEX_COL: i, **m})
            # Archive a subset trace for the first few runs (eyeballing time-series).
            if i <= trace_runs:
                T.write_trace(log_rows, out_dir / f"trace_run{i:02d}.csv",
                              onset=m["onset_time"], include_rl=False)
            print(f"survived={m['survived']} t_surv={m['survival_time']:.2f}s "
                  f"z={m['mean_z']:.3f} vx={m['mean_vx']:.3f} [{time.time()-t0:.1f}s]")
    else:
        runtime_logs = out_dir / ".wbic_runtime_logs"
        runtime_logs.mkdir(exist_ok=True)
        print(f"  running {runs} WBIC episodes with {workers} isolated workers "
              f"(LogServer ports {port_base}-{port_base + workers - 1})", flush=True)
        def submit(executor, i, port):
            return executor.submit(_wbic_episode, spec, i, randomize_init,
                                   runtime_logs / f"run{i:04d}.csv",
                                   port, nominal_speed)
        pending = {}
        available_ports = list(range(port_base, port_base + workers))
        next_run = 1
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            while next_run <= runs and available_ports:
                port = available_ports.pop()
                future = submit(executor, next_run, port)
                pending[future] = port
                next_run += 1
            while pending:
                done, _ = concurrent.futures.wait(
                    pending, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    # A port may be reused only after *its own* simulator has
                    # exited.  Mapping it from the next run index was wrong:
                    # completion order is nondeterministic, so a fast run 6
                    # could launch run 7 on run 1's still-bound port.
                    port = pending.pop(future)
                    i, ok, m, log_rows = future.result()
                    if not ok:
                        for remaining in pending:
                            remaining.cancel()
                        print(f"[error] no log for run {i}; aborting cell", file=sys.stderr)
                        return False
                    rows.append({WBIC_INDEX_COL: i, **m})
                    if i <= trace_runs:
                        T.write_trace(log_rows, out_dir / f"trace_run{i:02d}.csv",
                                      onset=m["onset_time"], include_rl=False)
                    print(f"  run {i:3d}/{runs}: survived={m['survived']} "
                          f"t_surv={m['survival_time']:.2f}s", flush=True)
                    if next_run <= runs:
                        new_future = submit(executor, next_run, port)
                        pending[new_future] = port
                        next_run += 1
                    else:
                        available_ports.append(port)
        runtime_logs.rmdir()
    rows.sort(key=lambda row: row[WBIC_INDEX_COL])

    with open(summary, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n_surv = sum(r["survived"] for r in rows)
    print(f"  -> {summary}  survival {n_surv}/{runs} = {100*n_surv/runs:.0f}%")
    return True


# --- RL (container) -------------------------------------------------------

def _rl_summary_rows(path: Optional[Path]) -> int:
    """Number of episode rows currently in an RL summary.csv (0 if absent)."""
    if path is None or not Path(path).is_file():
        return 0
    try:
        with open(path, newline="") as f:
            return sum(1 for _ in csv.DictReader(f))
    except OSError:
        return 0


def run_rl(spec: ForceSpec, runs: int, out_dir_container: str,
           model_path: str, timeout: int = 90, trace_runs: int = 3,
           randomize_init: bool = True, host_summary: Optional[Path] = None,
           retries: int = 3, survival_only: bool = False,
           run_past_unhealthy: bool = False,
           action_ablation: str = "none",
           nominal_speed: Optional[float] = None) -> bool:
    """Run the RL policy `runs` times for one cell inside the container.

    The force stub text is passed to the in-container evaluator via a base64 arg
    so no host<->container file coordination is needed. Returns True on success.

    `timeout` bounds a single episode attempt. A healthy episode finishes in
    ~10-15s; an occasional LogServer connect race (seen during the 260804 Z
    sweep) instead HANGS the attempt rather than failing fast, and the outer
    retry loop can't fire until this timeout kills it. At the old 600s default
    one stuck attempt cost ~10 minutes; a fully stuck cell could cost 3x that.
    90s keeps a comfortable margin over normal runtime while capping the
    damage from a hang to a fraction of the old cost.
    """
    if action_ablation not in ACTION_ABLATIONS:
        raise ValueError(f"unknown action ablation: {action_ablation!r}")
    # The 48-wide checkpoint belongs to the end-to-end joint-PD task and must
    # load its controller/reward config. WBC checkpoints retain envpool.toml.
    base_config = ("envpool_train_rudin.toml"
                   if (str(model_path).endswith(".pt")
                       or _checkpoint_obs_dim(model_path) == 48)
                   else "envpool.toml")
    stub_text = spec.to_rl_stub(base_config=base_config)
    import base64
    stub_b64 = base64.b64encode(stub_text.encode()).decode()
    seed = spec.seed

    def invoke(n_runs: int, offset: int, extra: str = "",
               tmo: int = timeout) -> int:
        inner = (
            f"timeout --signal=TERM --kill-after=10s {tmo}s "
            f"python3 -u {RL_EVAL_CONTAINER} "
            f"--stub-b64 {stub_b64} --runs {n_runs} --seed {seed} "
            f"--trace-runs {trace_runs} --episode-offset {offset} "
            f"{'--randomize-init ' if randomize_init else ''}"
            f"{'--run-past-unhealthy ' if run_past_unhealthy else ''}"
            f"--action-ablation {action_ablation} "
            f"{'' if nominal_speed is None else f'--nominal-speed {float(nominal_speed)} '}"
            f"{extra}"
            f"--model {model_path} --out {out_dir_container}"
        )
        cmd = ["docker", "exec", "-w", "/app", CONTAINER, "bash", "-lc", inner]
        return subprocess.run(cmd, cwd=str(R.QUADCONTROL_DIR)).returncode

    if survival_only:
        # One process, one env build, all episodes stepped together. The
        # per-episode timeout above bounds a single episode; here the whole
        # cell runs at once, so scale it by the episode count (they run
        # concurrently, but a stall must not be capped at one episode's worth).
        print(f"  [rl] docker exec (vectorised, {runs} eps) "
              f"-> {out_dir_container}")
        rc = invoke(runs, 0, extra="--survival-only ",
                    tmo=max(timeout, 60 * runs))
        if rc != 0:
            print(f"  [rl] evaluator exited {rc}", file=sys.stderr)
        return rc == 0

    if not randomize_init:
        print(f"  [rl] docker exec ({runs} eps) -> {out_dir_container}")
        rc = invoke(runs, 0)
        if rc != 0:
            print(f"  [rl] evaluator exited {rc}", file=sys.stderr)
        return rc == 0

    # Per-episode randomization needs an env rebuild, and rebuilding leaks
    # LogServer sockets: the port-bind fallback warning appears only on this
    # path and the runtime SIGABRTs (exit 134) after ~13 rebuilds in one
    # process. Give each episode its own process so nothing accumulates. Costs
    # one model load per episode; the shared-process path above is unaffected.
    print(f"  [rl] docker exec ({runs} eps, one process each) "
          f"-> {out_dir_container}")
    for i in range(runs):
        for attempt in range(1, retries + 1):
            rc = invoke(1, i)
            # Judge the episode by whether its row landed, not by the exit
            # code. The native runtime regularly dumps core while tearing down
            # (`double free or corruption`, SIGABRT/SIGSEGV) *after* the
            # episode has finished and fsynced its row -- and that teardown
            # crash is deterministic, so treating it as fatal made the cell
            # fail all its retries on an episode that had actually succeeded.
            # run_wbic/run_cell already judge by the artifact for this reason.
            if _rl_summary_rows(host_summary) >= i + 1:
                if rc != 0:
                    print(f"  [rl] episode {i+1} completed; ignoring teardown "
                          f"exit {rc}")
                break
            print(f"  [rl] evaluator exited {rc} on episode {i+1} with no row "
                  f"(attempt {attempt}/{retries})", file=sys.stderr)
        else:
            return False
    return True


# --- Unified cell runner with retries ------------------------------------

def run_cell(controller: str, spec: ForceSpec, runs: int, test: str,
             controller_tag: str, model_path: Optional[str] = None,
             retries: int = 3, skip_existing: bool = False,
             trace_runs: int = 3, randomize_init: bool = True,
             run_past_unhealthy: bool = False,
             survival_only: bool = False,
             action_ablation: str = "none", wbic_workers: int = 1,
             wbic_port_base: int = 5600,
             nominal_speed: Optional[float] = None) -> bool:
    """Run one (controller, cell); tolerate native teardown segfaults via retry.

    controller: "kim" -> WBIC ; "rudin"/"ours" -> RL (needs model_path).
    Returns True if a complete summary.csv exists at the end.
    """
    cell = spec.cell_name
    host_out = R.cell_dir(test, controller_tag, cell)
    summary = host_out / "summary.csv"
    index_col = WBIC_INDEX_COL if _is_wbic(controller) else RL_INDEX_COL
    provenance = {
        "controller_artifact": _controller_artifact(controller, model_path),
        # Honoured on BOTH paths now: the serial path rebuilds the env per
        # episode with initstate's TOML, the pooled path draws a per-env
        # commanded-speed jitter in QuadrupedWBCEnv::Reset(). Recorded
        # truthfully because it is an identity key: cells measured with and
        # without it must never be pooled by --skip-existing.
        "randomize_init": bool(randomize_init),
        # Commanded forward speed. None means "unchanged default"
        # (initstate.NOMINAL_SPEED = 0.8 m/s); a float is an explicit override,
        # e.g. the paper's 0.7 m/s nominal-locomotion anchor. It is an identity
        # key: cells commanded at different speeds measure different tasks and
        # must never be pooled by --skip-existing.
        "nominal_speed_mps": (None if nominal_speed is None
                              else float(nominal_speed)),
        # What randomize_init actually perturbs, now that state and command
        # are separate knobs in the env.
        #
        # Recorded ONLY for the pooled RL path, because that is the only path
        # whose meaning changed: it used to apply commanded-speed jitter alone
        # and now also perturbs base pose and joint angles. WBIC does not use
        # this env at all, and the RL serial path still rebuilds per episode
        # from initstate.lines_for()'s TOML -- both already perturbed pose and
        # speed together, so tagging them here would invalidate existing cells
        # over a change that did not touch them.
        "init_perturbation": ("pose+joints+speed"
                              if (randomize_init and survival_only
                                  and not _is_wbic(controller))
                              else None),
        "scoring_version": M.COMMON_FALL_VERSION,
        "survival_only": bool(survival_only),
        # Recorded so a diagnostic cell can never be mistaken for a protocol
        # cell by --skip-existing: the episodes run past the health-band exit.
        "run_past_unhealthy": bool(run_past_unhealthy and not _is_wbic(controller)),
        "action_ablation": action_ablation,
        "wbic_workers": int(wbic_workers) if _is_wbic(controller) else 1,
        "wbic_port_base": int(wbic_port_base) if _is_wbic(controller) else None,
        # The observation width this checkpoint was trained against. Recorded
        # because the Delta merge changed it (54 -> 61) and nothing in the
        # metadata would have shown that a cell's env and its policy had
        # diverged. Kept OUT of identity_keys, and out of controller_artifact
        # which is itself an identity key: either would make all 158 existing
        # cells mismatch on a field they do not carry, and --skip-existing
        # would refuse to reuse them. Record now, enforce once every cell has
        # it.
        "observation_dim": (None if _is_wbic(controller)
                            else _checkpoint_obs_dim(model_path)),
    }
    requested = T.cell_meta_dict(spec, controller_tag, extra=provenance)

    if skip_existing and R.summary_complete(summary, runs, index_col,
                             require_onset=not survival_only):
        meta_path = host_out / "cell_meta.json"
        try:
            existing = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"cannot safely skip {controller_tag}/{cell}: "
                f"missing/invalid cell metadata ({exc})"
            ) from exc
        identity_keys = (
            "controller_tag", "enabled", "mode", "direction", "force_frame", "body",
            # See trace.py: set vs add is a different disturbance entirely.
            "push_semantics",
            # `disturbance` and `push_velocity_mps` must be identity-bearing:
            # every velocity cell has impulse_Ns == 0.0, so without them a
            # force cell and a velocity cell are indistinguishable here and
            # --skip-existing would silently reuse the wrong one.
            "disturbance", "push_velocity_mps",
            "impulse_Ns", "configured_force_vector_N", "on_duration_s",
            "off_duration_s", "onset_phase", "onset_cycle",
            "force_seed_base", "random_force_max_N", "extra_force_config",
            "controller_artifact", "randomize_init", "scoring_version", "survival_only",
            "action_ablation", "nominal_speed_mps",
        )
        mismatched = [key for key in identity_keys
                      if existing.get(key) != requested.get(key)]
        if mismatched:
            details = ", ".join(
                f"{key}: {existing.get(key)!r} != {requested.get(key)!r}"
                for key in mismatched
            )
            raise RuntimeError(
                f"refusing to skip incompatible {controller_tag}/{cell}; "
                f"use a new --run-dir ({details})"
            )
        if not survival_only:
            _audit_cell_traces(spec, host_out, runs, trace_runs)
        print(f"[skip] {controller_tag}/{cell} already complete "
              f"({spec.frame})")
        return True

    # Self-describing disturbance metadata (including the applied-force log
    # channel names for body-frame runs).
    host_out.mkdir(parents=True, exist_ok=True)
    T.write_cell_meta(spec, host_out / "cell_meta.json", controller_tag,
                      extra=provenance)

    for attempt in range(1, retries + 1):
        if _is_wbic(controller):
            run_wbic(spec, runs, host_out, trace_runs=trace_runs,
                     randomize_init=randomize_init, workers=wbic_workers,
                     port_base=wbic_port_base, nominal_speed=nominal_speed)
        else:
            if not model_path:
                raise ValueError("RL controller requires model_path")
            cont_out = R.container_cell_dir(test, controller_tag, cell)
            run_rl(spec, runs, cont_out, model_path, trace_runs=trace_runs,
                   randomize_init=randomize_init, host_summary=summary,
                   run_past_unhealthy=run_past_unhealthy,
                   retries=retries, survival_only=survival_only,
                   action_ablation=action_ablation,
                   nominal_speed=nominal_speed)

        if R.summary_complete(summary, runs, index_col,
                             require_onset=not survival_only):
            # A survival-only cell writes no traces (no logs.csv at all), so
            # the force audit has nothing to read and must not run.
            if not survival_only:
                _audit_cell_traces(spec, host_out, runs, trace_runs)
            # Echo the cell result to the host log. WBIC already prints its own
            # summary line; RL runs inside the container, whose per-episode
            # stdout does not reliably reach the host log — so surface survival
            # here by reading the summary the container just wrote.
            if not _is_wbic(controller):
                rate = R.survival_rate(summary)
                pct = f"{100*rate:.0f}%" if rate is not None else "n/a"
                print(f"  -> {controller_tag}/{cell}  survival {pct} "
                      f"({runs} eps)")
            return True
        # Incomplete: clean and retry (a teardown segfault can still have left a
        # complete file, handled above; otherwise remove the partial summary).
        _remove_summary(controller, summary, test, controller_tag, cell)
        if attempt < retries:
            print(f"[cell] {controller_tag}/{cell}: attempt {attempt}/{retries} "
                  f"incomplete — retrying.")
    print(f"[cell] {controller_tag}/{cell}: FAILED after {retries} attempt(s).",
          file=sys.stderr)
    return False


def _remove_summary(controller: str, host_summary: Path,
                    test: str, controller_tag: str, cell: str) -> None:
    """Remove a partial summary. RL writes as root inside the container."""
    if _is_wbic(controller):
        host_summary.unlink(missing_ok=True)
        return
    cont = f"{R.container_cell_dir(test, controller_tag, cell)}/summary.csv"
    subprocess.run(["docker", "exec", CONTAINER, "rm", "-f", cont],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
