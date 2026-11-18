#!/usr/bin/env python3
"""
results.py — Output layout + summary.csv completeness.

Layout:  $ULA_EVAL_RESULTS/<test>/<controller_tag>/<cell>/summary.csv
  <test>            e.g. "sweep", "probe", "ablation"
  <controller_tag>  "wbic" | "rl_ours" | "rl_rudin" (tag is storage, not label)
  <cell>            e.g. "fwd_04Ns" | "noforce"

No evaluation output lives in the checkout: default output is the gitignored
data/evaluation/ tree, and both roots move with ULA_EVAL_RESULTS /
ULA_EVAL_ANALYSIS (see evaluation/README.md).

WBIC summary index col is "run"; RL is "episode" (+ ep_reward, ep_steps).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import struct
from pathlib import Path

from . import metrics as M

EVAL_DIR = Path(__file__).resolve().parent.parent          # evaluation/
REPO_ROOT = EVAL_DIR.parent
QUADCONTROL_DIR = REPO_ROOT / "src" / "controller"      # controller tree (bin/, data/)

# The dev container mounts the repository here (see AGENTS.md).
CONTAINER_ROOT = "/app"


def _data_root(env_var: str, name: str) -> Path:
    """One evaluation output root: `$env_var`, else `<repo>/data/evaluation/<name>`.

    Records and figures are data, so they never live in the checkout; the
    environment variable is what points a script at a record kept elsewhere
    (e.g. the old workspace's evaluations/analysis).
    """
    configured = os.environ.get(env_var)
    if configured:
        return Path(configured).expanduser().resolve()
    return REPO_ROOT / "data" / "evaluation" / name


# The two evaluation data roots, and the only place that defines them.
RESULTS_DIR = _data_root("ULA_EVAL_RESULTS", "results")
ANALYSIS_DIR = _data_root("ULA_EVAL_ANALYSIS", "analysis")

# Host + container log sources (the sim always writes data/current/logs.csv).
HOST_LOG = QUADCONTROL_DIR / "data" / "current" / "logs.csv"
CONTAINER_LOG = "/app/data/current/logs.csv"

# Pre-push state scalars, averaged over the last PREPUSH_STATE_WINDOW seconds
# before onset. The sha256 above can only answer "identical or not"; a mirror
# counterfactual needs the signed quantities themselves, because the mirror of a
# left push is a right push whose lateral state is *negated*, not equal.
MIRROR_ODD_FIELDS = ("prepush_vy", "prepush_roll", "prepush_yaw")
MIRROR_EVEN_FIELDS = ("prepush_vx", "prepush_z")
MIRROR_PREPUSH_FIELDS = MIRROR_ODD_FIELDS + MIRROR_EVEN_FIELDS
PREPUSH_STATE_WINDOW = 0.05    # s

PREPUSH_FIELDS = (
    "prepush_method",
    "prepush_row_count",
    "prepush_last_time",
    "prepush_sha256",
) + MIRROR_PREPUSH_FIELDS

# Default mirror tolerances. The undisturbed settled limit cycle satisfies the
# mirror relation to 0.006 m/s (vx), 0.004 m/s (vy), 0.0016 rad (yaw),
# 0.0007 rad (roll) and 0.0003 m (z); these are several times that, so a
# violation means a genuinely asymmetric pre-push state, not sampling jitter.
MIRROR_TOL_VEL = 0.03      # m/s
MIRROR_TOL_ANG = 0.02      # rad
MIRROR_TOL_POS = 0.01      # m
MIRROR_TOL_ONSET = 0.01    # s — right onset must equal left onset + T/2


def prepush_fingerprint(rows: list[dict],
                        method: str = "full_history_v2") -> dict:
    """Hash the complete ordered simulator log prefix before force onset.

    Only the asynchronous wall-clock column is excluded.  The exact same
    implementation is used by WBIC and RL so paired directional trials must
    agree on every logged pre-push value before their outcomes are compared.
    """
    if not rows:
        raise RuntimeError("pre-push fingerprint requires non-empty log rows")
    columns = list(rows[0].keys())
    if M.SIM_TIME_COL not in columns:
        raise RuntimeError(
            f"pre-push fingerprint requires {M.SIM_TIME_COL!r}"
        )
    if M.ONSET_COLUMN not in columns:
        raise RuntimeError(
            f"pre-push fingerprint requires {M.ONSET_COLUMN!r}"
        )

    # The column is 0 until the gait-phase crossing latches the onset, then
    # holds the realised value, so the latched onset is the column's maximum.
    onset = max(float(row[M.ONSET_COLUMN]) for row in rows)
    prefix = [row for row in rows
              if float(row[M.SIM_TIME_COL]) < onset]
    if not prefix:
        selected = []
    elif method == "full_history_v2":
        selected = prefix
    elif method == "last_state_v2":
        # The native LogServer samples asynchronously and can duplicate/drop
        # intermediate rows between otherwise identical processes.  Its last
        # simulator-time state before onset is deterministic and directly
        # comparable, so WBIC fingerprints that complete logged state instead
        # of the non-causal sampling schedule.
        last_time = max(float(row[M.SIM_TIME_COL]) for row in prefix)
        selected = [next(row for row in reversed(prefix)
                         if float(row[M.SIM_TIME_COL]) == last_time)]
    else:
        raise ValueError(f"unknown pre-push fingerprint method {method!r}")
    hashed_columns = [column for column in columns
                      if column != M.WALL_TIME_COL]

    digest = hashlib.sha256()
    # v2 standardizes both backends on Python's CSV parser before IEEE-754
    # encoding (the earlier RL-only implementation passed through pandas).
    digest.update(b"prepush-v2\0")
    digest.update(method.encode("ascii") + b"\0")
    digest.update(struct.pack(">I", len(hashed_columns)))
    for column in hashed_columns:
        name = str(column).encode("utf-8")
        digest.update(b"C")
        digest.update(struct.pack(">I", len(name)))
        digest.update(name)

    digest.update(struct.pack(">Q", len(selected)))
    for row_index, row in enumerate(selected):
        digest.update(b"R")
        digest.update(struct.pack(">Q", row_index))
        for column in hashed_columns:
            value = row.get(column)
            number = float("nan") if value in (None, "") else float(value)
            packed = (bytes.fromhex("7ff8000000000000")
                      if math.isnan(number) else struct.pack(">d", number))
            digest.update(packed)
        digest.update(b"E")

    last_time = (float(selected[-1][M.SIM_TIME_COL])
                 if selected else float("nan"))
    out = {
        "prepush_method": method,
        "prepush_row_count": len(selected),
        "prepush_last_time": last_time,
        "prepush_sha256": digest.hexdigest(),
    }
    out.update(prepush_state(prefix))
    return out


def prepush_state(prefix: list[dict]) -> dict:
    """Mean body state over the last PREPUSH_STATE_WINDOW before onset.

    Averaging over a short window rather than sampling a single row keeps the
    value insensitive to the logger's row spacing, which differs between the
    synchronous RL log and the asynchronous native LogServer.
    """
    keys = {
        "prepush_vx": M.COL_VX,
        "prepush_vy": "MdlStateEstimator_vWorld[1]",
        "prepush_z": M.COL_Z,
        "prepush_roll": M.COL_ROLL,
        "prepush_yaw": M.COL_YAW,
    }
    if not prefix:
        return {name: float("nan") for name in keys}
    end = max(float(row[M.SIM_TIME_COL]) for row in prefix)
    window = [row for row in prefix
              if float(row[M.SIM_TIME_COL]) >= end - PREPUSH_STATE_WINDOW]
    window = window or prefix[-1:]
    out = {}
    for name, column in keys.items():
        try:
            values = [float(row[column]) for row in window]
        except (KeyError, TypeError, ValueError):
            out[name] = float("nan")
            continue
        out[name] = round(sum(values) / len(values), 6)
    return out


def latest_run() -> "str | None":
    """Most-recently-modified run folder under RESULTS_DIR (name only), or None.

    Run folders are named <YYYYmmdd-HHMMSS>_<title>; sorting by mtime picks the
    last sweep/modest/probe invocation so `plot` can default to it.
    """
    if not RESULTS_DIR.is_dir():
        return None
    dirs = [d for d in RESULTS_DIR.iterdir() if d.is_dir()]
    if not dirs:
        return None
    return max(dirs, key=lambda d: d.stat().st_mtime).name


def cell_dir(test: str, controller_tag: str, cell: str) -> Path:
    return RESULTS_DIR / test / controller_tag / cell


def container_path(path: Path) -> str:
    """The `/app/...` form of a host path inside the repository mount.

    RL episodes run in ula-dev, which sees only the repository at /app. A
    results root outside the repository is therefore unreachable from that
    process; refuse it here instead of letting the container write elsewhere.
    """
    try:
        relative = Path(path).resolve().relative_to(REPO_ROOT)
    except ValueError:
        raise RuntimeError(
            f"evaluation results root {path} is outside the repository "
            f"({REPO_ROOT}), so the ula-dev container at {CONTAINER_ROOT} "
            "cannot write there; point ULA_EVAL_RESULTS at a path inside the "
            "repository (the default is under data/) to run RL cells"
        ) from None
    return f"{CONTAINER_ROOT}/{relative}"


def container_cell_dir(test: str, controller_tag: str, cell: str) -> str:
    return f"{container_path(RESULTS_DIR)}/{test}/{controller_tag}/{cell}"


def summary_path(test: str, controller_tag: str, cell: str) -> Path:
    return cell_dir(test, controller_tag, cell) / "summary.csv"


def summary_complete(path: Path, runs: int, index_col: str,
                     require_onset: bool = True) -> bool:
    """True iff summary.csv has `runs` rows indexed 1..runs (and finite onset).

    `require_onset=False` for survival-only cells: those run without a
    simulator log, so onset_time is legitimately NaN and its absence is not
    evidence of a garbage file.
    """
    if not path.is_file():
        return False
    try:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return False
    if len(rows) != runs:
        return False
    try:
        idx = [int(float(r[index_col])) for r in rows]
    except (KeyError, ValueError, TypeError):
        return False
    if idx != list(range(1, runs + 1)):
        return False
    # reject non-finite onset (buffered/garbage log)
    if not require_onset:
        return True
    for r in rows:
        try:
            if not _finite(float(r.get("onset_time", "nan"))):
                return False
        except (ValueError, TypeError):
            return False
    return True


def _finite(x: float) -> bool:
    return x == x and x not in (float("inf"), float("-inf"))


def survival_rate(path: Path) -> "float | None":
    """Fraction survived, or None if missing/empty."""
    if not path.is_file():
        return None
    vals = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                vals.append(int(float(row["survived"])))
            except (KeyError, ValueError, TypeError):
                pass
    return (sum(vals) / len(vals)) if vals else None


def prepush_pair_report(left_path: Path, right_path: Path,
                        index_col: str = "episode") -> dict:
    """Compare paired summary rows and report whether prefixes are identical.

    The RL evaluator fingerprints every causal log value strictly before force
    onset.  Matching onset metadata plus matching hashes makes a left/right
    episode pair a controlled counterfactual; any mismatch invalidates the
    directional survival comparison.
    """
    report = {
        "valid": False,
        "left_summary": str(left_path),
        "right_summary": str(right_path),
        "pair_count": 0,
        "mismatches": [],
    }

    try:
        with open(left_path, newline="") as f:
            left_rows = list(csv.DictReader(f))
        with open(right_path, newline="") as f:
            right_rows = list(csv.DictReader(f))
    except OSError as exc:
        report["mismatches"].append({"error": str(exc)})
        return report

    if len(left_rows) != len(right_rows):
        report["mismatches"].append({
            "error": "row_count",
            "left": len(left_rows),
            "right": len(right_rows),
        })
        return report

    report["pair_count"] = len(left_rows)
    required = (index_col, "onset_time", *PREPUSH_FIELDS)
    for pair_i, (left, right) in enumerate(zip(left_rows, right_rows), 1):
        missing = [name for name in required
                   if name not in left or name not in right]
        if missing:
            report["mismatches"].append({
                "pair": pair_i,
                "error": "missing_fields",
                "fields": missing,
            })
            continue

        differing = []
        for name in required:
            if name in ("prepush_method", "prepush_sha256"):
                same = left[name] == right[name]
            elif name in (index_col, "prepush_row_count"):
                try:
                    same = int(float(left[name])) == int(float(right[name]))
                except (TypeError, ValueError):
                    same = False
            else:
                try:
                    same = float(left[name]) == float(right[name])
                except (TypeError, ValueError):
                    same = False
            if not same:
                differing.append({
                    "field": name,
                    "left": left.get(name),
                    "right": right.get(name),
                })
        if differing:
            report["mismatches"].append({
                "pair": pair_i,
                "differences": differing,
            })

    report["valid"] = not report["mismatches"]
    if report["valid"]:
        _add_paired_outcomes(report, left_rows, right_rows)
    return report


def mirror_pair_report(left_path: Path, right_path: Path,
                       index_col: str = "episode",
                       half_period: float = 0.270) -> dict:
    """Report whether each left/right pair is a true mirror counterfactual.

    `prepush_pair_report` asks whether the two runs started from the *same*
    state. That is the wrong question for a directional comparison: the trot
    gait maps onto itself under a left/right mirror combined with a half-period
    time shift, so at a fixed instant a left push and a right push land on
    legs in opposite phases. Comparing them at the same instant therefore
    measures a phase difference, not a directional one.

    The right cell's onset window is shifted by half a gait period (see
    forces.MIRROR_ONSET_SHIFT), which makes the correct check: the right run's
    pre-push state must be the *mirror image* of the left run's — lateral
    velocity, roll and yaw negated, forward velocity and height unchanged.
    """
    report = {
        "valid": False,
        "check": "mirror",
        "half_period_s": half_period,
        "left_summary": str(left_path),
        "right_summary": str(right_path),
        "pair_count": 0,
        "mismatches": [],
    }

    try:
        with open(left_path, newline="") as f:
            left_rows = list(csv.DictReader(f))
        with open(right_path, newline="") as f:
            right_rows = list(csv.DictReader(f))
    except OSError as exc:
        report["mismatches"].append({"error": str(exc)})
        return report

    if len(left_rows) != len(right_rows):
        report["mismatches"].append({
            "error": "row_count",
            "left": len(left_rows),
            "right": len(right_rows),
        })
        return report

    report["pair_count"] = len(left_rows)
    tolerances = {
        "prepush_vx": MIRROR_TOL_VEL, "prepush_vy": MIRROR_TOL_VEL,
        "prepush_roll": MIRROR_TOL_ANG, "prepush_yaw": MIRROR_TOL_ANG,
        "prepush_z": MIRROR_TOL_POS,
    }
    required = (index_col, "onset_time", *MIRROR_PREPUSH_FIELDS)
    for pair_i, (left, right) in enumerate(zip(left_rows, right_rows), 1):
        missing = [name for name in required
                   if name not in left or name not in right]
        if missing:
            report["mismatches"].append({
                "pair": pair_i, "error": "missing_fields", "fields": missing,
            })
            continue

        differing = []
        try:
            onset_gap = float(right["onset_time"]) - float(left["onset_time"])
        except (TypeError, ValueError):
            onset_gap = float("nan")
        if not abs(onset_gap - half_period) <= MIRROR_TOL_ONSET:
            differing.append({
                "field": "onset_time",
                "expected_gap": half_period,
                "actual_gap": onset_gap,
            })

        for name in MIRROR_PREPUSH_FIELDS:
            sign = -1.0 if name in MIRROR_ODD_FIELDS else 1.0
            try:
                delta = float(right[name]) - sign * float(left[name])
            except (TypeError, ValueError):
                delta = float("nan")
            if not abs(delta) <= tolerances[name]:
                differing.append({
                    "field": name,
                    "left": left.get(name),
                    "right": right.get(name),
                    "mirror_residual": delta,
                    "tolerance": tolerances[name],
                })
        if differing:
            report["mismatches"].append({
                "pair": pair_i, "differences": differing,
            })

    report["valid"] = not report["mismatches"]
    if report["valid"]:
        _add_paired_outcomes(report, left_rows, right_rows)
    return report


def _add_paired_outcomes(report: dict, left_rows: list, right_rows: list) -> None:
    """Attach paired survival counts, Wilson intervals and exact McNemar."""
    try:
        left_survival = [int(float(row["survived"])) for row in left_rows]
        right_survival = [int(float(row["survived"])) for row in right_rows]
        if any(value not in (0, 1)
               for value in left_survival + right_survival):
            raise ValueError("survived values must be binary")
    except (KeyError, TypeError, ValueError) as exc:
        report["mismatches"].append({
            "error": "invalid_survival",
            "detail": str(exc),
        })
        report["valid"] = False
        return

    pairs = list(zip(left_survival, right_survival))
    both_survive = sum(l == 1 and r == 1 for l, r in pairs)
    left_only = sum(l == 1 and r == 0 for l, r in pairs)
    right_only = sum(l == 0 and r == 1 for l, r in pairs)
    both_fail = sum(l == 0 and r == 0 for l, r in pairs)
    n = len(left_survival)
    left_count = sum(left_survival)
    right_count = sum(right_survival)
    report["paired_outcomes"] = {
        "both_survive": both_survive,
        "left_only_survives": left_only,
        "right_only_survives": right_only,
        "both_fail": both_fail,
    }
    report["survival"] = {
        "left": {
            "count": left_count,
            "rate": left_count / n if n else None,
            "wilson_95": _wilson_interval(left_count, n),
        },
        "right": {
            "count": right_count,
            "rate": right_count / n if n else None,
            "wilson_95": _wilson_interval(right_count, n),
        },
        "left_minus_right_rate": (
            (left_count - right_count) / n if n else None
        ),
    }
    report["mcnemar_exact_p"] = _mcnemar_exact(left_only, right_only)


def _wilson_interval(successes: int, trials: int) -> "list[float] | None":
    """Two-sided 95% Wilson score interval for one binomial proportion."""
    if trials <= 0:
        return None
    z = 1.959963984540054
    p = successes / trials
    z2 = z * z
    denominator = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denominator
    half_width = (z / denominator) * math.sqrt(
        p * (1.0 - p) / trials + z2 / (4.0 * trials * trials)
    )
    return [center - half_width, center + half_width]


def _mcnemar_exact(left_only: int, right_only: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pairs."""
    discordant = left_only + right_only
    if discordant == 0:
        return 1.0
    tail = min(left_only, right_only)
    probability = sum(math.comb(discordant, k)
                      for k in range(tail + 1)) / (2.0 ** discordant)
    return min(1.0, 2.0 * probability)


def write_prepush_pair_report(path: Path, report: dict) -> None:
    """Persist a machine-readable pairing audit beside the cell summaries."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
