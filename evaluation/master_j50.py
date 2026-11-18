#!/usr/bin/env python3
"""
master_j50.py — the running J50 table across every evaluated model.

One row per (model, direction). `master_j50.csv` is the source of truth;
`MASTER_J50.md` is rendered from it and should never be hand-edited, because a
wide table gains a column per model and hand-maintaining that is how columns
drift out of alignment with their provenance.

Numbers are produced by j50.py itself (imported, not reimplemented), so every
column in the master table is fitted the same way: Firth-penalised logistic
over all rungs, stratified bootstrap CI.

    # add a model from a finished sweep
    python3 master_j50.py add --run 20260908-... --tag rl_X --model Gamma5

    # re-render the markdown from the CSV
    python3 master_j50.py render

    # drop a model (e.g. superseded measurement)
    python3 master_j50.py remove --model Gamma5
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import os
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
if __package__:
    from .core import results as R
else:
    from core import results as R

ANALYSIS_DIR = R.ANALYSIS_DIR
MASTER_CSV = ANALYSIS_DIR / "master_j50.csv"
MASTER_MD = ANALYSIS_DIR / "MASTER_J50.md"

FIELDS = ["model", "direction", "J50_Ns", "ci_lo_Ns", "ci_hi_Ns", "slope",
          "n_runs", "source_run", "tag", "date_added", "notes"]

DIRS = ["fwd", "back", "left", "right", "up", "down"]
DIR_LABEL = {"fwd": "Forward (+X)", "back": "Backward (-X)",
             "left": "Left (+Y)", "right": "Right (-Y)",
             "up": "Up (+Z)", "down": "Down (-Z)"}


def _load() -> list[dict]:
    if not MASTER_CSV.is_file():
        return []
    with open(MASTER_CSV, newline="") as f:
        return list(csv.DictReader(f))


def _save(rows: list[dict]) -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MASTER_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _model_order(rows: list[dict]) -> list[str]:
    """Insertion order, so WBIC stays leftmost and new models append right."""
    seen: list[str] = []
    for r in rows:
        if r["model"] not in seen:
            seen.append(r["model"])
    return seen


def add(args) -> int:
    """Fit `--run`/`--tag` with j50.py and append it as a new model column."""
    sys.path.insert(0, str(EVAL_DIR))
    import j50  # noqa: E402  — same fitting code every column is built from

    scratch = ANALYSIS_DIR / "j50_table.csv"
    # j50.py writes this scratch path; snapshot whatever is there so a failed
    # fit cannot silently leave a previous model's numbers behind.
    before = scratch.read_bytes() if scratch.is_file() else None
    rc = j50.main(["--run", args.run, "--no-figures",
                   "--draws", str(args.draws), "--seed", str(args.seed)])
    if rc not in (None, 0):
        print(f"j50.py failed ({rc})", file=sys.stderr)
        return 1
    if not scratch.is_file():
        print("j50.py produced no table", file=sys.stderr)
        return 1
    fitted = list(csv.DictReader(open(scratch)))
    if before is not None:
        scratch.write_bytes(before)  # leave scratch as we found it

    got = [r for r in fitted if r["controller"] == args.tag]
    if not got:
        tags = sorted({r["controller"] for r in fitted})
        print(f"tag {args.tag!r} not in this run; present: {tags}",
              file=sys.stderr)
        return 1

    rows = [r for r in _load() if r["model"] != args.model]
    today = _dt.date.today().isoformat()
    for r in got:
        rows.append({"model": args.model, "direction": r["direction"],
                     "J50_Ns": r["J50_Ns"], "ci_lo_Ns": r["ci_lo_Ns"],
                     "ci_hi_Ns": r["ci_hi_Ns"], "slope": r["slope"],
                     "n_runs": r["n_runs"],
                     "source_run": args.source_label or args.run,
                     "tag": args.tag, "date_added": today,
                     "notes": args.notes or ""})
    _save(rows)
    print(f"added {args.model}: {len(got)} directions from {args.run}/{args.tag}")
    return render(args)


def remove(args) -> int:
    rows = _load()
    kept = [r for r in rows if r["model"] != args.model]
    if len(kept) == len(rows):
        print(f"no such model: {args.model}", file=sys.stderr)
        return 1
    _save(kept)
    print(f"removed {args.model}")
    return render(args)


def _cell(r: dict | None) -> str:
    if not r or r["J50_Ns"] in ("", None):
        return "—"
    try:
        return (f"{float(r['J50_Ns']):.1f} "
                f"[{float(r['ci_lo_Ns']):.1f}, {float(r['ci_hi_Ns']):.1f}]")
    except (TypeError, ValueError):
        return "—"


def render(args=None) -> int:
    rows = _load()
    if not rows:
        print("master_j50.csv is empty", file=sys.stderr)
        return 1
    models = _model_order(rows)
    by = {(r["model"], r["direction"]): r for r in rows}

    out = ["# Master J50 table",
           "",
           "J50 = impulse at 50% survival, in N·s, with a 95% bootstrap CI.",
           "Higher is better: it takes a bigger push to knock the robot down.",
           "",
           "**Generated — do not edit.** Source of truth is `master_j50.csv`;",
           "regenerate with `python3 master_j50.py render`. Add a model with",
           "`python3 master_j50.py add --run <RUN> --tag <TAG> --model <NAME>`,",
           "which fits it through `j50.py` so every column shares one method.",
           "",
           "## J50 (N·s), 95% CI",
           "",
           "| Direction | " + " | ".join(models) + " |",
           "|---|" + "---|" * len(models)]
    for d in DIRS:
        out.append(f"| {DIR_LABEL[d]} | "
                   + " | ".join(_cell(by.get((m, d))) for m in models) + " |")

    out += ["", "## Fitted slope", "",
            "Shallow slopes mean survival decays gradually rather than falling",
            "off a cliff, so the 50% crossing is less sharply determined and the",
            "CI above is correspondingly wider — that is a property of the axis,",
            "not a sampling failure.", "",
            "| Direction | " + " | ".join(models) + " |",
            "|---|" + "---|" * len(models)]
    for d in DIRS:
        cells = []
        for m in models:
            r = by.get((m, d))
            cells.append(f"{float(r['slope']):.3f}" if r and r["slope"] else "—")
        out.append(f"| {DIR_LABEL[d]} | " + " | ".join(cells) + " |")

    out += ["", "## Provenance", "",
            "| Model | runs fitted | source run | tag | added | notes |",
            "|---|---|---|---|---|---|"]
    for m in models:
        r = next(x for x in rows if x["model"] == m)
        out.append(f"| {m} | {r['n_runs']} | `{r['source_run']}` | "
                   f"{r['tag'] or '—'} | {r['date_added']} | {r['notes'] or ''} |")
    out.append("")

    MASTER_MD.parent.mkdir(parents=True, exist_ok=True)
    MASTER_MD.write_text("\n".join(out))
    print(f"rendered {MASTER_MD} ({len(models)} models)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", help="fit a run and add it as a model column")
    a.add_argument("--run", required=True, help="results run folder")
    a.add_argument("--model", required=True, help="column name, e.g. Gamma5")
    a.add_argument("--tag", default="rl_X",
                   help="controller tag inside the run (default rl_X; 'wbic' for the baseline)")
    a.add_argument("--draws", type=int, default=1000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--source-label", default=None,
                   help="what to record as the source in the provenance table "
                        "(defaults to --run; use it when --run is a scratch "
                        "folder assembled from a saved baseline)")
    a.add_argument("--notes", default="", help="free text for the provenance table")
    a.set_defaults(func=add)

    r = sub.add_parser("remove", help="drop a model column")
    r.add_argument("--model", required=True)
    r.set_defaults(func=remove)

    d = sub.add_parser("render", help="re-render MASTER_J50.md from the CSV")
    d.set_defaults(func=render)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
