#!/usr/bin/env python3
"""Run record of a training run: `RUN.md` next to the model, plus `runs.md` in
the run directory's parent, a table with one row per run directory.

The record says when and where the run started, why, which earlier run it
follows and what differs from it (train.py arguments and code), and how it
ended. The uncommitted source is saved by `provenance(artifacts=...)`.
"""

from __future__ import annotations

import json
import os
import shlex
import socket
import sys
from datetime import datetime, timedelta
from pathlib import Path

from common.provenance import REPO_ROOT, git

HEADER = ("| name | started | status | purpose | parent | commit |\n"
          "|---|---|---|---|---|---|\n")
# Paths differ between any two runs and say nothing about the experiment.
NOT_CHANGES = {"purpose", "parent", "tb_log_dir", "model_save_path"}


def write_atomic(path: Path, text: str) -> None:
    """Write via a temp file in the same directory, so readers never see half a file."""
    # Host and PID: jobs on different nodes share this directory.
    tmp = path.with_name(f"{path.name}.{socket.gethostname()}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def rebuild_index(directory: Path) -> None:
    """Rewrite `runs.md` from the `RUN.md` of every run directory in *directory*.

    Rebuilt from the records instead of edited in place, so concurrent runs
    (a TRUBA job array) cannot corrupt it: each rebuild is a complete table.
    """
    rows = []
    for md in sorted(directory.glob("*/RUN.md")):
        try:
            text = md.read_text(errors="replace")
        except OSError:     # another run's record vanished or is unreadable: skip it
            continue
        # The `- key: value` lines above the first section.
        fields = dict(line[2:].split(": ", 1) for line in text.split("\n## ")[0].splitlines()
                      if line.startswith("- ") and ": " in line)
        commit, _, dirty = fields.get("commit", "").partition(" ")
        cells = [md.parent.name, fields.get("started", "")[:16], fields.get("status", "?"),
                 fields.get("purpose", "").replace("|", "/"), fields.get("parent", ""),
                 f"{commit[:7]} {dirty}".strip()]
        rows.append("| " + " | ".join(cells) + " |")
    write_atomic(directory / "runs.md", HEADER + "\n".join(rows) + "\n")


def changes_vs_parent(parent: Path | None, manifest_name: str, args: dict,
                      git_info: dict) -> list[str]:
    """Lines for the 'changes vs parent' section."""
    if parent is None:
        return ["(no parent)"]
    manifest = parent / manifest_name
    if not manifest.is_file():
        return [f"(no manifest {manifest_name} in {parent})"]
    old = json.loads(manifest.read_text())
    old_args = old["args"]
    lines = [f"- `--{key.replace('_', '-')}`: {old_args.get(key, '(absent)')} -> {value}"
             for key, value in args.items()
             if key not in NOT_CHANGES and old_args.get(key, object()) != value]
    old_git = old["git"]["ula"]
    head = git_info["head"]
    if old_git["head"] == head:
        lines.append("- code: same commit")
    else:
        span = f"{old_git['head']}..{head}"
        try:
            lines += ["- code:", "", "```", git(REPO_ROOT, "log", "--oneline", span).rstrip(),
                      "", git(REPO_ROOT, "diff", "--stat", old_git["head"], head).rstrip(), "```"]
        except RuntimeError as exc:
            lines.append(f"- code: {span} (git failed: {exc})")
    same = old_git.get("diff_sha256") == git_info["diff_sha256"]
    lines.append("- uncommitted work (tracked files): " + (
        "same as the parent's" if same else "differs from the parent's: compare both source.diff"))
    return lines


class RunRecord:
    """Writes RUN.md and the runs.md row at start; `finish` completes them."""

    def __init__(self, run_dir: Path, manifest: dict, args) -> None:
        run_dir = self.run_dir = run_dir.resolve()   # a bare "." has no name
        self.name = run_dir.name
        self.started = datetime.now()
        info = manifest["git"]["ula"]
        parent = None
        if args.parent:
            parent = Path(args.parent)
            if not parent.is_dir():
                parent = run_dir.parent / args.parent
        manifest_name = Path(args.model_save_path).name + "_manifest.json"
        diff_lines = (run_dir / "source.diff").read_text().count("\n")
        untracked = len((run_dir / "source_untracked.txt").read_text().splitlines())
        uncommitted = (f"source.diff ({diff_lines} lines), source_untracked.txt "
                       f"({untracked} files)" if info["dirty"] else "none")
        cores = (os.environ.get("SLURM_CPUS_PER_TASK") or args.num_threads
                 or os.cpu_count())
        host = f"{socket.gethostname()}, {cores} cores"
        if "SLURM_JOB_ID" in os.environ:
            host += f", SLURM job {os.environ['SLURM_JOB_ID']}"
        purpose = " ".join((args.purpose or "(not given)").split())
        changes = changes_vs_parent(parent, manifest_name, json.loads(json.dumps(vars(args))),
                                    info)
        self.text = "\n".join([
            f"# {self.name}", "",
            f"- started: {self.started:%Y-%m-%d %H:%M:%S}",
            f"- host: {host}",
            f"- purpose: {purpose}",
            f"- parent: {parent.name if parent else 'none'}",
            f"- commit: {info['head']}{' (dirty)' if info['dirty'] else ''}",
            f"- branch: {info['branch']}",
            f"- uncommitted: {uncommitted}",
            f"- command: {shlex.join(['python3', *sys.argv])}",
            "- status: running", "",
            "## Changes vs parent", "", *changes, "",
            "## Result", "", "(evaluation notes: add here)", ""])
        self._write()

    def _write(self) -> None:
        write_atomic(self.run_dir / "RUN.md", self.text)
        rebuild_index(self.run_dir.parent)

    def finish(self, status: str, model) -> None:
        """status: finished | interrupted | crashed. *model* may be None."""
        now = datetime.now()
        lines = [f"- status: {status}",
                 f"- finished: {now:%Y-%m-%d %H:%M:%S}",
                 f"- duration: {timedelta(seconds=int((now - self.started).total_seconds()))}"]
        if model is not None:
            lines.append(f"- num_timesteps: {model.num_timesteps}")
            rewards = [info["r"] for info in model.ep_info_buffer or []]
            if rewards:
                lines.append(f"- rollout/ep_rew_mean: {sum(rewards) / len(rewards):.2f}")
        self.text = self.text.replace("- status: running", "\n".join(lines), 1)
        self._write()
