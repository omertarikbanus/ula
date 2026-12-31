#!/usr/bin/env python3
"""Run provenance shared by the training entrypoints.

One definition of "which code produced this run": the repository's committed
state plus its uncommitted work, and the hashes of the compiled environment
modules actually imported. Both `train.py` and `train_unitree.py` record the
same block, so a manifest can be compared across arms without field-name
guessing.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]   # src/training/common -> ula/


def git(repo: Path, *args: str) -> str:
    """Run git in *repo* and return its stdout.

    The container runs as root over host-owned checkouts, which git refuses
    ("dubious ownership"). Git 2.34 ignores safe.directory passed with -c, so
    a private global config is supplied instead of editing the container's.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".gitconfig") as cfg:
        cfg.write(f"[safe]\n\tdirectory = {repo}\n"
                  # An uploaded index has the inodes of the machine it came from;
                  # compare size and mtime only, or git rereads every file.
                  "[core]\n\tcheckStat = minimal\n\ttrustctime = false\n")
        cfg.flush()
        env = dict(os.environ, GIT_CONFIG_GLOBAL=cfg.name)
        try:
            return subprocess.run(["git", "-C", str(repo), *args], check=True,
                                  capture_output=True, text=True, env=env).stdout
        except (OSError, subprocess.CalledProcessError) as exc:
            detail = getattr(exc, "stderr", "") or ""
            raise RuntimeError(f"git {' '.join(args)} failed in {repo}: "
                               f"{detail.strip() or exc}") from exc


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state(repo: Path, name: str = "ula", artifacts: Path | None = None,
              archive_suffixes: set[str] | None = None) -> dict:
    """Committed HEAD, branch, dirty flag and a hash of the uncommitted work.

    With *artifacts*, the diff and the untracked list are also written into
    that directory (as ``source_<name>.diff``/``source_<name>_untracked.txt``,
    or ``source.diff``/``source_untracked.txt`` for an empty *name*); with
    *archive_suffixes*, source-like untracked files are archived too. `git
    diff` omits untracked files, which is where new source lives until it is
    committed.
    """
    diff = git(repo, "diff", "HEAD", "--binary")
    untracked = git(repo, "ls-files", "--others", "--exclude-standard")
    if artifacts is not None:
        stem = f"source_{name}" if name else "source"
        (artifacts / f"{stem}.diff").write_text(diff)
        (artifacts / f"{stem}_untracked.txt").write_text(untracked)
        if archive_suffixes is not None:
            with tarfile.open(artifacts / f"{stem}_untracked.tar.gz",
                              "w:gz") as tar:
                for rel in untracked.splitlines():
                    path = repo / rel
                    if (rel.startswith("data/") or not path.is_file()
                            or path.suffix not in archive_suffixes
                            or path.stat().st_size > 1 << 20):
                        continue
                    tar.add(path, arcname=rel)
    return {"head": git(repo, "rev-parse", "HEAD").strip(),
            "branch": git(repo, "branch", "--show-current").strip(),
            "dirty": bool(diff.strip() or untracked.strip()),
            "diff_sha256": hashlib.sha256(diff.encode()).hexdigest()}


def env_binaries() -> dict:
    """Hashes of the environment modules actually imported.

    `ula_envs` ships our own extension; `envpool` ships the unmodified
    upstream pool. Hashing each separately keeps "the simulator changed" and
    "the pool changed" distinguishable in a manifest.
    """
    import envpool
    import ula_envs

    our_modules = sorted(Path(ula_envs.__file__).parent.glob("_quadruped*.so"))
    if not our_modules:
        raise RuntimeError(
            f"no ula_envs extension module (_quadruped*.so) under "
            f"{Path(ula_envs.__file__).parent}; the installed wheel is "
            "incomplete, so the run's provenance cannot be recorded")
    pool_modules = sorted(Path(envpool.__file__).parent.rglob("*.so"))
    return {
        "ula_envs_so_sha256": {str(p): sha256(p) for p in our_modules},
        "envpool_version": envpool.__version__,
        "envpool_so_sha256": {str(p): sha256(p) for p in pool_modules},
    }


def provenance(artifacts: Path | None = None,
               archive_suffixes: set[str] | None = None,
               name: str = "ula") -> dict:
    """The shared provenance block for a training run's manifest."""
    return {
        "git": {"ula": git_state(REPO_ROOT, name=name, artifacts=artifacts,
                                 archive_suffixes=archive_suffixes)},
        **env_binaries(),
    }
