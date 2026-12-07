import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import run_record
from common.run_record import RunRecord

HEAD = "a" * 40


def manifest(args, head=HEAD, dirty=False, diff="d1"):
    return {"args": args,
            "git": {"ula": {"head": head, "branch": "main", "dirty": dirty,
                            "diff_sha256": diff}}}


def make_args(model_save_path, **overrides):
    args = {"learning_rate": 1e-5, "seed": 0, "tb_log_dir": "x/tb",
            "model_save_path": str(model_save_path), "purpose": None,
            "parent": None, "num_threads": 0}
    args.update(overrides)
    return args


def start(run_dir, args, **info):
    """Create run_dir with the files provenance(artifacts=..., name="") writes."""
    run_dir.mkdir(parents=True)
    (run_dir / "source.diff").write_text("diff --git a b\n+x\n")
    (run_dir / "source_untracked.txt").write_text("new.py\n")
    return RunRecord(run_dir, manifest(args, **info), types.SimpleNamespace(**args))


class RunRecordTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_start_and_finish(self):
        run = self.root / "261208_demo_s0"
        args = make_args(run / "quadruped_ppo_model", purpose="check | the record")
        record = start(run, args, dirty=True)
        text = (run / "RUN.md").read_text()
        for expected in ("# 261208_demo_s0", "- started: ", "- host: ", "cores",
                         "- purpose: check | the record", "- parent: none",
                         f"- commit: {HEAD} (dirty)", "- branch: main",
                         "- uncommitted: source.diff (2 lines), source_untracked.txt (1 files)",
                         "- command: python3 ", "- status: running", "(no parent)",
                         "## Result"):
            self.assertIn(expected, text)
        started = text.split("- started: ")[1][:16]
        rows = (self.root / "runs.md").read_text().splitlines()
        self.assertEqual(rows[0], run_record.HEADER.splitlines()[0])
        self.assertEqual(rows[2], f"| 261208_demo_s0 | {started} | running | "
                                  f"check / the record | none | {HEAD[:7]} (dirty) |")

        model = types.SimpleNamespace(
            num_timesteps=16384, ep_info_buffer=[{"r": 1.0}, {"r": 3.0}])
        record.finish("finished", model)
        text = (run / "RUN.md").read_text()
        self.assertNotIn("status: running", text)
        for expected in ("- status: finished", "- finished: ", "- duration: ",
                         "- num_timesteps: 16384", "- rollout/ep_rew_mean: 2.00"):
            self.assertIn(expected, text)
        rows = (self.root / "runs.md").read_text().splitlines()
        self.assertEqual(len(rows), 3)
        self.assertIn(f"| {started} | finished |", rows[2])

    def test_finish_without_model_or_rewards(self):
        # a model that never rolled out has ep_info_buffer None; no model at all: None
        cases = [("crashed", None, ()),
                 ("interrupted", types.SimpleNamespace(num_timesteps=5, ep_info_buffer=[]),
                  ("- num_timesteps: 5",)),
                 ("crashed", types.SimpleNamespace(num_timesteps=0, ep_info_buffer=None),
                  ("- num_timesteps: 0",))]
        for i, (status, model, expected) in enumerate(cases):
            run = self.root / f"261208_demo{i}_s0"
            start(run, make_args(run / "m")).finish(status, model)
            text = (run / "RUN.md").read_text()
            self.assertIn(f"- status: {status}", text)
            self.assertIn("(not given)", text)
            self.assertNotIn("ep_rew_mean", text)
            if model is None:
                self.assertNotIn("num_timesteps", text)
            for line in expected:
                self.assertIn(line, text)

    def test_changes_vs_parent(self):
        parent = self.root / "261207_demo_s0"
        parent.mkdir()
        parent_args = make_args(parent / "m", purpose="old")
        (parent / "m_manifest.json").write_text(json.dumps(manifest(parent_args)))
        run = self.root / "261208_demo_lr_s0"
        args = make_args(run / "m", learning_rate=3e-5, parent="261207_demo_s0")
        with mock.patch.object(run_record, "git", return_value="abc one\n") as git:
            start(run, args, head="b" * 40)
        text = (run / "RUN.md").read_text()
        self.assertIn("- parent: 261207_demo_s0", text)
        self.assertIn("- `--learning-rate`: 1e-05 -> 3e-05", text)
        self.assertNotIn("--purpose", text.split("## Changes vs parent")[1])
        self.assertNotIn("--tb-log-dir", text)
        self.assertEqual(git.call_args_list[0].args[1:], ("log", "--oneline", f"{HEAD}..{'b' * 40}"))
        self.assertEqual(git.call_args_list[1].args[1:3], ("diff", "--stat"))
        row = (self.root / "runs.md").read_text().splitlines()[-1]
        self.assertEqual(row.split(" | ")[4], "261207_demo_s0")

    def test_parent_given_as_path_and_same_commit(self):
        parent = self.root / "261207_demo_s0"
        parent.mkdir()
        (parent / "m_manifest.json").write_text(
            json.dumps(manifest(make_args(parent / "m"), dirty=True, diff="other")))
        run = self.root / "261208_demo_s0"
        start(run, make_args(run / "m", parent=str(parent)))
        text = (run / "RUN.md").read_text()
        self.assertIn("- code: same commit", text)
        self.assertIn("uncommitted work (tracked files): differs from the parent's", text)
        self.assertNotIn("->", text)

    def test_same_commit_same_uncommitted_diff(self):
        parent = self.root / "261207_demo_s0"
        parent.mkdir()
        (parent / "m_manifest.json").write_text(json.dumps(manifest(make_args(parent / "m"))))
        run = self.root / "261208_demo_s0"
        start(run, make_args(run / "m", parent="261207_demo_s0"))
        self.assertIn("uncommitted work (tracked files): same as the parent's",
                      (run / "RUN.md").read_text())

    def test_missing_parent_manifest(self):
        (self.root / "261207_demo_s0").mkdir()
        run = self.root / "261208_demo_s0"
        start(run, make_args(run / "m", parent="261207_demo_s0"))
        self.assertIn("(no manifest m_manifest.json in", (run / "RUN.md").read_text())

    def test_index_lists_every_run_directory(self):
        records = {name: start(self.root / name, make_args(self.root / name / "m"))
                   for name in ("261208_b_s0", "261208_a_s0")}
        (self.root / "old_run_without_record").mkdir()
        records["261208_b_s0"].finish("finished", None)
        rows = (self.root / "runs.md").read_text().splitlines()[2:]
        self.assertEqual([r.split(" | ")[0] for r in rows], ["| 261208_a_s0", "| 261208_b_s0"])
        self.assertIn(" | finished | ", rows[1])
        self.assertIn(" | running | ", rows[0])
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_index_survives_unreadable_and_garbled_records(self):
        (self.root / "bad_s0").mkdir()
        (self.root / "bad_s0" / "RUN.md").write_bytes(b"- status: \xff\n")
        (self.root / "dir_s0" / "RUN.md").mkdir(parents=True)   # reading it raises OSError
        run_record.rebuild_index(self.root)
        rows = (self.root / "runs.md").read_text().splitlines()[2:]
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0].startswith("| bad_s0 |"))

    def test_record_in_the_current_directory_gets_a_name(self):
        run = self.root / "261208_demo_s0"
        run.mkdir()
        (run / "source.diff").write_text("")
        (run / "source_untracked.txt").write_text("")
        args = types.SimpleNamespace(**make_args("m"))
        cwd = os.getcwd()
        os.chdir(run)
        try:
            record = RunRecord(Path("."), manifest(vars(args)), args)
        finally:
            os.chdir(cwd)
        self.assertEqual(record.name, "261208_demo_s0")


if __name__ == "__main__":
    unittest.main()
