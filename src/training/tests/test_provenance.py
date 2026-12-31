"""Recording the code of a run stays cheap after the checkout was uploaded."""
import os
import shutil
import subprocess

from common.provenance import git


def test_a_copied_checkout_is_not_read_again(tmp_path):
    repo, copy = tmp_path / "repo", tmp_path / "copy"
    repo.mkdir()
    (repo / "a.txt").write_text("one\n")
    # Git always rereads a file that is as new as the index, so make it older.
    os.utime(repo / "a.txt", (1e9, 1e9))
    for args in (["init", "-q"], ["add", "."],
                 ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(repo), *args], check=True)

    # As rsync does: the same sizes and mtimes, other inodes and ctimes.
    shutil.copytree(repo, copy)
    assert git(copy, "diff-files", "--name-only") == ""

    (copy / "a.txt").write_text("two\n")
    assert "+two" in git(copy, "diff", "HEAD")
