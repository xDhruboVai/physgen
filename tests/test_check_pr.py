"""Tests for tools/check_pr.py, run in a throwaway git repo."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import check_pr  # noqa


def g(repo, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True,
                   capture_output=True)


@pytest.fixture
def repo(tmp_path):
    g(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "README.md").write_text("hi\n")
    g(tmp_path, "add", "-A")
    g(tmp_path, "commit", "-q", "-m", "base")
    g(tmp_path, "checkout", "-q", "-b", "feat")
    return tmp_path


def commit(repo, files, msg="change"):
    for name, data in files.items():
        p = repo / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else data.encode())
    g(repo, "add", "-A")
    g(repo, "commit", "-q", "-m", msg)


def fails(repo):
    rep = check_pr.run_checks(repo, "main")
    return [n for lvl, n, _ in rep.items if lvl == "FAIL"], rep


def test_clean_branch_passes(repo):
    commit(repo, {"docs/a.md": "ok\n", "tools/x.py": "print(1)\n"})
    f, rep = fails(repo)
    assert f == [] and not rep.failed()


def test_bom(repo):
    commit(repo, {"docs/a.md": b"\xef\xbb\xbfhello\n"})
    f, _ = fails(repo)
    assert any("BOM" in n for n in f)


def test_pt_file(repo):
    commit(repo, {"results/x/best.pt": b"123"})
    f, _ = fails(repo)
    assert any("weights" in n for n in f)


def test_token(repo):
    commit(repo, {"docs/a.md": "token KG" + "AT_" + "abcdef123456\n"})
    f, _ = fails(repo)
    assert any("secrets" in n for n in f)


def test_results_folder_missing_metrics(repo):
    commit(repo, {"results/r1/run.json": json.dumps({"seed": 0})})
    f, _ = fails(repo)
    assert any("run folders" in n for n in f)


def test_finetune_run_missing_augment(repo):
    run = {"lora": 8, "history": [], "seed": 0}
    commit(repo, {"results/r1/run.json": json.dumps(run), "results/r1/metrics.json": "{}"})
    f, _ = fails(repo)
    assert any("run folders" in n for n in f)


def test_finetune_run_complete(repo):
    run = {"lora": 8, "history": [], "seed": 0, "augment": False, "aug_strength": 0}
    commit(repo, {"results/r1/run.json": json.dumps(run), "results/r1/metrics.json": "{}"})
    f, _ = fails(repo)
    assert f == []


def test_co_authored_by(repo):
    commit(repo, {"docs/a.md": "ok\n"}, msg="x\n\nCo-Authored-By: Bot <b@b>")
    f, _ = fails(repo)
    assert any("commit messages" in n for n in f)


def test_not_up_to_date(repo):
    commit(repo, {"docs/a.md": "ok\n"})
    g(repo, "checkout", "-q", "main")
    commit(repo, {"other.md": "x\n"}, msg="main moved")
    g(repo, "checkout", "-q", "feat")
    f, _ = fails(repo)
    assert any("up to date" in n for n in f)


def warns(repo):
    rep = check_pr.run_checks(repo, "main")
    return [n for lvl, n, _ in rep.items if lvl == "WARN"]


def test_result_without_producer_warns(repo):
    commit(repo, {"results/new_table.csv": "a,b\n1,2\n"})
    assert any("producing script" in n for n in warns(repo))


def test_result_named_in_modified_doc(repo):
    # README.md exists on main; the branch only modifies it, naming the new result file
    commit(repo, {"results/new_table.csv": "a,b\n1,2\n",
                  "README.md": "hi\npython tools/x.py --out results/new_table.csv\n"})
    assert not any("producing script" in n for n in warns(repo))
