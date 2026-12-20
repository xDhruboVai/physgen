"""baseline.aggregate: a label given twice adds the runs of both globs (G7: augmented seeds in two folder layouts)."""
import json
import sys

from baseline import aggregate


def _run(folder, auroc):
    folder.mkdir(parents=True)
    summary = {k: auroc for k, _ in aggregate.KEYS}
    (folder / "metrics.json").write_text(json.dumps({"test_id": {"summary": summary}}))


def test_repeated_label_adds_runs(tmp_path, monkeypatch):
    _run(tmp_path / "kaggle_s0" / "run_s0", 0.70)
    _run(tmp_path / "kaggle_s1" / "run_s1", 0.80)
    _run(tmp_path / "local_s2", 0.90)
    out = tmp_path / "table.md"
    monkeypatch.setattr(sys, "argv", ["aggregate", "--out", str(out),
                                      f"aug={tmp_path}/kaggle_s?/run_s?", f"aug={tmp_path}/local_s2"])
    aggregate.main()
    row = next(l for l in out.read_text(encoding="utf-8").splitlines() if l.startswith("| aug"))
    assert row.startswith("| aug (3) | 0.800 ± ")


def test_distinct_labels_stay_apart(tmp_path, monkeypatch):
    _run(tmp_path / "a_s0", 0.70)
    _run(tmp_path / "b_s0", 0.90)
    out = tmp_path / "table.md"
    monkeypatch.setattr(sys, "argv", ["aggregate", "--out", str(out), f"a={tmp_path}/a_s?", f"b={tmp_path}/b_s?"])
    aggregate.main()
    text = out.read_text(encoding="utf-8")
    assert "| a (1) | 0.700 |" in text and "| b (1) | 0.900 |" in text
