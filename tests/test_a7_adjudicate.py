"""tools/a7_adjudicate.py on small made-up label files."""
import math
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import a7_adjudicate as adj  # noqa: E402

COLS = ["clip_file", "class", "onset_frame", "offset_frame", "artefact"]


def write(path, rows):
    pd.DataFrame(rows, columns=COLS).to_csv(path, index=False)
    return str(path)


def files(tmp_path, a, b):
    return write(tmp_path / "a.csv", a), write(tmp_path / "b.csv", b)


def test_perfect_agreement_has_kappa_one_and_no_disagreements(tmp_path):
    rows = [("v1.mp4", 0, None, None, 0), ("v2.mp4", 2, 30, 50, 0), ("v3.mp4", 1, 10, 40, 0), ("v4.mp4", 0, None, None, 0)]
    a, b = files(tmp_path, rows, rows)
    rep = adj.compare(a, b, str(tmp_path / "out"))
    assert rep["kappa_class"] == pytest.approx(1.0)
    assert rep["disagreements"] == 0
    assert rep["mean_abs_onset_diff_frames"] == 0
    assert os.path.exists(tmp_path / "out" / "disagreements.csv")


def test_disagreement_reasons_and_tolerance(tmp_path):
    a = [("v1.mp4", 2, 30, 50, 0), ("v2.mp4", 2, 30, 50, 0), ("v3.mp4", 1, 10, 40, 0), ("v4.mp4", 0, None, None, 0)]
    b = [("v1.mp4", 2, 36, 50, 0),   # onset differs by 6: within the tolerance
         ("v2.mp4", 2, 37, 50, 0),   # onset differs by 7: too far
         ("v3.mp4", 3, 10, 40, 0),   # class differs
         ("v4.mp4", 0, None, None, 1)]  # artefact flag differs
    rep = adj.compare(*files(tmp_path, a, b), str(tmp_path / "out"))
    dis = pd.read_csv(tmp_path / "out" / "disagreements.csv").set_index("clip_file")
    assert set(dis.index) == {"v2.mp4", "v3.mp4", "v4.mp4"}
    assert "onset" in dis.loc["v2.mp4", "reason"]
    assert dis.loc["v3.mp4", "reason"] == "class differs"
    assert dis.loc["v4.mp4", "reason"] == "artefact flag differs"
    assert rep["disagreements"] == 3
    # onset difference is averaged over the clips both call violating with the same class (v1 and v2: 6 and 7)
    assert rep["mean_abs_onset_diff_frames"] == pytest.approx(6.5)


def test_kappa_matches_a_hand_computation(tmp_path):
    # A: 1 1 0 0 ; B: 1 0 0 0  -> observed agreement 3/4, expected 0.5 -> kappa 0.5
    a = [("v1.mp4", 1, 5, 9, 0), ("v2.mp4", 1, 5, 9, 0), ("v3.mp4", 0, None, None, 0), ("v4.mp4", 0, None, None, 0)]
    b = [("v1.mp4", 1, 5, 9, 0), ("v2.mp4", 0, None, None, 0), ("v3.mp4", 0, None, None, 0), ("v4.mp4", 0, None, None, 0)]
    rep = adj.compare(*files(tmp_path, a, b), str(tmp_path / "out"))
    assert rep["kappa_violation_yes_no"] == pytest.approx(0.5)


def test_kappa_is_nan_when_everything_is_one_label(tmp_path):
    rows = [("v1.mp4", 0, None, None, 0), ("v2.mp4", 0, None, None, 0)]
    rep = adj.compare(*files(tmp_path, rows, rows), str(tmp_path / "out"))
    assert math.isnan(rep["kappa_class"])


def test_clip_labelled_by_one_annotator_is_reported_and_blocks_finalize(tmp_path):
    a = [("v1.mp4", 0, None, None, 0), ("v2.mp4", 0, None, None, 0)]
    b = [("v1.mp4", 0, None, None, 0)]
    pa, pb = files(tmp_path, a, b)
    rep = adj.compare(pa, pb, str(tmp_path / "out"))
    assert rep["only_in_a"] == ["v2.mp4"]
    with pytest.raises(SystemExit):
        adj.finalize(pa, pb, str(tmp_path / "none.csv"), str(tmp_path / "out"))


def test_violating_clip_without_times_is_rejected(tmp_path):
    a = [("v1.mp4", 2, None, None, 0)]
    with pytest.raises(SystemExit):
        adj.compare(*files(tmp_path, a, a), str(tmp_path / "out"))


def test_finalize_uses_the_mean_for_agreed_clips_and_the_resolution_for_the_rest(tmp_path):
    a = [("v1.mp4", 2, 30, 50, 0), ("v2.mp4", 1, 10, 40, 0), ("v3.mp4", 0, None, None, 0)]
    b = [("v1.mp4", 2, 33, 52, 0), ("v2.mp4", 3, 10, 40, 0), ("v3.mp4", 0, None, None, 0)]
    pa, pb = files(tmp_path, a, b)
    out = str(tmp_path / "out")
    adj.compare(pa, pb, out)
    # without a resolution the disagreement (v2) stops finalize
    with pytest.raises(SystemExit):
        adj.finalize(pa, pb, str(tmp_path / "missing.csv"), out)
    res = pd.read_csv(os.path.join(out, "disagreements.csv"))
    res.loc[res["clip_file"] == "v2.mp4", ["class", "onset_frame", "offset_frame"]] = [3, 12, 41]
    res.to_csv(tmp_path / "resolved.csv", index=False)
    F = adj.finalize(pa, pb, str(tmp_path / "resolved.csv"), out).set_index("clip_file")
    assert F.loc["v1.mp4", "onset_frame"] == 32 and F.loc["v1.mp4", "offset_frame"] == 51   # rounded means (31.5, 51)
    assert F.loc["v1.mp4", "resolved_by"] == "annotators"
    assert F.loc["v2.mp4", "class"] == 3 and F.loc["v2.mp4", "onset_frame"] == 12
    assert F.loc["v2.mp4", "resolved_by"] == "third person"
    assert F.loc["v3.mp4", "class"] == 0 and pd.isna(F.loc["v3.mp4", "onset_frame"])
