"""VLM answer parsing and frame sampling (no model, no downloads). Run: python tests/test_vlm.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from baseline import vlm  # noqa: E402


def test_sample_indices():
    assert vlm.sample_indices(64, 16)[0] == 0 and vlm.sample_indices(64, 16)[-1] == 63
    assert len(vlm.sample_indices(64, 16)) == 16
    assert vlm.sample_indices(5, 16) == [0, 1, 2, 3, 4]


def test_parse_maps_frames_back():
    idx = vlm.sample_indices(64, 16)
    a = vlm.parse_answer('Sure: {"violation": true, "class": 2, "onset_frame": 4, "offset_frame": 8}', idx)
    assert a["ok"] and a["violation"] and a["cls"] == 2
    assert a["onset"] == idx[4] and a["offset"] == idx[8] + 1


def test_parse_clean_and_bad():
    idx = list(range(16))
    a = vlm.parse_answer('{"violation": false, "class": 0, "onset_frame": null, "offset_frame": null}', idx)
    assert a["ok"] and not a["violation"] and a["onset"] is None
    b = vlm.parse_answer("I cannot tell", idx)
    assert not b["ok"] and not b["violation"]
    c = vlm.parse_answer('{"violation": true, "class": 7, "onset_frame": 99, "offset_frame": 1}', idx)
    assert not c["violation"] and c["cls"] == 0  # class outside 1-3 is not a violation


def test_offset_after_onset():
    idx = list(range(16))
    a = vlm.parse_answer('{"violation": true, "class": 1, "onset_frame": 9, "offset_frame": 3}', idx)
    assert a["offset"] > a["onset"]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
