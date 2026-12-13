"""Augmentation must never differ between the two clips of a pair where their frames are identical, and must not
touch timing. Synthetic frames, no dataset needed."""
import numpy as np

from baseline.augment import augment_frames, augment_scene, sample_params

T, H, W, ONSET = 24, 48, 64, 12


def _pair(seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (T, H, W, 3), dtype=np.uint8)
    viol = base.copy()
    viol[ONSET:] = rng.integers(0, 256, (T - ONSET, H, W, 3), dtype=np.uint8)  # differs only from the onset on
    return [({"class": 0, "onset_frame": -1}, base), ({"class": 1, "onset_frame": ONSET}, viol)]


def test_pre_onset_frames_stay_identical():
    for s in range(20):
        group = _pair(s)
        out = augment_scene(group, sample_params(0, 0, s))
        assert np.array_equal(out[0][1][:ONSET], out[1][1][:ONSET])
        assert not np.array_equal(out[0][1][ONSET:], out[1][1][ONSET:])  # the violation is still there


def test_shape_dtype_and_changes_pixels():
    g = _pair()
    out = augment_scene(g, sample_params(0, 0, 5))
    for (_, a), (_, b) in zip(g, out):
        assert b.shape == a.shape and b.dtype == np.uint8
    assert any(not np.array_equal(a, b) for (_, a), (_, b) in zip(g, out))


def test_strength_zero_is_identity_up_to_rounding():
    g = _pair()
    p = sample_params(0, 0, 3, strength=0.0)
    p["jpeg"] = 0
    out = augment_scene(g, p)
    for (_, a), (_, b) in zip(g, out):
        assert np.abs(a.astype(int) - b.astype(int)).max() <= 1


def test_deterministic_and_varies_with_seed_epoch_scene():
    a = sample_params(1, 2, 3)
    assert all(np.all(a[k] == v) for k, v in sample_params(1, 2, 3).items())
    assert any(not np.all(a[k] == v) for k, v in sample_params(1, 3, 3).items())  # next epoch differs
    assert any(not np.all(a[k] == v) for k, v in sample_params(1, 2, 4).items())  # other scene differs


def test_frame_output_depends_only_on_its_own_frame_and_index():
    frames = _pair()[0][1]
    p = sample_params(0, 0, 7)
    full = augment_frames(frames, p)
    shifted = augment_frames(frames[:ONSET], p)  # a truncated clip gives the same first frames
    assert np.array_equal(full[:ONSET], shifted)


def test_no_temporal_change():
    frames = _pair()[0][1]
    assert len(augment_frames(frames, sample_params(0, 0, 1))) == len(frames)
