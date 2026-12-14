"""Appearance augmentation for fine-tuning: colour, blur, noise and JPEG compression.

Why this exists: the model is trained on synthetic renders only. Real and AI-generated video differs in colour grading,
sharpness, sensor noise and compression, so we randomise exactly those, and nothing else.

Rules that keep the labels valid (each one is tested in tests/test_augment.py):
  * One parameter set per SCENE, applied to every clip of the scene (the violating clip and its compliant partner).
  * Every operation is a pure function of (parameters, frame index, frame pixels). Frames that are identical in the
    two clips of a pair (everything before the violation onset) therefore stay identical, which fine-tuning relies on
    (`scene_slots` encodes those windows once and shares them).
  * No geometric or temporal change (no crop, flip, shift, speed change, frame drop): motion, and so the violation,
    is never created, moved or hidden. Strength limits are mild so small displacements stay visible.
  * Parameters come from `default_rng([seed, epoch, scene_seed])`, so a resumed run reproduces the same augmentation.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

# (low, high) of each uniform draw at strength 1.0
LIMITS = dict(
    brightness=(-0.20, 0.20), contrast=(0.75, 1.25), saturation=(0.60, 1.40), gamma=(0.75, 1.30), channel_gain=0.08,
    blur_p=0.5, blur_sigma=(0.4, 1.5), noise_p=0.5, noise_sigma=(1.0, 8.0), jpeg_p=0.6, jpeg_quality=(35, 90),
)


def sample_params(seed, epoch, scene_seed, strength=1.0):
    """Parameters for one scene. strength scales every deviation from the identity (0 = identity)."""
    r = np.random.default_rng([int(seed), int(epoch), int(scene_seed)])
    L = LIMITS

    def toward(identity, lo, hi):
        return identity + strength * (r.uniform(lo, hi) - identity)

    p = dict(
        brightness=toward(0.0, *L["brightness"]), contrast=toward(1.0, *L["contrast"]),
        saturation=toward(1.0, *L["saturation"]), gamma=toward(1.0, *L["gamma"]),
        gain=1.0 + strength * r.uniform(-L["channel_gain"], L["channel_gain"], 3),
        blur=toward(0.0, *L["blur_sigma"]) if r.random() < L["blur_p"] else 0.0,
        noise=toward(0.0, *L["noise_sigma"]) if r.random() < L["noise_p"] else 0.0,
        jpeg=int(round(100 - strength * (100 - r.uniform(*L["jpeg_quality"])))) if r.random() < L["jpeg_p"] else 0,
        noise_seed=int(r.integers(0, 2**31 - 1)),
    )
    return p


def _colour(f, p):
    x = f.astype(np.float32) / 255.0
    gray = x.mean(-1, keepdims=True)
    x = gray + (x - gray) * p["saturation"]
    x = (x - 0.5) * p["contrast"] + 0.5 + p["brightness"]
    x = x * p["gain"]
    x = np.clip(x, 0.0, 1.0) ** p["gamma"]
    return x * 255.0


def _frame(f, t, p):
    x = _colour(f, p)
    if p["blur"] > 0:
        x = cv2.GaussianBlur(x, (0, 0), p["blur"])
    if p["noise"] > 0:
        x = x + np.random.default_rng([p["noise_seed"], t]).normal(0.0, p["noise"], x.shape).astype(np.float32)
    x = np.clip(np.rint(x), 0, 255).astype(np.uint8)
    if p["jpeg"] > 0:
        ok, buf = cv2.imencode(".jpg", x[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, p["jpeg"]])
        if ok:
            x = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
    return x


_POOL = ThreadPoolExecutor(6)  # numpy and OpenCV release the GIL; frames are independent, so the result is unchanged


def augment_frames(frames, p):
    """frames: uint8 (T, H, W, 3) -> uint8 of the same shape. Frame t's output depends only on (p, t, frames[t])."""
    return np.stack(list(_POOL.map(lambda t: _frame(frames[t], t, p), range(len(frames)))))


def augment_scene(group, params):
    """group: [(row, frames)] of one scene -> same structure, every clip augmented with the same parameters."""
    return [(row, augment_frames(frames, params)) for row, frames in group]
