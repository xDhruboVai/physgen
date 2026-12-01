"""Subtype balancing (stage 5, 6C): turn the per-class subtype counts of a generated batch into updated
`violations.subtypes` weights. Scenes stay a pure function of (seed, config); only the config changes."""
import numpy as np
import yaml

from . import config, sampler


def update_weights(counts, weights, gamma=0.7, lo=0.1, hi=20.0):
    """counts: {subtype: pairs observed}, weights: {subtype: current weight (missing = 1)}.
    Multiplicative update w <- w * (target / observed)^gamma, target = mean count of the class, clipped to [lo, hi]."""
    if not counts:
        return {}
    target = float(np.mean(list(counts.values())))
    return {s: float(np.clip(weights.get(s, 1.0) * (target / max(c, 1)) ** gamma, lo, hi)) for s, c in counts.items()}


def ratio(counts):
    """max/min count among subtypes (inf if one has none, 1.0 for fewer than two subtypes)."""
    if len(counts) < 2:
        return 1.0
    lo, hi = min(counts.values()), max(counts.values())
    return float("inf") if lo == 0 else hi / lo


def subtype_counts(pairs, heldout):
    """{class: {subtype: count}} for classes 1 and 2, without held-out subtypes (they exist only in test_ood_subtype).
    Class 3 has one subtype per scenario, so its balance is controlled by the scenario weights."""
    out = {}
    for (c, s), n in pairs.groupby(["class", "subtype"]).size().items():
        if c in (1, 2) and s not in heldout:
            out.setdefault(int(c), {})[s] = int(n)
    return out


def imbalance_warnings(pairs, heldout, max_ratio=2.0):
    """V10: one message per class whose subtype counts differ by more than max_ratio."""
    msgs = []
    for c, cnt in sorted(subtype_counts(pairs, heldout).items()):
        r = ratio(cnt)
        if r > max_ratio:
            msgs.append(f"V10 class {c} subtype counts differ {r:.1f}x (limit {max_ratio:g}): {dict(sorted(cnt.items()))}")
    return msgs


def run(root, cfg_path=None, target_ratio=2.0, gamma=0.7, out=None):
    from .audit import _load
    cfg = config.load(cfg_path)
    held = set(cfg["splits"]["heldout_subtypes"])
    _, pairs = _load(root)
    counts = subtype_counts(pairs, held)
    cur = cfg["violations"]["subtypes"]
    new = {}
    for c, cnt in sorted(counts.items()):
        r = ratio(cnt)
        print(f"class {c}: ratio {r:.2f}x  counts {dict(sorted(cnt.items()))}" + ("  (within target)" if r <= target_ratio else ""))
        new.update(update_weights(cnt, cur, gamma))
    new = {s: round(w, 3) for s, w in sorted(new.items())}
    text = yaml.safe_dump({"violations": {"subtypes": new}}, sort_keys=True)
    print("suggested weights (put under violations.subtypes in configs/full.yaml):\n" + text)
    if out:
        with open(out, "w") as f:
            f.write(text)
        print("written", out)
    return new
