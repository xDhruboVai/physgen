"""A7: compare the two annotators' labels for the real / AI test set and prepare the adjudication.

Follows docs/real_test_protocol.md, sections 2 and 5. Both files are `labels.csv` as in the protocol (columns clip_file and class;
onset_frame and offset_frame in frames at 24 fps, offset exclusive; artefact 0/1).

    python tools/a7_adjudicate.py compare labels_a.csv labels_b.csv --out results/a7
    python tools/a7_adjudicate.py finalize labels_a.csv labels_b.csv --resolution results/a7/resolved.csv --out results/a7

compare   writes agreement.json / agreement.md (Cohen's kappa for the class and for violation yes/no, mean absolute onset
          and offset difference) and disagreements.csv: the clips the third person has to decide (class differs, or onset or
          offset differ by more than --tolerance frames, or only one annotator marked the clip as an artefact). Fill the
          columns class / onset_frame / offset_frame / notes of that file and save it as resolved.csv.
finalize  writes final_labels.csv: agreed clips take the rounded mean of the two onsets and offsets; disagreements take the
          row from the resolution file. It stops if a disagreement has no resolution or the resolution is incomplete.

Clips labelled by only one annotator are listed and never silently dropped (compare prints them; finalize refuses to run).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

TOLERANCE = 6  # frames at 24 fps (protocol section 2)
NEED = ["clip_file", "class"]


def load(path):
    df = pd.read_csv(path)
    missing = [c for c in NEED if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} lacks the column(s) {missing}")
    if df["clip_file"].duplicated().any():
        raise SystemExit(f"{path} lists a clip_file twice: {df.loc[df['clip_file'].duplicated(), 'clip_file'].tolist()[:3]}")
    for c in ("onset_frame", "offset_frame", "artefact"):
        if c not in df.columns:
            df[c] = np.nan
    df["class"] = df["class"].astype(int)
    if not df["class"].isin([0, 1, 2, 3]).all():
        raise SystemExit(f"{path}: class must be 0, 1, 2 or 3")
    return df.set_index("clip_file")


def kappa(a, b):
    """Cohen's kappa; nan when both annotators used a single identical label (kappa is undefined then)."""
    if len(set(a)) == 1 and len(set(b)) == 1:
        return float("nan")
    return float(cohen_kappa_score(a, b))


def merge(A, B):
    common = sorted(set(A.index) & set(B.index))
    only_a, only_b = sorted(set(A.index) - set(B.index)), sorted(set(B.index) - set(A.index))
    M = pd.DataFrame(index=common)
    for name, df in (("a", A), ("b", B)):
        for c in ("class", "onset_frame", "offset_frame", "artefact"):
            M[f"{name}_{c}"] = df.loc[common, c]
    M["a_artefact"] = M["a_artefact"].fillna(0).astype(int)
    M["b_artefact"] = M["b_artefact"].fillna(0).astype(int)
    return M, only_a, only_b


def reasons(M, tol):
    out = []
    for clip, r in M.iterrows():
        why = []
        if r["a_class"] != r["b_class"]:
            why.append("class differs")
        elif r["a_class"] > 0:
            if abs(r["a_onset_frame"] - r["b_onset_frame"]) > tol:
                why.append(f"onset differs by more than {tol}")
            if abs(r["a_offset_frame"] - r["b_offset_frame"]) > tol:
                why.append(f"offset differs by more than {tol}")
        if r["a_artefact"] != r["b_artefact"]:
            why.append("artefact flag differs")
        out.append("; ".join(why))
    return pd.Series(out, index=M.index)


def check_times(M):
    """A violating clip needs an onset and an offset from that annotator; offset must be after onset."""
    bad = []
    for clip, r in M.iterrows():
        for n in ("a", "b"):
            if r[f"{n}_class"] > 0:
                on, off = r[f"{n}_onset_frame"], r[f"{n}_offset_frame"]
                if pd.isna(on) or pd.isna(off) or off <= on:
                    bad.append((clip, n, on, off))
    return bad


def compare(a_path, b_path, out, tol=TOLERANCE):
    A, B = load(a_path), load(b_path)
    M, only_a, only_b = merge(A, B)
    bad = check_times(M)
    if bad:
        raise SystemExit("violating clips without a valid onset/offset (clip, annotator, onset, offset): " + str(bad[:5]))
    M["reason"] = reasons(M, tol)
    dis = M[M["reason"] != ""]
    both = M[(M["a_class"] > 0) & (M["b_class"] > 0)]
    same_class = both[both["a_class"] == both["b_class"]]
    rep = dict(
        clips_a=len(A), clips_b=len(B), clips_both=len(M), only_in_a=only_a, only_in_b=only_b,
        kappa_class=kappa(M["a_class"], M["b_class"]),
        kappa_violation_yes_no=kappa((M["a_class"] > 0).astype(int), (M["b_class"] > 0).astype(int)),
        class_agreement=float((M["a_class"] == M["b_class"]).mean()) if len(M) else float("nan"),
        clips_both_violating=len(both), clips_both_violating_same_class=len(same_class),
        mean_abs_onset_diff_frames=float((same_class["a_onset_frame"] - same_class["b_onset_frame"]).abs().mean()) if len(same_class) else float("nan"),
        mean_abs_offset_diff_frames=float((same_class["a_offset_frame"] - same_class["b_offset_frame"]).abs().mean()) if len(same_class) else float("nan"),
        tolerance_frames=tol, disagreements=len(dis),
        disagreements_by_reason={k: int(v) for k, v in dis["reason"].str.split("; ").explode().value_counts().items()})
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "agreement.json"), "w") as f:
        json.dump(rep, f, indent=1, allow_nan=True)
    cols = ["a_class", "b_class", "a_onset_frame", "b_onset_frame", "a_offset_frame", "b_offset_frame",
            "a_artefact", "b_artefact", "reason"]
    D = dis[cols].copy()
    for c in ("class", "onset_frame", "offset_frame", "notes"):
        D[c] = ""
    D.index.name = "clip_file"
    D.to_csv(os.path.join(out, "disagreements.csv"), lineterminator="\n")
    md = ["# A7: agreement of the two annotators", "",
          f"- Clips labelled by both: {rep['clips_both']} (only A: {len(only_a)}, only B: {len(only_b)})",
          f"- Cohen's kappa, class (0-3): {rep['kappa_class']:.3f}",
          f"- Cohen's kappa, violation yes/no: {rep['kappa_violation_yes_no']:.3f}",
          f"- Class agreement: {rep['class_agreement']:.3f}",
          f"- Mean absolute onset difference (frames at 24 fps), clips both call violating with the same class "
          f"(n={rep['clips_both_violating_same_class']}): {rep['mean_abs_onset_diff_frames']:.2f}",
          f"- Mean absolute offset difference, same clips: {rep['mean_abs_offset_diff_frames']:.2f}",
          f"- Clips for the third person (tolerance {tol} frames): {rep['disagreements']}, by reason {rep['disagreements_by_reason']}"]
    open(os.path.join(out, "agreement.md"), "w", newline="\n").write("\n".join(md) + "\n")
    print("\n".join(md))
    if only_a or only_b:
        print("WARNING: clips labelled by one annotator only:", only_a[:5], only_b[:5], file=sys.stderr)
    return rep


def finalize(a_path, b_path, resolution, out, tol=TOLERANCE):
    A, B = load(a_path), load(b_path)
    M, only_a, only_b = merge(A, B)
    if only_a or only_b:
        raise SystemExit(f"{len(only_a) + len(only_b)} clips are labelled by one annotator only; resolve that first")
    M["reason"] = reasons(M, tol)
    R = pd.read_csv(resolution).set_index("clip_file") if os.path.exists(resolution) else pd.DataFrame()
    rows = []
    for clip, r in M.iterrows():
        if r["reason"] == "":
            cls = int(r["a_class"])
            on = off = np.nan
            if cls > 0:
                on, off = int(np.floor((r["a_onset_frame"] + r["b_onset_frame"]) / 2 + 0.5)), int(np.floor((r["a_offset_frame"] + r["b_offset_frame"]) / 2 + 0.5))
            rows.append(dict(clip_file=clip, **{"class": cls}, onset_frame=on, offset_frame=off,
                             artefact=int(r["a_artefact"]), resolved_by="annotators"))
        else:
            if clip not in R.index or pd.isna(R.loc[clip, "class"]) or str(R.loc[clip, "class"]).strip() == "":
                raise SystemExit(f"{clip} is a disagreement ({r['reason']}) and has no resolution in {resolution}")
            x = R.loc[clip]
            cls = int(x["class"])
            if cls > 0 and (pd.isna(x["onset_frame"]) or pd.isna(x["offset_frame"]) or float(x["offset_frame"]) <= float(x["onset_frame"])):
                raise SystemExit(f"{clip}: the resolution needs onset_frame < offset_frame for a violating clip")
            rows.append(dict(clip_file=clip, **{"class": cls},
                             onset_frame=int(x["onset_frame"]) if cls > 0 else np.nan,
                             offset_frame=int(x["offset_frame"]) if cls > 0 else np.nan,
                             artefact=int(r["a_artefact"] or r["b_artefact"]), resolved_by="third person"))
    F = pd.DataFrame(rows)
    os.makedirs(out, exist_ok=True)
    F.to_csv(os.path.join(out, "final_labels.csv"), index=False, lineterminator="\n")
    print(f"wrote {len(F)} final labels ({int((F['resolved_by'] == 'third person').sum())} decided by the third person)")
    return F


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    f = sub.add_parser("finalize")
    for p in (c, f):
        p.add_argument("labels_a")
        p.add_argument("labels_b")
        p.add_argument("--out", required=True)
        p.add_argument("--tolerance", type=int, default=TOLERANCE)
    f.add_argument("--resolution", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        return compare(a.labels_a, a.labels_b, a.out, a.tolerance)
    return finalize(a.labels_a, a.labels_b, a.resolution, a.out, a.tolerance)


if __name__ == "__main__":
    main()
