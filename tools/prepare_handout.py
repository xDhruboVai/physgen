"""Prepare one folder per person with what they need to run their share of the Kaggle work.

Usage: python tools/prepare_handout.py [--out deliverables/handout] [--person gourob] [--build-pack]
Reads kaggle/work_split.json, looks at results/ and datasets/, writes <out>/<person>/README.md
(and the subset pack plus dataset-metadata.json if that person has no subset dataset yet).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACK = ROOT / "datasets" / "m2_subset.pack"
M2 = ROOT / "datasets" / "m2"


def is_done(run):
    d = ROOT / run["results"]
    if not d.is_dir():
        return False
    return any(next(d.rglob(p), None) for p in ("run.json", "metrics.json", "*summary.md"))


def git(*args):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


def check_git(runs):
    warns = []
    for r in runs:
        if not (ROOT / "kaggle" / r["job"]).exists():
            warns.append(f"{r['id']}: kaggle/{r['job']} does not exist")
        elif git("ls-files", "--error-unmatch", f"kaggle/{r['job']}")[0] != 0:
            warns.append(f"{r['id']}: kaggle/{r['job']} is not committed")
    rc, out = git("rev-list", "@{u}..HEAD")
    if rc != 0:
        warns.append("no upstream branch set: cannot tell whether HEAD is pushed")
    elif out:
        warns.append(f"{len(out.splitlines())} commit(s) not pushed to GitHub; Kaggle clones GitHub, so run `git push` first")
    dirty = [r["job"] for r in runs if git("status", "--porcelain", f"kaggle/{r['job']}")[1]]
    if dirty:
        warns.append("uncommitted changes in: " + ", ".join(dirty))
    return warns


def cmd(p, r, sub):
    return (f"python kaggle/push.py --account {p['token_dir']} --user {p['kaggle_user']} "
            f"--slug {r['slug']} {sub}")


def readme(p, pending, done):
    L = [f"# Kaggle runs for {p['name']}", "",
         f"Hello {p['name']}. This is your part of the remaining PhysGen Kaggle work. Details: `docs/kaggle_work_split.md` in the repo.", ""]
    if done:
        L += ["Already done (nothing to do): " + ", ".join(r["id"] for r in done), ""]
    if not pending:
        L += ["You have nothing pending. Thank you."]
        return "\n".join(L) + "\n"
    L += ["## Your pending runs", "", "| Run | What | Estimate on a T4 (hours) |", "|---|---|---|"]
    L += [f"| {r['id']} | {r['what']} | {r['hours']} |" for r in pending]
    L += ["", "Check your remaining weekly GPU quota on kaggle.com before pushing. Run them one after another.", ""]
    L += ["## One-time setup", "",
          "1. Clone the repo and `git pull` (the notebook clones GitHub, so the job files must be there).",
          "2. `pip install kaggle`",
          "3. On kaggle.com open Settings > API and create a token.",
          f"4. Save it as `access_token` in `{p['token_dir']}` and run `chmod 600 {p['token_dir']}/access_token`.",
          "   Never share or commit the token.", ""]
    if not p["has_subset_dataset"]:
        L += ["5. Upload the data once (see 'Upload the subset dataset' below) before your first push.", ""]
    for r in pending:
        L += [f"## {r['id']}: {r['what']}", "", "```bash"]
        if not r.get("fetch_only"):
            L += [cmd(p, r, f"push --job {r['job']} --dataset {p['subset_dataset']} --timeout 43200"),
                  cmd(p, r, "status"), cmd(p, r, "logs -f")]
        L += [cmd(p, r, f"output --out {r['results']}"), "```", ""]
    L += ["## When a run is done", "",
          "1. Fetch the output with the `output --out ...` command above.",
          "2. Commit only text results: `metrics.*`, `run.json`, `*.md` and the log. Never commit `*.pt` or predictions "
          "(say in the commit message where they are kept).",
          "3. `git push` to GitHub and tell the team which run is done.", ""]
    if not p["has_subset_dataset"]:
        L += ["## Upload the subset dataset (once)", "",
              "The file `m2_subset.pack` in this folder is the 2,000-scene subset (about 3.5 GB). "
              "Put it and `dataset-metadata.json` in one folder, then:", "",
              "```bash", "kaggle datasets create -p <that folder> --dir-mode zip", "```", "",
              "Never pass `--public`: the dataset must stay PRIVATE (the default).", ""]
    return "\n".join(L)


def prepare_data(p, folder, build_pack):
    """Returns list of notes. Only for people without a subset dataset."""
    notes = []
    if not PACK.exists():
        if M2.is_dir() and build_pack:
            print("Building the subset pack (this takes a while)...")
            subprocess.run([sys.executable, "kaggle/m2_pack.py", "pack", "--train-scenes", "2000"], cwd=ROOT)
        elif M2.is_dir():
            notes.append("ACTION for Dhrubo: pack missing; run `python kaggle/m2_pack.py pack --train-scenes 2000` "
                         "(or rerun with --build-pack)")
        else:
            notes.append("datasets/m2 and the pack are not on this computer; restore per docs/HANDOFF.md")
    if PACK.exists():
        dst = folder / PACK.name
        try:
            os.link(PACK, dst)
            notes.append(f"hardlinked {PACK.name} ({PACK.stat().st_size / 1e9:.2f} GB) into {folder}")
        except OSError as e:
            notes.append(f"hardlink failed ({e}); copy {PACK} into {folder} yourself")
    meta = {"id": p["subset_dataset"], "title": "physgen-m2-subset", "licenses": [{"name": "CC0-1.0"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="deliverables/handout")
    ap.add_argument("--person", choices=None)
    ap.add_argument("--build-pack", action="store_true")
    a = ap.parse_args()
    cfg = json.loads((ROOT / "kaggle" / "work_split.json").read_text())
    people, runs = cfg["people"], cfg["runs"]
    if a.person and a.person not in people:
        sys.exit(f"unknown person {a.person}; choose from {', '.join(people)}")
    out = Path(a.out)
    out = out if out.is_absolute() else ROOT / out

    print("Local data:")
    print(f"  datasets/m2_subset.pack: " + (f"{PACK.stat().st_size / 1e9:.2f} GB" if PACK.exists() else "missing"))
    print(f"  datasets/m2: " + ("present" + (", shards/ ok" if (M2 / "shards").is_dir() else ", no shards/") if M2.is_dir() else "missing"))

    status = {r["id"]: is_done(r) for r in runs}
    pend_all = [r for r in runs if not status[r["id"]] and (not a.person or r["owner"] == a.person)]
    warns = check_git(pend_all)
    for w in warns:
        print(f"  WARNING: {w}")

    for key, p in people.items():
        if a.person and key != a.person:
            continue
        mine = [r for r in runs if r["owner"] == key]
        pending = [r for r in mine if not status[r["id"]]]
        done = [r for r in mine if status[r["id"]]]
        folder = out / key
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        notes = prepare_data(p, folder, a.build_pack) if pending and not p["has_subset_dataset"] else []
        (folder / "README.md").write_text(readme(p, pending, done))
        print(f"\n{p['name']}: done {[r['id'] for r in done] or '-'}, pending {[r['id'] for r in pending] or '-'}")
        print(f"  wrote {folder / 'README.md'}")
        for n in notes:
            print(f"  {n}")
        print(f"Send to {p['name']}: {folder}")
    print("\nThe README can also just be pasted into a chat.")


if __name__ == "__main__":
    main()
