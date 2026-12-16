"""Pre-PR / CI checks for this repo.

Usage: python tools/check_pr.py [--base origin/main] [--tests]

Looks at what the branch adds or changes compared with the merge-base with
--base, prints PASS / WARN / FAIL lines, exits 1 if anything FAILs.
Only stdlib + the git CLI are needed.
"""
import argparse
import json
import py_compile
import re
import subprocess
import sys
import tempfile
from pathlib import Path

MB = 1024 * 1024
FORBIDDEN_EXT = {".pt", ".pth", ".ckpt", ".safetensors", ".parquet", ".npz", ".npy",
                 ".tar", ".zip", ".pack", ".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
SECRET_NAMES = {"access_token", "kaggle.json", ".env"}
SECRET_PATTERNS = [
    ("Kaggle token", re.compile(rb"KGAT_[A-Za-z0-9]+")),
    ("GitHub token", re.compile(rb"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("kaggle.json style key", re.compile(rb'"key"\s*:\s*"[0-9a-f]{32}"')),
    ("AWS access key", re.compile(rb"AKIA[0-9A-Z]{16}")),
    ("private key", re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]
BOM = b"\xef\xbb\xbf"
TEXT_EXT = {".py", ".md", ".txt", ".json", ".csv", ".yml", ".yaml", ".toml", ".cfg", ".ini",
            ".log", ".html", ".sh", ".ps1", ".bat", ".js", ".css", ".ipynb", ".jsonl", ".rst"}


def git(*args, cwd=None, check=True):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True)
    if check and r.returncode != 0:
        raise RuntimeError("git %s failed: %s" % (" ".join(args), r.stderr.decode(errors="replace")))
    return r


def git_out(*args, cwd=None):
    return git(*args, cwd=cwd).stdout.decode("utf-8", errors="replace")


class Report:
    def __init__(self):
        self.items = []  # (level, name, detail lines)

    def add(self, level, name, details=()):
        self.items.append((level, name, list(details)))

    def failed(self):
        return any(i[0] == "FAIL" for i in self.items)

    def print(self):
        for level, name, details in self.items:
            print("[%s] %s" % (level, name))
            for d in details[:20]:
                print("       - " + d)
            if len(details) > 20:
                print("       - ... and %d more" % (len(details) - 20))
        n = {k: sum(1 for i in self.items if i[0] == k) for k in ("PASS", "WARN", "FAIL")}
        print("\n%d PASS, %d WARN, %d FAIL" % (n["PASS"], n["WARN"], n["FAIL"]))


def is_text(path, data):
    if Path(path).suffix.lower() in TEXT_EXT:
        return True
    return b"\x00" not in data[:4096]


def read_blob(root, path):
    p = root / path
    try:
        return p.read_bytes()
    except OSError:
        return None


def check_results_layout(rep, root, files, base_ref):
    # run folders = dirs under results/ that get a new/changed run.json or metrics.json
    run_dirs = set()
    for f in files:
        parts = Path(f).parts
        if parts[0] == "results" and parts[-1] in ("run.json", "metrics.json") and len(parts) > 2:
            run_dirs.add(Path(*parts[:-1]).as_posix())
    problems = []
    for d in sorted(run_dirs):
        for need in ("run.json", "metrics.json"):
            if not (root / d / need).exists():
                problems.append("%s: missing %s" % (d, need))
        rj = root / d / "run.json"
        if rj.exists() and (d + "/run.json") in files:
            try:
                data = json.loads(rj.read_bytes().decode("utf-8-sig"))
            except Exception as e:  # noqa
                problems.append("%s/run.json: not valid JSON (%s)" % (d, e))
                continue
            if isinstance(data, dict) and ("lora" in data or "unfreeze" in data) and "history" in data:
                if "seed" not in data:
                    problems.append("%s/run.json: fine-tuning run without 'seed'" % d)
                for k in ("augment", "aug_strength"):
                    if k not in data:
                        problems.append("%s/run.json: fine-tuning run without '%s'" % (d, k))
    if problems:
        rep.add("FAIL", "results run folders complete (run.json + metrics.json, seed, augment settings)", problems)
    elif run_dirs:
        rep.add("PASS", "results run folders complete (%d folder(s))" % len(run_dirs))
    else:
        rep.add("PASS", "results run folders (none added)")


def check_result_producers(rep, root, added, changed=None):
    # added: new files (the result files to check); changed: added + modified files, whose .py/.md text is searched
    tops = [f for f in added if Path(f).parent.as_posix() == "results" and Path(f).suffix in (".csv", ".md")
            and Path(f).name.lower() != "readme.md"]
    if not tops:
        return
    texts = []
    for f in (changed if changed is not None else added):
        if f.endswith((".py", ".md")) and not f.startswith("results/"):
            b = read_blob(root, f)
            if b:
                texts.append(b.decode("utf-8", errors="replace"))
    for d in ("tools", "baseline", "physgen"):
        for p in (root / d).rglob("*.py") if (root / d).is_dir() else []:
            try:
                texts.append(p.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                pass
    blob = "\n".join(texts)
    orphans = [f for f in tops if Path(f).name not in blob and Path(f).stem not in blob]
    if orphans:
        rep.add("WARN", "result files with no visible producing script", orphans +
                ["Name the script and command that produced them in the PR description (or commit the script)."])
    else:
        rep.add("PASS", "result files are referenced by a script or doc")


def run_checks(root, base, tests=False):
    root = Path(root).resolve()
    rep = Report()
    try:
        git("rev-parse", "--verify", base + "^{commit}", cwd=root)
    except RuntimeError:
        rep.add("FAIL", "base ref %s exists" % base,
                ["Run: git fetch   (then retry), or pass --base <ref>."])
        return rep
    # 1. up to date with base
    anc = git("merge-base", "--is-ancestor", base, "HEAD", cwd=root, check=False)
    if anc.returncode == 0:
        rep.add("PASS", "branch is up to date with %s" % base)
    else:
        rep.add("FAIL", "branch is not up to date with %s" % base,
                ["Run: git fetch && git rebase origin/main   (then re-run this check)"])
    mb = git_out("merge-base", base, "HEAD", cwd=root).strip()
    out = git("diff", "--name-status", "-z", "--no-renames", "%s..HEAD" % mb, cwd=root).stdout.decode("utf-8", errors="replace")
    toks = [t for t in out.split("\0") if t]
    changed, added = [], []
    for i in range(0, len(toks) - 1, 2):
        st, path = toks[i], toks[i + 1]
        if st.startswith("D"):
            continue
        if (root / path).is_file():
            changed.append(path)
            if st.startswith("A"):
                added.append(path)
    if not changed:
        rep.add("PASS", "no added/changed files on this branch")

    # 2. binaries / forbidden / size
    bad = []
    for f in changed:
        p = root / f
        ext = p.suffix.lower()
        size = p.stat().st_size
        if ext in FORBIDDEN_EXT:
            bad.append("%s: forbidden type %s (never commit; use a release/Kaggle)" % (f, ext))
        elif ext in IMAGE_EXT and size > MB and not f.startswith("docs/"):
            bad.append("%s: image larger than 1 MB (%.1f MB)" % (f, size / MB))
        elif size > 5 * MB:
            bad.append("%s: file larger than 5 MB (%.1f MB)" % (f, size / MB))
    rep.add("FAIL" if bad else "PASS", "no weights / binaries / oversized files", bad)

    # 3. secrets + 4. BOM / CRLF
    secrets, boms, crlf = [], [], []
    for f in changed:
        name = Path(f).name.lower()
        if name in SECRET_NAMES or name.startswith(".env."):
            secrets.append("%s: file name looks like a secret" % f)
        data = read_blob(root, f)
        if data is None or not is_text(f, data):
            continue
        for label, pat in SECRET_PATTERNS:
            if pat.search(data):
                secrets.append("%s: looks like a %s" % (f, label))
        if data.startswith(BOM):
            boms.append(f)
        elif b"\r\n" in data:
            crlf.append(f)
    rep.add("FAIL" if secrets else "PASS", "no tokens / secrets", secrets)
    rep.add("FAIL" if boms else "PASS", "no UTF-8 BOM in text files",
            [b + "  (re-save as UTF-8 without BOM)" for b in boms])
    if crlf:
        rep.add("WARN", "CRLF line endings (prefer LF)", crlf)

    # 5. commit messages
    msgs = git_out("log", "--format=%H%x1f%B%x1e", "%s..HEAD" % mb, cwd=root).split("\x1e")
    badc = []
    for m in msgs:
        if "\x1f" not in m:
            continue
        h, body = m.strip().split("\x1f", 1)
        if "co-authored-by" in body.lower():
            badc.append("%s: contains Co-Authored-By" % h[:8])
        if body.startswith("﻿"):
            badc.append("%s: message starts with a BOM" % h[:8])
    rep.add("FAIL" if badc else "PASS", "commit messages (no Co-Authored-By, no BOM)", badc)

    # 6. results layout
    check_results_layout(rep, root, set(changed), base)
    check_result_producers(rep, root, added, changed)

    # 7. py_compile
    broken = []
    for f in changed:
        if f.endswith(".py"):
            try:
                with tempfile.TemporaryDirectory() as td:
                    py_compile.compile(str(root / f), cfile=str(Path(td) / "x.pyc"), doraise=True)
            except py_compile.PyCompileError as e:
                broken.append("%s: %s" % (f, str(e).strip().splitlines()[-1]))
    rep.add("FAIL" if broken else "PASS", "changed .py files compile", broken)

    # 8. docs
    touched = [f for f in changed if f.startswith("results/") or f.endswith(".py")]
    if touched and not any(f.startswith("docs/") for f in changed):
        rep.add("WARN", "no change under docs/",
                ["Update your task file and the HANDOFF row (docs/)."])
    else:
        rep.add("PASS", "docs touched (or nothing needing docs)")

    # 9. tests
    if tests:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests", "--ignore=tests/test_pipeline.py"],
                           cwd=root, capture_output=True)
        tail = r.stdout.decode(errors="replace").strip().splitlines()[-8:]
        rep.add("PASS" if r.returncode == 0 else "FAIL", "pytest tests", tail if r.returncode else tail[-1:])
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="origin/main")
    ap.add_argument("--tests", action="store_true", help="also run the pytest suite")
    ap.add_argument("--root", default=None, help="repo root (default: the repo containing this script)")
    a = ap.parse_args(argv)
    root = a.root or Path(__file__).resolve().parent.parent
    rep = run_checks(root, a.base, a.tests)
    rep.print()
    return 1 if rep.failed() else 0


if __name__ == "__main__":
    sys.exit(main())
