"""Push kaggle/run.ipynb as a private GPU notebook to a chosen Kaggle account, then check it.

Runs on the dev machine (macOS or Windows, stdlib only). run.ipynb clones the public GitHub repo
and runs the job named in kaggle/CURRENT, so push your commits to GitHub first.

Default account = whatever the kaggle CLI is logged in as. For a teammate's account, put their token in
its own folder as `access_token` (chmod 600) and pass --account. The helper checks the active username
before pushing, because the CLI silently falls back to your own account when a token is invalid.

  python kaggle/push.py --account ~/.kaggle-gourob --user <gourob_kaggle_name> push
  python kaggle/push.py --account ~/.kaggle-gourob --user <gourob_kaggle_name> status
  python kaggle/push.py --account ~/.kaggle-gourob --user <gourob_kaggle_name> logs -f
  python kaggle/push.py --account ~/.kaggle-gourob --user <gourob_kaggle_name> output --out results/kaggle
"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def kaggle_cmd():
    exe = shutil.which("kaggle")
    return [exe] if exe else [sys.executable, "-m", "kaggle"]


def child_env(account):
    env = dict(os.environ)
    if account:
        d = Path(account).expanduser().resolve()
        tok = d / "access_token"
        if not tok.is_file():
            print(f"error: no access_token file at {tok}", file=sys.stderr)
            sys.exit(2)
        env["KAGGLE_API_TOKEN"] = str(tok)      # the CLI reads the token from this path itself
        env["KAGGLE_CONFIG_DIR"] = str(d)
        env.pop("KAGGLE_USERNAME", None)
        env.pop("KAGGLE_KEY", None)
    return env


def run(args, env):
    return subprocess.run(kaggle_cmd() + args, env=env).returncode


def whoami(env):
    r = subprocess.run(kaggle_cmd() + ["config", "view"], env=env, capture_output=True, text=True)
    m = re.search(r"^\s*-?\s*username:\s*(\S+)", r.stdout, re.M | re.I)
    name = m.group(1) if m else None
    return None if name in (None, "None") else name


def git(*a):
    try:
        r = subprocess.run(["git", "-C", str(HERE.parent), *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""
    except OSError:
        return ""


def cmd_push(a, env):
    owner = a.user or "<user>"
    if not a.dry_run:
        if not a.user:
            print("error: push needs --user (expected Kaggle username)", file=sys.stderr)
            return 2
        active = whoami(env)
        if not active or active.lower() != a.user.lower():
            print(f"refusing to push: active account is {active or 'not authenticated'}, expected {a.user}", file=sys.stderr)
            return 2
    meta = {"id": f"{owner}/{a.slug}", "title": a.slug, "code_file": "run.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": a.accelerator, "dataset_sources": a.dataset, "competition_sources": [], "kernel_sources": []}
    print(json.dumps(meta, indent=2))
    job = a.job or (HERE / "CURRENT").read_text().strip()
    print(f"job file named by kaggle/CURRENT: {job}")
    print("note: run.ipynb uses this job as it is on GitHub, local unpushed changes are not used")
    if git("status", "--porcelain", "kaggle/") or git("rev-list", "@{u}..HEAD"):
        print("WARNING: uncommitted changes in kaggle/ or unpushed commits; push to GitHub first")
    if a.dry_run:
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        nb = (HERE / "run.ipynb").read_text()
        if a.job:
            nb = nb.replace("$(cat /kaggle/working/physgen/kaggle/CURRENT)", a.job)
        Path(tmp, "run.ipynb").write_text(nb)
        Path(tmp, "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        args = ["kernels", "push", "-p", tmp, "--accelerator", a.accelerator]
        if a.timeout:
            args += ["-t", str(a.timeout)]
        sys.stdout.flush()
        return run(args, env)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--account", help="folder with an access_token file (default: your own kaggle login)")
    p.add_argument("--user", help="expected Kaggle username")
    p.add_argument("--slug", default="physgen-6a")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("whoami", help="print the active Kaggle username")
    s = sub.add_parser("push", help="push run.ipynb as a private GPU notebook")
    s.add_argument("--accelerator", default="NvidiaTeslaT4")
    s.add_argument("--timeout", type=int, help="seconds, passed to kaggle kernels push -t")
    s.add_argument("--dataset", action="append", default=[], help="owner/slug to attach as input (repeatable)")
    s.add_argument("--job", help="kaggle/ script to run instead of the one named in kaggle/CURRENT")
    s.add_argument("--dry-run", action="store_true", help="print the metadata only")
    sub.add_parser("status")
    s = sub.add_parser("logs")
    s.add_argument("-f", action="store_true", help="follow")
    s = sub.add_parser("output")
    s.add_argument("--out", required=True)
    a = p.parse_args()

    env = child_env(a.account)
    if a.cmd == "whoami":
        name = whoami(env)
        print(name or "not authenticated")
        return 0 if name else 1
    if a.cmd == "push":
        return cmd_push(a, env)
    owner = a.user or whoami(env)
    if not owner:
        print("error: not authenticated and no --user given", file=sys.stderr)
        return 2
    kid = f"{owner}/{a.slug}"
    if a.cmd == "status":
        return run(["kernels", "status", kid], env)
    if a.cmd == "logs":
        return run(["kernels", "logs"] + (["-f"] if a.f else []) + [kid], env)
    return run(["kernels", "output", kid, "-p", a.out, "-o"], env)


if __name__ == "__main__":
    sys.exit(main())
