import argparse

from .train import FEATURES, evaluate, train

p = argparse.ArgumentParser(prog="baseline", description="Frozen-backbone temporal head (doc section 10)")
sub = p.add_subparsers(dest="cmd", required=True)
t = sub.add_parser("train")
t.add_argument("--root", required=True)
t.add_argument("--out", required=True)
t.add_argument("--features", default=FEATURES)
t.add_argument("--pairwise", action="store_true", help="add the c0-vs-violating ranking loss")
t.add_argument("--epochs", type=int, default=60)
t.add_argument("--seed", type=int, default=0)
e = sub.add_parser("evaluate")
e.add_argument("--root", required=True)
e.add_argument("--run", required=True)
f = sub.add_parser("finetune", help="end-to-end fine-tuning of VideoMAE V2 (frozen vs fine-tuned ablation)")
f.add_argument("--root", required=True)
f.add_argument("--out", required=True)
f.add_argument("--model", default="OpenGVLab/VideoMAEv2-Base")
f.add_argument("--unfreeze", type=int, default=4, help="number of trainable last transformer blocks (12 = all)")
f.add_argument("--window", type=int, default=16)
f.add_argument("--stride", type=int, default=8)
f.add_argument("--epochs", type=int, default=6)
f.add_argument("--lr-head", type=float, default=3e-4)
f.add_argument("--lr-backbone", type=float, default=3e-5)
f.add_argument("--scenes-per-step", type=int, default=2)
f.add_argument("--accum", type=int, default=2)
f.add_argument("--pairwise", action="store_true")
f.add_argument("--seed", type=int, default=0)
f.add_argument("--max-minutes", type=float, default=None, help="pause (exit code 3) after this many minutes")
f.add_argument("--stop-file", default=None, help="pause (exit code 3) when this file exists")
f.add_argument("--max-train-scenes", type=int, default=None)
f.add_argument("--eval-only", action="store_true")
a = p.parse_args()
if a.cmd == "finetune":
    from .finetune import main
    main(a)
elif a.cmd == "train":
    train(a.root, a.out, a.features, a.pairwise, a.epochs, seed=a.seed)
else:
    evaluate(a.root, a.run)
