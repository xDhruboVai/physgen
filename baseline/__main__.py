import argparse
import os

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
t.add_argument("--max-train-scenes", type=int, default=None)
e = sub.add_parser("evaluate")
e.add_argument("--root", required=True)
e.add_argument("--run", required=True)
f = sub.add_parser("finetune", help="end-to-end fine-tuning of VideoMAE V2 (frozen vs fine-tuned ablation)")
f.add_argument("--root", required=True)
f.add_argument("--out", required=True)
f.add_argument("--model", default="OpenGVLab/VideoMAEv2-Base")
f.add_argument("--unfreeze", type=int, default=4, help="number of trainable last transformer blocks (12 = all)")
f.add_argument("--lora", type=int, default=0, help="LoRA rank; >0 keeps the encoder frozen and trains adapters (ignores --unfreeze)")
f.add_argument("--lora-blocks", type=int, default=None, help="number of last blocks given adapters (default: all)")
f.add_argument("--lr-lora", type=float, default=1e-4)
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
f.add_argument("--augment", action="store_true", help="colour/blur/noise/JPEG augmentation, identical for both clips of a scene")
f.add_argument("--aug-strength", type=float, default=1.0, help="scales every augmentation deviation (0 = none)")
s = sub.add_parser("score", help="score real or AI-generated video files with a trained run")
s.add_argument("--run", required=True)
s.add_argument("--videos", required=True, help="folder of video files, searched recursively")
s.add_argument("--out", required=True)
s.add_argument("--labels", default=None, help="CSV with clip_file and class (docs/real_test_protocol.md)")
s.add_argument("--all-clean", action="store_true", help="treat every video as violation-free (false alarms)")
s.add_argument("--no-amp", action="store_true", help="full precision, if a GPU returns NaN")
v = sub.add_parser("vlm-score", help="zero-shot vision-language model on ordinary video files (A8a)")
v.add_argument("--videos", default=None)
v.add_argument("--out", required=True)
v.add_argument("--labels", default=None)
v.add_argument("--all-clean", action="store_true")
v.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
v.add_argument("--frames", type=int, default=16, help="frames shown to the VLM")
v.add_argument("--m2", default=None, help="synthetic dataset root: score a fixed seeded subset instead of --videos")
v.add_argument("--split", default="val")
v.add_argument("--per-class", type=int, default=25)
v.add_argument("--prompt", default="v1", help="prompt wording version (see baseline/vlm.py)")
v.add_argument("--seed", type=int, default=0)
v.add_argument("--limit", type=int, default=None, help="only the first N videos (pilot)")
v.add_argument("--adapter", default=None, help="LoRA adapter folder written by vlm-finetune (needs peft)")
w = sub.add_parser("vlm-finetune", help="LoRA fine-tuning of the vision-language model (A8b)")
w.add_argument("--root", required=True)
w.add_argument("--out", required=True)
w.add_argument("--seed", type=int, default=0)
w.add_argument("--epochs", type=int, default=3)
w.add_argument("--max-train-scenes", type=int, default=2000)
w.add_argument("--max-minutes", type=float, default=None, help="pause (exit code 3) after this many minutes")
w.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
w.add_argument("--rank", type=int, default=8)
w.add_argument("--alpha", type=int, default=16)
w.add_argument("--lr", type=float, default=1e-4)
w.add_argument("--accum", type=int, default=8, help="clips per optimizer step (effective batch), over all GPUs")
w.add_argument("--warmup", type=int, default=50, help="optimizer steps (at most a tenth of the run)")
w.add_argument("--per-class", type=int, default=25, help="clips per class in the val and test subsets")
w.add_argument("--test-reference", default="results/vlm0_v1_synth_test_id/subset.csv",
               help="A8a's test_id subset, checked when --per-class is 25 ('none' to skip)")
w.add_argument("--check-reload", action="store_true", help="reload the saved adapter and compare one score")
w.add_argument("--loss", choices=("mean", "decision"), default="mean",
               help="mean over the answer tokens, or weighted on the violation decision")
a = p.parse_args()
_cap = os.environ.get("PHYSGEN_VRAM_GB")  # optional hard cap on this process's PyTorch GPU memory (allocation fails instead)
if _cap:
    import torch
    if torch.cuda.is_available():
        _total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(_cap) / _total))
if a.cmd == "score":
    from .score import main
    main(a)
elif a.cmd == "vlm-score":
    from .vlm import main
    main(a)
elif a.cmd == "vlm-finetune":
    from .vlm_finetune import main
    main(a)
elif a.cmd == "finetune":
    from .finetune import main
    main(a)
elif a.cmd == "train":
    train(a.root, a.out, a.features, a.pairwise, a.epochs, seed=a.seed, max_train_scenes=a.max_train_scenes)
else:
    evaluate(a.root, a.run)
