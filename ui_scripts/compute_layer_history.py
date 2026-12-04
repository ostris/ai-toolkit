"""Per-tensor weight history across a job's checkpoints, for the Insights tab.

The Insights tab answers "is this run going bad in the weights themselves" from
the insights/* scalars, the PCA'd trajectory and the sample map, but every one of
those is an aggregate over all the parameters. They say the weights moved; they
do not say which layers moved them. When a LoRA goes burnt the useful line is
usually a single matrix whose norm ran away while everything else stayed flat,
and that is only visible if you measure the same tensor at every checkpoint.

So this walks output/<job>/*.safetensors oldest to newest and records the L2
norm, the mean and the abs-max of every tensor at each step, then writes
insights/layer_history.json next to the checkpoints. The tab reads it back
through /api/jobs/<id>/layer_history and plots one tensor at a time.

Checkpoints are loaded whole on the CPU, so a job with hundreds of saves is slow,
and the JSON grows with tensors x checkpoints (a few MB for a full tensor list).
--max-checkpoints thins the checkpoint list and --filter keeps only the tensors
you actually care about, which is what you want on a full fine-tune:

    python ui_scripts/compute_layer_history.py --job plfun-moss5_copy
    python ui_scripts/compute_layer_history.py output/plfun-moss5_copy --max-checkpoints 40
    python ui_scripts/compute_layer_history.py --job plfun-moss5 --filter lora_up
    python ui_scripts/compute_layer_history.py --job plfun-moss5 --out /tmp/layer.json

Re-running overwrites the file. Nothing in the training path reads it, it exists
only for the UI, so regenerate it whenever you like. Norms are computed in the
stored dtype rather than upcast to float32 -- upcasting a full fine-tune tensor
would double the peak memory for no gain in a number plotted on a log-ish axis.
"""

import argparse
import glob
import json
import os
import re
import sys

import torch
from safetensors.torch import load_file

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STEP_RE = re.compile(r"_(\d+)\.safetensors$")


def find_checkpoints(folder):
    """(step, path) for every numbered checkpoint, oldest first.

    The trainer zero-pads the step into the file name, so anything the regex
    matches is a checkpoint; merged exports and the final unnumbered save are
    skipped rather than plotted as a step of their own.
    """
    out = []
    for f in glob.glob(os.path.join(folder, "*.safetensors")):
        m = STEP_RE.search(os.path.basename(f))
        if m:
            out.append((int(m.group(1)), f))
    out.sort(key=lambda x: x[0])
    return out


def thin(checkpoints, max_checkpoints):
    """Keep at most max_checkpoints, always including the oldest and newest.

    The endpoints matter more than the middle: the first step is the baseline
    every later norm is compared against, and the last one is the checkpoint
    someone is about to go and use.
    """
    if max_checkpoints <= 0 or len(checkpoints) <= max_checkpoints:
        return checkpoints
    last = len(checkpoints) - 1
    picked = sorted(
        {round(i * last / (max_checkpoints - 1)) for i in range(max_checkpoints)}
    )
    return [checkpoints[i] for i in picked]


def measure(tensor, step):
    # the step rides along inside every point: a thinned run is not contiguous,
    # and the UI plots against the real step rather than an index
    return {
        "step": step,
        "l2": float(torch.linalg.vector_norm(tensor).item()),
        "mean": float(tensor.mean().item()),
        "max": float(tensor.abs().max().item()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=None,
                    help="job folder holding the checkpoints")
    ap.add_argument("--job", default=None, help="job name under output/")
    ap.add_argument("--out", default=None,
                    help="output JSON (default: <job folder>/insights/layer_history.json)")
    ap.add_argument("--max-checkpoints", type=int, default=60,
                    help="thin the checkpoint list to this many steps, 0 keeps all")
    ap.add_argument("--filter", action="append", default=[],
                    help="only tensors whose name contains this substring, repeatable")
    ap.add_argument("--max-tensors", type=int, default=0,
                    help="cap the tensor list (alphabetical) to keep the JSON small")
    args = ap.parse_args()

    if args.path:
        folder = args.path
    elif args.job:
        folder = os.path.join(REPO_ROOT, "output", args.job)
    else:
        ap.error("pass a job folder or --job <name>")

    if not os.path.isdir(folder):
        print(f"No such folder: {folder}")
        return 1

    checkpoints = thin(find_checkpoints(folder), args.max_checkpoints)
    if not checkpoints:
        print(f"No numbered checkpoints in {folder}")
        return 1
    print(f"{len(checkpoints)} checkpoints, step {checkpoints[0][0]} to {checkpoints[-1][0]}")

    # the tensor list is taken from the oldest checkpoint so every series shares
    # one x-axis; a tensor that appears later (or vanishes) is recorded as null
    names = sorted(load_file(checkpoints[0][1], device="cpu").keys())
    if args.filter:
        needles = [f.lower() for f in args.filter]
        names = [n for n in names if any(k in n.lower() for k in needles)]
    if args.max_tensors > 0:
        names = names[: args.max_tensors]
    if not names:
        print("No tensors left after --filter")
        return 1
    print(f"{len(names)} tensors tracked")

    history = {n: [] for n in names}
    steps = []
    for i, (step, fpath) in enumerate(checkpoints, 1):
        steps.append(step)
        sd = load_file(fpath, device="cpu")
        for name in names:
            t = sd.get(name)
            history[name].append(None if t is None else measure(t, step))
        del sd
        print(f"  [{i}/{len(checkpoints)}] step {step}", flush=True)

    out = args.out or os.path.join(folder, "insights", "layer_history.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"steps": steps, "tensor_names": names, "history": history}, f)

    print(f"Wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
