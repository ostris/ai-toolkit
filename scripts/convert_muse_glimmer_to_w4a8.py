"""Convert Muse Glimmer 1.5 30B (bf16) and its DFlash drafter into the single ComfyUI-layout
W4A8 file the ``muse_glimmer`` arch and ComfyUI load (layout and method in
extensions_built_in/llm_models/src/muse_glimmer_convert.py). An offline step: the toolkit
only ever loads the finished file.

With a dataset (a folder of images with a caption .txt next to each) the 4-bit codes are
rounded against what the layers really see: those captioned images and pages of the
--text files. Without one every code goes to its nearest level.

Usage:
    python scripts/convert_muse_glimmer_to_w4a8.py --dataset /path/to/dataset
    python scripts/convert_muse_glimmer_to_w4a8.py --source <repo_or_dir> --drafter <repo_or_dir> --out out.safetensors
"""

import argparse
import glob
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def folder(source: str) -> str:
    if os.path.isdir(source):
        return source
    import huggingface_hub

    return huggingface_hub.snapshot_download(source, allow_patterns=["*.safetensors", "*.json"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="meta-models/Muse-Glimmer-1.5-30B")
    parser.add_argument("--drafter", default="meta-models/Muse-Glimmer-1.5-30B-assistant")
    parser.add_argument("--out", default=None, help="default: MODELS_PATH/text_encoders/muse_glimmer_1.5_30b_w4a8.safetensors")
    parser.add_argument("--dataset", default=None, help="folder of images with a caption .txt next to each")
    parser.add_argument("--images", type=int, default=160)
    parser.add_argument("--max_pixels", type=int, default=768 * 768)
    parser.add_argument("--text", nargs="*", default=[f"{ROOT}/*.md", f"{ROOT}/toolkit/*.py"], help="text file patterns")
    parser.add_argument("--texts", type=int, default=64, help="text pages of 1024 tokens")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from extensions_built_in.llm_models.src.muse_glimmer_convert import (
        DEFAULT_FILENAME, calibration_embeds, calibration_items, convert_muse_glimmer_to_w4a8,
    )
    from toolkit.paths import MODELS_PATH

    t0 = time.time()

    def say(msg):
        print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

    out = args.out or os.path.join(MODELS_PATH, "text_encoders", DEFAULT_FILENAME)
    source, drafter = folder(args.source), folder(args.drafter)
    embeds = None
    if args.dataset is not None:
        texts = sorted(p for pattern in args.text for p in glob.glob(pattern))
        items = calibration_items(source, args.dataset, args.images, args.max_pixels, texts, args.texts)
        embeds = calibration_embeds(source, items, args.device)
        say(f"{len(embeds)} calibration sequences, {sum(e.shape[1] for e in embeds)} tokens")
    convert_muse_glimmer_to_w4a8(source, drafter, out, embeds, device=args.device, status_fn=say)
    say(f"Wrote {out} ({os.path.getsize(out) / 1e9:.1f} GB)")


if __name__ == "__main__":
    main()
