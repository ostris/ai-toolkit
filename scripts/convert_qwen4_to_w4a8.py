"""Convert Qwen4-35B-A3B (HF repo or local folder) into the single ComfyUI-layout W4A8
safetensors file the ``qwen4`` arch loads (see
extensions_built_in/llm_models/src/qwen4_convert.py for the layout).

This is the first of two offline steps (the toolkit never converts on the fly; it loads
the finished file from the hub or from MODELS_PATH/text_encoders). The second,
scripts/calibrate_qwen4_w4a8.py, re-rounds the 4-bit codes against real captioning
inputs.

Usage:
    python scripts/convert_qwen4_to_w4a8.py Qwen/Qwen4-35B-A3B
    python scripts/convert_qwen4_to_w4a8.py <repo_or_dir> /path/out.safetensors --device cuda:1
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="HF repo id or local folder with the Qwen4 safetensors shards")
    parser.add_argument("out", nargs="?", default=None, help="output file (default: MODELS_PATH/text_encoders/qwen4_35b_a3b_w4a8.safetensors)")
    parser.add_argument("--device", default="cuda", help="device the quantization runs on")
    args = parser.parse_args()

    from extensions_built_in.llm_models.src.qwen4_convert import DEFAULT_FILENAME, convert_qwen4_to_w4a8
    from toolkit.paths import MODELS_PATH

    out = args.out or os.path.join(MODELS_PATH, "text_encoders", DEFAULT_FILENAME)
    t0 = time.time()
    convert_qwen4_to_w4a8(args.source, out, device=args.device, status_fn=lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True))
    print(f"Wrote {out} ({os.path.getsize(out) / 2**30:.1f} GB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
