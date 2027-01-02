"""Data-aware rounding for a converted Qwen4 W4A8 file (see
extensions_built_in/llm_models/src/qwen4_calibrate.py): re-picks the 4-bit codes of the
expert banks and W4A8 linears against real captioning inputs. Scales and layout are
kept, the code tensors are rewritten inside the file.

Run it once on a file fresh out of convert_qwen4_to_w4a8.py. The dataset is a folder of
images with a caption .txt next to each (the training layout).

Usage:
    python scripts/calibrate_qwen4_w4a8.py /path/to/dataset
    python scripts/calibrate_qwen4_w4a8.py /path/to/dataset --file /path/qwen4_35b_a3b_w4a8.safetensors \
        --source Qwen/Qwen4-35B-A3B --images 768
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="folder of images with a caption .txt next to each")
    parser.add_argument("--file", default=None, help="converted file to calibrate (default: MODELS_PATH/text_encoders/qwen4_35b_a3b_w4a8.safetensors)")
    parser.add_argument("--source", default="Qwen/Qwen4-35B-A3B", help="HF repo id or folder of the float weights the file was converted from")
    parser.add_argument("--images", type=int, default=768, help="how many dataset items to calibrate on")
    parser.add_argument("--skip", type=int, default=0, help="items to skip at the start of the (evenly spread) selection")
    parser.add_argument("--max_side", type=int, default=1024, help="longest image side fed to the model")
    parser.add_argument("--layers_per_pass", type=int, default=8, help="text layers measured per pass over the data (4.6 GB of VRAM each)")
    parser.add_argument("--prior_rows", type=float, default=1024.0, help="pseudo-rows of bank-wide statistics blended into each expert's own")
    parser.add_argument("--first_layer", type=int, default=0, help="resume an interrupted run at this text layer")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import numpy as np
    import torch
    from PIL import Image

    from extensions_built_in.llm_models.qwen4 import Qwen4LLM
    from extensions_built_in.llm_models.src.qwen4_convert import DEFAULT_FILENAME
    from extensions_built_in.llm_models.src.qwen4_calibrate import calibrate_qwen4_w4a8
    from extensions_built_in.llm_models.src.qwen4_model import build_sequence_embeds
    from toolkit.config_modules import ModelConfig
    from toolkit.paths import MODELS_PATH

    path = args.file or os.path.join(MODELS_PATH, "text_encoders", DEFAULT_FILENAME)
    t0 = time.time()

    def say(msg):
        print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

    files = sorted(f for f in os.listdir(args.dataset) if f.lower().endswith(IMAGE_EXTS))
    files = [f for f in files[:: max(1, len(files) // 8192)] if os.path.exists(os.path.join(args.dataset, os.path.splitext(f)[0] + ".txt"))]
    step = max(1, len(files) // (args.images + args.skip))
    files = files[::step][args.skip : args.skip + args.images]
    if not files:
        raise SystemExit(f"no image + .txt pairs in {args.dataset}")

    config = ModelConfig(arch="qwen4", name_or_path=path, quantize=True, model_kwargs={"cuda_graph": False, "mtp_depth": 0})
    llm = Qwen4LLM(torch.device(args.device), config, dtype="bf16")
    llm.load_model()
    model, dev = llm.model, llm.device_torch

    items = []
    with torch.no_grad():
        for f in files:
            img = Image.open(os.path.join(args.dataset, f)).convert("RGB")
            scale = min(1.0, args.max_side / max(img.size))
            if scale < 1.0:
                img = img.resize((max(32, int(img.width * scale)), max(32, int(img.height * scale))), Image.BICUBIC)
            pixels = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float()[None] / 127.5 - 1.0
            with open(os.path.join(args.dataset, os.path.splitext(f)[0] + ".txt"), encoding="utf-8") as fh:
                caption = fh.read().strip()
            lat = llm.encode_images(pixels.to(dev))
            ids, types, _ = llm._sequence(lat.get("media_ids")[0].long(), lat.get("media_types")[0].long(), caption)
            items.append((ids, types, lat.tensor[0], lat.get("grid_thw")[0].tolist()))
    say(f"{len(items)} calibration sequences, {sum(i[0].shape[0] for i in items)} tokens")

    def run():
        for ids, types, media, grid in items:
            embeds = build_sequence_embeds(model, ids, media.to(llm.torch_dtype), [model.config.image_token_id])
            position_ids, _ = model.get_rope_index(ids, types, image_grid_thw=torch.tensor([grid], device=dev))
            model.forward_hidden(embeds, position_ids, ids[None])

    report = calibrate_qwen4_w4a8(
        model, run, args.source, path, layers_per_pass=args.layers_per_pass, prior_rows=args.prior_rows, status_fn=say,
        first_layer=args.first_layer,
    )
    before = sum(b for b, _ in report.values()) / len(report)
    after = sum(a for _, a in report.values()) / len(report)
    say(f"Rewrote the codes of {len(report)} layers in {path}: mean relative output error {before:.2e} -> {after:.2e}")


if __name__ == "__main__":
    main()
