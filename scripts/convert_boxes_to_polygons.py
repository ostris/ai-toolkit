"""One-off: turn the boxes of a dataset's boxes files into polygons with SAM 2.1.

    python scripts/convert_boxes_to_polygons.py --dataset /path/to/dataset

For every image.boxes.txt in the folder and its subfolders (toolkit/caption_grounding.py),
each box is given to SAM as a box prompt on its image and replaced by the outline of
the mask it answers with. The files are rewritten in place:

    [1, 2], [410, 80, 620, 260]  ->  [1, 2], [455, 84, 610, 131, 598, 255, 418, 240]

- an object the mask leaves in pieces (something in front of it) becomes one polygon
  per piece; pieces much smaller than the largest are dropped, and so are holes
- a box SAM finds nothing in stays a box
- shapes that are already polygons are left as they are, so a run can be repeated or
  picked up again after it was stopped
- a polygon starts at its topmost point (the left one of two) and runs clockwise

The weights (facebook/sam2.1-hiera-large, Apache 2.0, 900 MB) download once to
MODELS_PATH/sams/sam2.1-hiera-large.
"""

import argparse
import os
import shutil
import sys

import cv2
import numpy as np
import torch
from dotenv import load_dotenv
from PIL import Image, ImageOps
from tqdm import tqdm

# allow importing from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv()

from toolkit.caption_grounding import parse_boxes, write_boxes
from toolkit.paths import MODELS_PATH

SAM_REPO = "facebook/sam2.1-hiera-large"
SAM_FILES = ["config.json", "model.safetensors", "preprocessor_config.json", "processor_config.json"]
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]
BOX_SCALE = 1000
# a piece under this share of the largest piece's area is a speck
MIN_PIECE_SHARE = 0.1
# a piece with a side under this (of 1000) is about one image token or less
MIN_PIECE_SIDE = 30
# SAM works at this size: a larger image only makes the masks slower to trace
SAM_SIZE = 1024


def load_sam(model: str, device: str):
    from transformers import Sam2Model, Sam2Processor

    if model is None:
        model = os.path.join(MODELS_PATH, "sams", os.path.basename(SAM_REPO))
        if not os.path.exists(os.path.join(model, "model.safetensors")):
            from huggingface_hub import snapshot_download

            print(f"Downloading {SAM_REPO} to {model}")
            snapshot_download(SAM_REPO, local_dir=model, allow_patterns=SAM_FILES)
            # the hub's bookkeeping, not weights
            shutil.rmtree(os.path.join(model, ".cache"), ignore_errors=True)
    return Sam2Model.from_pretrained(model).to(device).eval(), Sam2Processor.from_pretrained(model)


def find_image(stem: str):
    for ext in IMAGE_EXTENSIONS:
        for path in (stem + ext, stem + ext.upper()):
            if os.path.exists(path):
                return path
    return None


def mask_polygons(mask: np.ndarray, tolerance: float, max_points: int) -> list:
    """The outlines of a mask (H, W bool) as polygons, flat x, y on a 0-1000 scale of
    the image, largest piece first. tolerance: how far, of 1000 on the long side, an
    outline may run from its polygon; it is loosened for an outline that needs more
    than max_points."""
    height, width = mask.shape
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < MIN_PIECE_SHARE * cv2.contourArea(contours[0]):
            break
        _, _, piece_width, piece_height = cv2.boundingRect(contour)
        if min(piece_width / width, piece_height / height) * BOX_SCALE < MIN_PIECE_SIDE:
            continue
        epsilon = tolerance / BOX_SCALE * max(height, width)
        points = cv2.approxPolyDP(contour, epsilon, True)
        while len(points) > max_points:
            epsilon *= 1.5
            points = cv2.approxPolyDP(contour, epsilon, True)
        points = points.reshape(-1, 2).astype(np.float64)
        if len(points) < 3:
            continue
        # clockwise on screen (y runs down), from the topmost point, the left one of two
        area = np.sum(points[:, 0] * np.roll(points[:, 1], -1) - np.roll(points[:, 0], -1) * points[:, 1])
        if area < 0:
            points = points[::-1]
        points = np.roll(points, -int(np.lexsort((points[:, 0], points[:, 1]))[0]), axis=0)
        points = np.round(points / [width - 1, height - 1] * BOX_SCALE).clip(0, BOX_SCALE).astype(int)
        polygons.append(points.flatten().tolist())
    return polygons


@torch.no_grad()
def box_masks(sam, processor, image: Image.Image, boxes: list, device: str) -> np.ndarray:
    """The mask (H, W bool) SAM answers each box (0-1000) of an image with."""
    width, height = image.size
    pixels = [[[x1 / BOX_SCALE * width, y1 / BOX_SCALE * height, x2 / BOX_SCALE * width, y2 / BOX_SCALE * height] for x1, y1, x2, y2 in boxes]]
    inputs = processor(images=image, input_boxes=pixels, return_tensors="pt").to(device)
    outputs = sam(**inputs, multimask_output=False)
    masks = processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
    return masks[:, 0].numpy().astype(bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", required=True, help="dataset folder; subfolders are included")
    parser.add_argument("--caption_ext", default="txt", help="extension of the caption files the boxes files belong to")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", default=None, help="a Sam2Model folder or repo instead of the default")
    parser.add_argument("--tolerance", type=float, default=3.0, help="how closely a polygon follows the mask, of 1000")
    parser.add_argument("--max_points", type=int, default=48, help="most points a polygon may have")
    args = parser.parse_args()
    if not os.path.isdir(args.dataset):
        sys.exit(f"Not a folder: {args.dataset}")

    suffix = f".boxes.{args.caption_ext.lstrip('.')}"
    paths = sorted(
        os.path.join(root, name) for root, _, files in os.walk(args.dataset) for name in files if name.endswith(suffix) and not name.startswith(".")
    )
    print(f"Found {len(paths)} boxes files")
    sam, processor = load_sam(args.model, args.device)

    converted = kept = no_image = 0
    for path in tqdm(paths, desc="Boxes to polygons", unit="file"):
        with open(path, "r", encoding="utf-8") as f:
            masks = parse_boxes(f.read())
        boxes = [shape for mask in masks for shape in mask[1:] if len(shape) == 4]
        if not boxes:
            continue
        stem = path[: -len(suffix)]
        image_path = find_image(stem)
        if image_path is None:
            no_image += 1
            continue
        try:
            # upright, as the dataloader sees it
            image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
            image.thumbnail((SAM_SIZE, SAM_SIZE))
            found = iter(box_masks(sam, processor, image, boxes, args.device))
        except Exception as error:
            print(f"Error on {image_path}: {error}")
            continue
        for mask in masks:
            shapes = []
            for shape in mask[1:]:
                polygons = mask_polygons(next(found), args.tolerance, args.max_points) if len(shape) == 4 else None
                if polygons:
                    shapes.extend(polygons)
                    converted += 1
                else:
                    shapes.append(shape)
                    kept += len(shape) == 4
            mask[1:] = shapes
        # the caption file's path is what write_boxes names the boxes file after
        write_boxes(f"{stem}.{args.caption_ext.lstrip('.')}", masks)
    print(f"Converted {converted} boxes to polygons. {kept} boxes stayed boxes (nothing found in them). {no_image} boxes files had no image.")


if __name__ == "__main__":
    main()
