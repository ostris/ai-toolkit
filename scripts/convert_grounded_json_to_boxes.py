"""One-off: grounded .json captions -> a plain .txt caption and its .boxes.txt file.

    python scripts/convert_grounded_json_to_boxes.py --dataset /path/to/dataset

For every image.json in the folder and its subfolders that is a grounded caption
({"caption": "...", "masks": [...]}), writes image.txt (the caption, replacing one
that is there) and image.boxes.txt (the masks, one word range per line). The .json
files are left as they are; any other .json is skipped.
"""

import argparse
import json
import os
import sys

# allow importing from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit.caption_grounding import is_shape, write_boxes


def grounded(path: str):
    """(caption, masks) of a grounded .json caption file, or None for any other file."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("caption"), str) or not isinstance(data.get("masks"), list):
        return None
    masks = []
    for entry in data["masks"]:
        try:
            first, last = (int(value) for value in entry[0])
            shapes = [[float(value) for value in shape] for shape in entry[1:]]
        except (TypeError, ValueError, IndexError):
            continue
        shapes = [[int(value) if value.is_integer() else value for value in shape] for shape in shapes if is_shape(shape)]
        if shapes:
            masks.append([[first, last], *shapes])
    return data["caption"].strip(), masks


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", required=True, help="dataset folder; subfolders are included")
    args = parser.parse_args()
    if not os.path.isdir(args.dataset):
        sys.exit(f"Not a folder: {args.dataset}")

    converted = skipped = with_masks = 0
    for root, _, files in os.walk(args.dataset):
        for name in sorted(files):
            if not name.lower().endswith(".json") or name.startswith("."):
                continue
            found = grounded(os.path.join(root, name))
            if found is None:
                skipped += 1
                continue
            caption, masks = found
            caption_path = os.path.join(root, os.path.splitext(name)[0] + ".txt")
            with open(caption_path, "w", encoding="utf-8") as f:
                f.write(caption)
            write_boxes(caption_path, masks)
            converted += 1
            with_masks += bool(masks)
    print(f"Converted {converted} grounded captions ({with_masks} with boxes). Skipped {skipped} other .json files.")


if __name__ == "__main__":
    main()
