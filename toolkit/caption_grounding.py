"""Caption grounding: which words of a caption are where in the image.

Model independent: a captioner writes its caption, asks its model
``build_grounding_prompt(caption)`` about the same image, and hands the reply to
``parse_grounding_response``. The result is saved as the caption file:

    {"caption": "A blue bird flying over two people",
     "masks": [[[1, 2], [410, 80, 620, 260]],
               [[5, 6], [50, 600, 480, 980], [520, 610, 940, 990]]]}

masks: one entry per located part of the caption. [first, last] are word positions in
``caption.split()``, counted from 0, both included. Every list after it is a box
[x1, y1, x2, y2] on a 0-1000 scale of the image, origin top left (the order Qwen VL
models answer in). A range that names several things has one box per thing.

The prompt shows the caption with each word's position written before it. Models read
those positions reliably; asked to count them on their own they get them wrong.
"""

import json
import re
from typing import List

GROUNDING_PROMPT = """Here is a caption of this image, with the position number of each word written before it:

{caption}

For each object or person the caption names, give the positions of the words that name it and where it is in the image.

Return only JSON in exactly this shape, on one line, with no markdown:
[[[first,last],[x1,y1,x2,y2]],[[first,last],[x1,y1,x2,y2]]]

- first and last are the positions of the first and last word of the wording that names the thing: the noun together with its own adjectives. For "3:small 4:brown 5:dog" that is [3,5].
- every thing gets its own entry with the positions of its own wording, also when two things are named with the same words.
- the box tightly encloses the whole visible object.
- wording that covers several things, such as "two birds", is written once per thing: the same [first,last] again, each with its own box.
- skip scenery and anything wider than most of the image: background, sky, ground, walls, trees, crowds, lighting.
- skip anything the caption names that is not visible in the image."""

BOX_SCALE = 1000

_STRING_RE = re.compile(r'"(?:[^"\\]|\\.)*"')
_TOKEN_RE = re.compile(r"[\[\]]|-?\d+(?:\.\d+)?")


def caption_from_file_text(text: str) -> str:
    """The caption inside a caption file's text: the text itself, or the "caption" of
    a grounded caption file, so a grounded file can be grounded again."""
    text = (text or "").strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return text
        if isinstance(data, dict) and isinstance(data.get("caption"), str):
            return data["caption"].strip()
    return text


def number_caption_words(caption: str) -> str:
    """The caption with each word's position before it: 0:A 1:blue 2:bird"""
    return " ".join(f"{index}:{word}" for index, word in enumerate(caption.split()))


def build_grounding_prompt(caption: str) -> str:
    return GROUNDING_PROMPT.format(caption=number_caption_words(caption))


def _lenient_tree(text: str) -> list:
    """The nested lists of numbers in a model's answer, whatever surrounds them.
    Reading brackets and numbers instead of parsing JSON survives stray or missing
    brackets, markdown fences and an answer cut off at the token limit."""
    root = []
    stack = [root]
    for token in _TOKEN_RE.findall(_STRING_RE.sub("", text)):
        if token == "[":
            stack[-1].append([])
            stack.append(stack[-1][-1])
        elif token == "]":
            if len(stack) > 1:
                stack.pop()
        else:
            stack[-1].append(int(round(float(token))))
    return root


def _is_flat(node) -> bool:
    return isinstance(node, list) and not any(isinstance(value, list) for value in node)


def _boxes(items: list) -> List[List[int]]:
    """The boxes behind an entry's range: [x1,y1,x2,y2] lists, several of them in one
    list, a box as two corner points, or the numbers written bare. A list of any other
    length is a broken box and is skipped on its own, so it cannot shift the others."""
    boxes, bare, corner = [], [], None
    for item in items:
        if not isinstance(item, list):
            bare.append(item)
        elif not _is_flat(item):
            boxes.extend(_boxes(item))
        elif len(item) == 2:
            if corner is None:
                corner = item
            else:
                boxes.append(corner + item)
                corner = None
        elif len(item) % 4 == 0:
            boxes.extend(item[i : i + 4] for i in range(0, len(item), 4))
    if len(bare) % 4 == 0:
        boxes.extend(bare[i : i + 4] for i in range(0, len(bare), 4))
    return boxes


def _entries(node: list, found: list) -> list:
    """Every [first, last, boxes] in the tree: a list that starts with a two-number
    list, or a flat list of a range and whole boxes. Other lists are only wrappers."""
    for child in node:
        if not isinstance(child, list) or not child:
            continue
        if _is_flat(child[0]) and len(child[0]) == 2:
            found.append([child[0][0], child[0][1], _boxes(child[1:])])
        elif _is_flat(child) and len(child) >= 6 and len(child) % 4 == 2:
            found.append([child[0], child[1], _boxes(child[2:])])
        else:
            _entries(child, found)
    return found


def parse_grounding_response(text: str, caption: str) -> list:
    """A model's answer to the grounding prompt -> masks for ``caption``, cleaned.

    Accepts the shapes models actually produce: [[first,last],[box]],
    [[first,last],[box],[box]], [[first,last],[[box],[box]]], [first,last,x1,y1,x2,y2],
    a box as [[x1,y1],[x2,y2]], and the same range repeated once per box. Dropped:
    ranges outside the caption, broken boxes, boxes without area, entries left with no
    box. Boxes are clamped to 0-1000 with their corners put in order; boxes of the
    same range are merged into one entry.
    """
    word_count = len(caption.split())
    merged = {}
    for first, last, boxes in _entries(_lenient_tree(text or ""), []):
        if first > last:
            first, last = last, first
        if first < 0 or last >= word_count:
            continue
        kept = merged.setdefault((first, last), [])
        for box in boxes:
            x1, y1, x2, y2 = (min(max(value, 0), BOX_SCALE) for value in box)
            box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            if box[0] < box[2] and box[1] < box[3] and box not in kept:
                kept.append(box)
    return [[[first, last], *boxes] for (first, last), boxes in merged.items() if boxes]


def format_grounding_caption(caption: str, masks: list) -> str:
    """The caption file's content."""
    return json.dumps({"caption": caption, "masks": masks}, ensure_ascii=False, separators=(",", ":"))
