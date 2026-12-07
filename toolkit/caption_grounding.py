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

The prompt shows the caption with each word's position written before it and asks
for the answer in the shape Qwen VL models are trained to ground in, with the caption
words as the label: {"label": "3:small 4:brown 5:dog", "bbox_2d": [x1, y1, x2, y2]}.
Models copy numbered words reliably; asked for bare positions they miscount, and
asked for a shape of their own they break it.
"""

import json
import re

GROUNDING_PROMPT = """Here is a caption of this image. Each word has its position number written before it:

{caption}

Go through the caption and find the things it names that can be seen in the image: people, animals, objects, their named parts and clothing, and written text. For each one, give the caption words that name it and its bounding box.

Return only a JSON list on one line, with no markdown, one item per thing:
[{{"label": "3:small 4:brown 5:dog", "bbox_2d": [x1, y1, x2, y2]}}]

- label: the words that name the thing, copied from the caption, every word with its own number from the caption. Keep it short: the noun with its own adjectives, and nothing about what it wears, holds or does.
- parts and clothing are their own items. "0:A 1:girl 2:in 3:a 4:yellow 5:shirt 6:with 7:blue 8:eyes" is three items: "0:A 1:girl" with the box of the whole girl, "3:a 4:yellow 5:shirt" with the box of the shirt, and "7:blue 8:eyes" with a box for each eye.
- one item per thing. "two birds" or "a pair of gloves" is one item per bird or glove, with the same label and its own box.
- text written in the image: the label is the quoted words, and the box encloses all of that text. A number or a line of text is one item, not one per character.
- bbox_2d tightly encloses the whole visible thing.
- only things the caption names. Something in the image that the caption has no words for gets no item, and a label is never made of words that are not in the caption.
- leave out the place and the surroundings (room, street, landscape, sky, ground, weather), and words about style, quality, mood, lighting, time of day, and the image as a whole (photo, poster, painting).
- leave out anything that is not visible in the image."""

BOX_SCALE = 1000
# a box over this share of the image says nothing about where its words are
FULL_IMAGE_AREA = 0.95
# a box with a side under this is about one image token or less: buttons, far-off eyes
MIN_BOX_SIDE = 30

_NUMBER = r"\s*(-?\d+(?:\.\d+)?)\s*"
# a label, or a box: any list of four numbers, with or without its key
_EVENT_RE = re.compile(r'"label"\s*:\s*"((?:[^"\\]|\\.)*)"|\[' + ",".join([_NUMBER] * 4) + r"\]")
# a label word, with its position when the model wrote one
_LABEL_WORD_RE = re.compile(r"(?:(\d+):\s*)?(\S+)")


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


def _plain(word: str) -> str:
    """A word as it is compared: case and punctuation do not count."""
    return re.sub(r"\W+", "", word).lower() or word


def _label_range(label: str, plain_words: list):
    """(first, last) of a label like '3:small 4:brown 5:dog', or None. The words say
    which caption words are meant and the numbers which occurrence of them: models
    write a number one off more often than they miscopy a word."""
    parts = [(int(number) if number else None, _plain(word)) for number, word in _LABEL_WORD_RE.findall(label)]
    if not parts:
        return None
    wanted = [word for _, word in parts]
    size = len(wanted)
    # where the label would start, by each of its numbers
    starts = sorted(number - index for index, (number, _) in enumerate(parts) if number is not None)
    found = [index for index in range(len(plain_words) - size + 1) if plain_words[index : index + size] == wanted]
    if found and starts:
        first = min(found, key=lambda index: abs(index - starts[len(starts) // 2]))
        return first, first + size - 1
    if found:
        # no number: only when the words are in the caption once
        return (found[0], found[0] + size - 1) if len(found) == 1 else None
    # a miscopied word: the numbers, when they are one run and most words fit
    numbers = [number for number, _ in parts]
    if None in numbers or numbers != list(range(numbers[0], numbers[0] + size)) or numbers[-1] >= len(plain_words):
        return None
    hits = sum(plain_words[number] == word for number, word in parts)
    return (numbers[0], numbers[-1]) if hits * 2 >= size else None


def parse_grounding_response(text: str, caption: str) -> list:
    """A model's answer to the grounding prompt -> masks for ``caption``, cleaned.

    The answer is read as labels and boxes in the order they are written, not as JSON:
    a box belongs to the label before it (to the label after it when the answer starts
    with a box). That reads every shape models give the items: closed with the wrong
    bracket, one label with many boxes, one object with the label and box keys
    repeated, cut off at the token limit. Dropped: labels that are not words of the
    caption (with their boxes), boxes with a side under MIN_BOX_SIDE, boxes over the
    whole image. Boxes are clamped to 0-1000 with their corners put in order; boxes of
    the same range are merged into one entry.
    """
    plain_words = [_plain(word) for word in caption.split()]
    events = [(match.group(1), match.groups()[1:]) for match in _EVENT_RE.finditer(text or "")]
    box_first = bool(events) and events[0][0] is None
    merged = {}
    span, waiting = None, []
    for label, numbers in events:
        if label is None and box_first:
            waiting.append(numbers)
            continue
        if label is None:
            boxes = [numbers]
        else:
            try:
                label = json.loads(f'"{label}"')
            except json.JSONDecodeError:
                pass
            span = _label_range(label, plain_words)
            boxes, waiting = waiting, []
        if span is None:
            continue
        kept = merged.setdefault(span, [])
        for numbers in boxes:
            x1, y1, x2, y2 = (min(max(round(float(value)), 0), BOX_SCALE) for value in numbers)
            box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            width, height = box[2] - box[0], box[3] - box[1]
            if min(width, height) >= MIN_BOX_SIDE and width * height < FULL_IMAGE_AREA * BOX_SCALE * BOX_SCALE and box not in kept:
                kept.append(box)
    return [[[first, last], *boxes] for (first, last), boxes in merged.items() if boxes]


def format_grounding_caption(caption: str, masks: list) -> str:
    """The caption file's content."""
    return json.dumps({"caption": caption, "masks": masks}, ensure_ascii=False, separators=(",", ":"))
