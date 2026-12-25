"""Caption grounding: which words of a caption are where in the image.

Model independent: a captioner writes its caption, asks its model
``build_grounding_prompt(caption)`` about the same image, and hands the reply to
``parse_grounding_response``. The masks go in a boxes file next to the caption file,
named after it: image.txt -> image.boxes.txt, image.caption -> image.boxes.caption.
The caption file stays the plain caption. One line per located part of the caption,
only the lists:

    [1, 2], [410, 80, 620, 260]
    [5, 6], [50, 600, 480, 980], [520, 610, 940, 990]
    [8, 9], [100, 100, 300, 120, 280, 400, 90, 380]

[first, last] are word positions in ``caption.split()``, counted from 0, both
included. Every list after it is a shape on a 0-1000 scale of the image, origin top
left: four numbers are a box [x1, y1, x2, y2] (the order Qwen VL models answer in),
six or more are a polygon [x1, y1, x2, y2, x3, y3, ...]. A range that names several
things has one shape per thing.

A model that sets ``use_caption_boxes`` gets a caption and its boxes file from the
dataloader as one string, the same one a grounded sample prompt is:

    {"caption": "A blue bird flying over two people", "masks": [[[1, 2], [410, 80, 620, 260]], ...]}

The prompt shows the caption with each word's position written before it and asks
for the answer in the shape Qwen VL models are trained to ground in, with the caption
words as the label: {"label": "3:small 4:brown 5:dog", "bbox_2d": [x1, y1, x2, y2]}.
Models copy numbered words reliably; asked for bare positions they miscount, and
asked for a shape of their own they break it. A long label (a quoted passage) is
written by its ends, "49:Test ... 60:Lineup!", so it does not use up the answer.

A model trained for it is given the image and the caption with no instruction and
answers in numbers only; ``parse_grounding_lines`` reads that answer.
"""

import json
import os
import re

GROUNDING_PROMPT = """Here is a caption of this image. Each word has its position number written before it:

{caption}

Go through the caption and find the things it names that can be seen in the image: people, animals, objects, their named parts and clothing, and written text. For each one, give the caption words that name it and its bounding box.

Return only a JSON list on one line, with no markdown, one item per thing:
[{{"label": "3:small 4:brown 5:dog", "bbox_2d": [x1, y1, x2, y2]}}]

- label: the words that name the thing, copied from the caption, every word with its own number from the caption. Keep it short: the noun with its own adjectives, and nothing about what it wears, holds or does.
- parts and clothing are their own items. "0:A 1:girl 2:in 3:a 4:yellow 5:shirt 6:with 7:blue 8:eyes" is three items: "0:A 1:girl" with the box of the whole girl, "3:a 4:yellow 5:shirt" with the box of the shirt, and "7:blue 8:eyes" with a box for each eye.
- one item per thing. "two birds" or "a pair of gloves" is one item per bird or glove, with the same label and its own box. That holds up to eight of a thing: four shirts are four items. Only when there are more than eight of it (a crowd, rows of windows, a shelf of books) is it one item with one box around all of them, so no label is ever written more than eight times.
- text written in the image: the label is the words the caption quotes it with, every word with its number like any other label, and the box encloses all of that text. A number or a line of text is one item, not one per character. Every piece of text the caption quotes or names (a title, a headline, a name, a date, a price, an address, a logo) gets an item, however small it is in the image.
- a label of more than eight words is written as its first and last word with ... between them: "49:Test ... 60:Lineup!".
- bbox_2d tightly encloses the whole visible thing.
- only things the caption names. Something in the image that the caption has no words for gets no item, and a label is never made of words that are not in the caption.
- leave out the place and the surroundings (room, street, landscape, sky, ground, weather), and words about style, quality, mood, lighting, time of day, and the image as a whole (photo, poster, painting).
- leave out anything that is not visible in the image."""

BOX_SCALE = 1000
# a box over this share of the image says nothing about where its words are
FULL_IMAGE_AREA = 0.9
# a box with both sides under this is about one image token or less: buttons, far-off eyes
MIN_BOX_SIDE = 30
# a line of text is long and thin: only a side under this makes a longer box too small
MIN_THIN_SIDE = 10
# the prompt's limit; a label with more boxes is a model stuck repeating it
MAX_LABEL_BOXES = 8

_NUMBER = r"\s*(-?\d+(?:\.\d+)?)\s*"
# a label, or a box: any list of four numbers, with or without its key
_EVENT_RE = re.compile(r'"label"\s*:\s*"((?:[^"\\]|\\.)*)"|\[' + ",".join([_NUMBER] * 4) + r"\]")
# a label word, with its position when the model wrote one
_LABEL_WORD_RE = re.compile(r"(?:(\d+):\s*)?(\S+)")
_ELLIPSIS_RE = re.compile(r"\.\.\.|\u2026")


def caption_from_file_text(text: str) -> str:
    """The caption inside a caption file's text: the text itself, or the "caption" of
    a grounded prompt (the caption files of before the boxes file)."""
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


def _label_range(label: str, plain_words: list, after: int = 0):
    """(first, last) of a label like '3:small 4:brown 5:dog', or None. The words say
    which caption words are meant and the numbers which occurrence of them: models
    write a number one off more often than they miscopy a word. after: where the label
    before this one starts, for a label with no numbers."""
    parts = [(int(number) if number else None, _plain(word)) for number, word in _LABEL_WORD_RE.findall(label)]
    if not parts:
        return None
    if _ELLIPSIS_RE.search(label):
        # a long label by its ends: '49:Test ... 54:Lineup!'
        numbered = [(number, word) for number, word in parts if number is not None]
        if len(numbered) < 2:
            return None
        (first, first_word), (last, last_word) = numbered[0], numbered[-1]
        if not first < last < len(plain_words) or (plain_words[first] != first_word and plain_words[last] != last_word):
            return None
        return first, last
    wanted = [word for _, word in parts]
    size = len(wanted)
    # where the label would start, by each of its numbers
    starts = sorted(number - index for index, (number, _) in enumerate(parts) if number is not None)
    found = [index for index in range(len(plain_words) - size + 1) if plain_words[index : index + size] == wanted]
    if found and starts:
        first = min(found, key=lambda index: abs(index - starts[len(starts) // 2]))
        return first, first + size - 1
    if found:
        # no number: the words when they are in the caption once, else their next
        # place in it (an answer goes through the caption in order)
        first = found[0] if len(found) == 1 else next((index for index in found if index >= after), None)
        return None if first is None else (first, first + size - 1)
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
    caption (with their boxes), boxes that are too small, boxes over the whole image,
    boxes of a range past its first MAX_LABEL_BOXES. Boxes are clamped to 0-1000 with their corners put in order; boxes of
    the same range are merged into one entry.
    """
    plain_words = [_plain(word) for word in caption.split()]
    events = [(match.group(1), match.groups()[1:]) for match in _EVENT_RE.finditer(text or "")]
    box_first = bool(events) and events[0][0] is None
    merged = {}
    span, waiting, after = None, [], 0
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
            span = _label_range(label, plain_words, after)
            boxes, waiting = waiting, []
        if span is None:
            continue
        after = span[0]
        kept = merged.setdefault(span, [])
        for numbers in boxes:
            x1, y1, x2, y2 = (min(max(round(float(value)), 0), BOX_SCALE) for value in numbers)
            box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            if _says_where(box) and box not in kept and len(kept) < MAX_LABEL_BOXES:
                kept.append(box)
    return [[[first, last], *boxes] for (first, last), boxes in merged.items() if boxes]


def _says_where(shape) -> bool:
    """False for a shape that is too small (both sides under MIN_BOX_SIDE, or one
    under MIN_THIN_SIDE) and for one over the whole image."""
    x1, y1, x2, y2 = shape_bounds(shape)
    if max(x2 - x1, y2 - y1) < MIN_BOX_SIDE or min(x2 - x1, y2 - y1) < MIN_THIN_SIDE:
        return False
    area = (x2 - x1) * (y2 - y1)
    if len(shape) > 4:
        xs, ys = shape[0::2], shape[1::2]
        area = abs(sum(xs[index] * ys[index - 1] - xs[index - 1] * ys[index] for index in range(len(xs)))) / 2
    return area < FULL_IMAGE_AREA * BOX_SCALE * BOX_SCALE


def parse_grounding_lines(text: str, word_count: int) -> list:
    """The answer of a model trained to ground in numbers only -> masks.

        first last x1 y1 x2 y2 [x1 y1 x2 y2 ...]      the boxes of a word range
        first last x1 y1,x2 y2,x3 y3[,x y ...]        one polygon of a word range

    A line with a comma is one polygon, any other line the boxes of its range. Left
    out: a line that is not a range of the caption's word_count words and a shape, a
    box whose corners are not in order, a shape past 1000, a shape that is too small,
    a shape over the whole image. The lines of one range are joined into one entry.
    """
    merged = {}
    for line in (text or "").splitlines():
        numbers = [int(number) for number in re.findall(r"\d+", line)]
        if len(numbers) < 6:
            continue
        first, last = numbers[:2]
        if "," in line:
            points = numbers[2 : 2 + (len(numbers) - 2) // 2 * 2]
            shapes = [points] if len(points) >= 6 and max(points) <= BOX_SCALE else []
        else:
            shapes = [numbers[start : start + 4] for start in range(2, len(numbers) - 3, 4)]
            shapes = [box for box in shapes if box[0] < box[2] <= BOX_SCALE and box[1] < box[3] <= BOX_SCALE]
        shapes = [shape for shape in shapes if _says_where(shape)]
        if first <= last < word_count:
            kept = merged.setdefault((first, last), [])
            kept.extend(shape for shape in shapes if shape not in kept)
    return [[[first, last], *shapes] for (first, last), shapes in merged.items() if shapes]


def format_grounding_caption(caption: str, masks: list) -> str:
    """A caption and its masks as one string: a grounded prompt."""
    return json.dumps({"caption": caption, "masks": masks}, ensure_ascii=False, separators=(",", ":"))


_LIST_RE = re.compile(r"\[([^\[\]]*)\]")
_LIST_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def is_shape(numbers) -> bool:
    """A box (four numbers) or a polygon (three or more points)."""
    return len(numbers) == 4 or (len(numbers) >= 6 and len(numbers) % 2 == 0)


def shape_bounds(shape) -> list:
    """[x1, y1, x2, y2] around a box or a polygon."""
    xs, ys = shape[0::2], shape[1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


def boxes_path(caption_path: str) -> str:
    """The boxes file of a caption file: image.txt -> image.boxes.txt"""
    stem, ext = os.path.splitext(caption_path)
    return f"{stem}.boxes{ext}"


def format_boxes(masks: list) -> str:
    """The content of a boxes file."""
    return "\n".join(", ".join("[" + ", ".join(f"{number:g}" for number in part) + "]" for part in mask) for mask in masks)


def parse_boxes(text: str) -> list:
    """The masks of a boxes file. It is read as number lists in the order written,
    whatever the line breaks and brackets around them: a list of two starts a word
    range, and every shape after it is that range's."""
    masks = []
    for match in _LIST_RE.finditer(text or ""):
        numbers = [float(number) for number in _LIST_NUMBER_RE.findall(match.group(1))]
        numbers = [int(number) if number.is_integer() else number for number in numbers]
        if len(numbers) == 2:
            masks.append([[int(numbers[0]), int(numbers[1])]])
        elif masks and is_shape(numbers):
            masks[-1].append(numbers)
    return [mask for mask in masks if len(mask) > 1]


def read_boxes(caption_path: str) -> list:
    """The masks of a caption file's boxes file; [] when there is none."""
    try:
        with open(boxes_path(caption_path), "r", encoding="utf-8") as f:
            return parse_boxes(f.read())
    except OSError:
        return []


def write_boxes(caption_path: str, masks: list):
    """Write a caption file's boxes file. With no masks it is written empty: it says
    the caption was looked at."""
    with open(boxes_path(caption_path), "w", encoding="utf-8") as f:
        f.write(format_boxes(masks))


def caption_with_boxes(caption: str, caption_path: str) -> str:
    """The caption, as a grounded prompt when its boxes file has masks."""
    masks = read_boxes(caption_path)
    return format_grounding_caption(caption_from_file_text(caption), masks) if masks else caption
