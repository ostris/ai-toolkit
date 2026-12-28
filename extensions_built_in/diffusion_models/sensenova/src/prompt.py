"""Prompt templates, tokenization and reference images (non-think mode).

Conditional: the vendor's generation system prompt + user text, assistant
turn prefilled with an empty think block and ``<img>``. Unconditional (empty
prompt): no system prompt, empty user turn; with references it becomes the
vendor's text-unconditional form, the references alone in the user turn.
References are inserted at the start of the user turn (``Image-k:`` labels
when there are several) and resized like the vendor's ``load_image_native``.
"""

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

IMAGE_CONTEXT_ID = 151669
IMAGE_START_ID = 151670
IMAGE_END_ID = 151671
IM_START_ID = 151644
IM_END_ID = 151645
USER_ID = 872
ASSISTANT_ID = 77091
NEWLINE_ID = 198
IMAGE_LABEL_ID = 1906  # "Image"
HYPHEN_ID = 12
DIGIT_ZERO_ID = 15
COLON_ID = 25

TOKEN_PX = 32
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SYSTEM_MESSAGE = (
    "You are an image generation and editing assistant that accurately understands and executes "
    "user intent.\n\nYou support two modes:\n\n1. Think Mode:\nIf the task requires reasoning, you "
    "MUST start with a <think></think> block. Put all reasoning inside the block using plain text. "
    "DO NOT include any image tags. Keep it reasonable and directly useful for producing the final "
    "image.\n\n2. Non-Think Mode:\nIf no reasoning is needed, directly produce the final image.\n\n"
    "Task Types:\n\nA. Text-to-Image Generation:\n"
    "- Generate a high-quality image based on the user's description.\n"
    "- Ensure visual clarity, semantic consistency, and completeness.\n"
    "- DO NOT introduce elements that contradict or override the user's intent.\n\n"
    "B. Image Editing:\n"
    "- Use the provided image(s) as input or reference for modification or transformation.\n"
    "- The result can be an edited image or a new image based on the reference(s).\n"
    "- Preserve all unspecified attributes unless explicitly changed.\n\n"
    "General Rules:\n"
    "- For any visible text in the image, follow the language specified for the rendered text in "
    "the user's description, not the language of the prompt. If no language is specified, use the "
    "user's input language."
)

UNCONDITIONAL_IDS = [IM_START_ID, USER_ID, NEWLINE_ID, IM_END_ID, NEWLINE_ID, IM_START_ID, ASSISTANT_ID, NEWLINE_ID, IMAGE_START_ID]


def tokenize_prompt(tokenizer, text: str) -> torch.Tensor:
    """Template ids (L,) for one prompt. The user text cannot inject protocol
    tokens: it is encoded with special tokens split."""
    if not text:
        return torch.tensor(UNCONDITIONAL_IDS, dtype=torch.long)
    parts = (
        (f"<|im_start|>system\n{SYSTEM_MESSAGE}<|im_end|>\n<|im_start|>user", False),
        ("\n" + text, True),
        ("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<img>", False),
    )
    ids = []
    for part, split in parts:
        ids += tokenizer.encode(part, add_special_tokens=False, split_special_tokens=split)
    return torch.tensor(ids, dtype=torch.long)


# ---------------------------------------------------------------------------
# references
# ---------------------------------------------------------------------------


def smart_resize(height, width, factor=TOKEN_PX, min_pixels=512 * 512, max_pixels=2048 * 2048):
    """Qwen2.5-VL's smart_resize (vendor utils)."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def reference_size(height: int, width: int, count: int) -> Tuple[int, int]:
    return smart_resize(
        height, width, max_pixels=min(2048 * 2048, (4096 * 4096) // max(1, count))
    )


def prepare_references(images: Sequence[torch.Tensor]) -> List[torch.Tensor]:
    """[0, 1] (3, H, W) or (1, 3, H, W) -> resized, ImageNet-normalized
    (1, 3, h, w) float32 with h, w multiples of 32."""
    out = []
    for image in images:
        if image.dim() == 3:
            image = image[None]
        image = image[:, :3].float()
        h, w = reference_size(image.shape[-2], image.shape[-1], len(images))
        if (h, w) != tuple(image.shape[-2:]):
            image = F.interpolate(
                image, size=(h, w), mode="bicubic", antialias=True, align_corners=False
            ).clamp(0, 1)
        mean = image.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = image.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
        out.append((image - mean) / std)
    return out


# ---------------------------------------------------------------------------
# prefix layout
# ---------------------------------------------------------------------------


def _image_block(grid):
    return [IMAGE_START_ID] + [IMAGE_CONTEXT_ID] * (grid[0] * grid[1]) + [IMAGE_END_ID]


def _label(index):
    digits = [DIGIT_ZERO_ID + int(d) for d in str(index + 1)]
    return [IMAGE_LABEL_ID, HYPHEN_ID, *digits, COLON_ID]


def insert_references(ids: List[int], grids: List[Tuple[int, int]]) -> List[int]:
    if not grids:
        return ids
    if ids == UNCONDITIONAL_IDS:
        # text-unconditional: the references alone in the user turn
        blocks = [t for g in grids for t in _image_block(g)]
        return [IM_START_ID, USER_ID, NEWLINE_ID, *blocks, *UNCONDITIONAL_IDS[3:]]
    starts = [i for i, t in enumerate(ids) if t == IM_START_ID]
    at = starts[1] + 3 if len(starts) > 1 else len(ids)  # after "<|im_start|>user\n"
    inserted = []
    for i, grid in enumerate(grids):
        if len(grids) > 1:
            inserted += _label(i)
        inserted += _image_block(grid) + [NEWLINE_ID]
    return ids[:at] + inserted + ids[at:]


def prefix_layout(ids: torch.Tensor, references: List[torch.Tensor]):
    """-> (ids (L,), indexes (3, L), mask (L, L) float or None, slots (L,) bool).

    t advances per text token and once per reference (its tokens share one t,
    attend bidirectionally and carry h / w); everything else is causal."""
    grids = [(r.shape[-2] // TOKEN_PX, r.shape[-1] // TOKEN_PX) for r in references]
    values = insert_references(ids.tolist(), grids)
    ids = torch.tensor(values, dtype=torch.long)
    n = ids.shape[0]
    if not grids:
        t = torch.arange(n)
        zeros = torch.zeros_like(t)
        return ids, torch.stack((t, zeros, zeros)), None, None

    pos = torch.arange(n)
    starts = torch.where(ids == IMAGE_START_ID, pos, -1).cummax(0).values
    ends = torch.where(ids == IMAGE_END_ID, pos, -1).cummax(0).values
    slots = (ids == IMAGE_CONTEXT_ID) & (starts > ends)
    after_start = torch.cat((torch.zeros(1, dtype=torch.long), (ids == IMAGE_START_ID).long()))[:-1]
    t = (after_start + (~slots).long()).cumsum(0) - 1
    h = torch.zeros_like(t)
    w = torch.zeros_like(t)
    h[slots] = torch.cat([torch.arange(gh * gw) // gw for gh, gw in grids])
    w[slots] = torch.cat([torch.arange(gh * gw) % gw for gh, gw in grids])
    if int(slots.sum()) != sum(gh * gw for gh, gw in grids):
        raise ValueError("SenseNova prefix image slots do not match the references")
    allowed = (t[:, None] == t[None, :]) | (pos[None, :] <= pos[:, None])
    mask = torch.zeros(n, n).masked_fill_(~allowed, float("-inf"))
    return ids, torch.stack((t, h, w)), mask, slots
