"""Muse Glimmer 1.5 prompt text and image / video preprocessing, after the chat template and
transformers' muse_glimmer processors (Apache 2.0) with the 1.5 video changes."""

import itertools
import math
from typing import List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

PATCH = 14
MERGE = 2
MAX_IMAGE_TOKENS = 4096
MAX_FRAME_TOKENS = 256
MAX_VIDEO_FRAMES = 600
# frames per second the model was trained to see
MODEL_FPS = 2.0


# ------------------------------------------------------------------ prompt


def escape(text: str) -> str:
    """Caller text cannot spell a control token."""
    return text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")


def prompt_parts(system_prompt=None, thinking: bool = False) -> Tuple[str, str]:
    """(text before the media, text after the instruction). The template's optional date
    line is left out: a prompt must not change between training and captioning."""
    parts = [
        "You are an open source large language model trained by Meta Superintelligence Labs",
        "Knowledge cutoff: 2026-02-28.",
    ]
    if system_prompt:
        parts.append(escape(system_prompt))
    # low / medium of the template's effort levels
    parts.append(f"Reasoning strength: {32 if thinking else 8}.")
    parts.append(
        "Use the appropriate recipient for each message:\n\n"
        '- "self": private reasoning and tool planning.\n'
        '- "commentary": user-visible intermediate updates while the assistant will continue working, '
        "including messages sent to the user before or between tool calls.\n"
        '- "user": messages that end the assistant turn, such as a completed response or clarification question '
        "that waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
        '\n# Valid recipients: "self", "commentary", "user".'
    )
    before = "<|begin_of_text|><|start|>system<|message|>" + "\n\n".join(parts) + "<|eot|><|start|>user<|message|>"
    # addressing the user directly skips the private reasoning message
    after = "<|eot|><|start|>assistant" + ("" if thinking else " to=user<|message|>")
    return before, after


def answer_text(text: str) -> str:
    """The message to the user out of raw generated text (special tokens kept)."""
    header, sep, body = text.rpartition("<|message|>")
    if sep and header.endswith("to=self"):
        return ""  # ran out of tokens while still reasoning
    for end in ("<|eot|>", "<|eom|>", "<|end_of_text|>"):
        body = body.split(end)[0]
    return body.strip()


def image_span(grid: Sequence[int]) -> str:
    _, h, w = grid
    return "<|image_start|>" + "<|patch|>" * (h * w // MERGE**2) + "<|image_end|>"


def video_span(grid: Sequence[int], timestamps: Sequence[float], pool: int) -> str:
    t, h, w = grid
    per_group = "<|video|>" * (h * w // (MERGE * pool) ** 2)
    groups = [f"Time: {ts:.1f}s{per_group}" for ts in timestamps[:t]]
    return "<|vid_start|>" + "<|vid_frame_separator|>".join(groups) + "<|vid_end|>"


# ------------------------------------------------------------------ pixels


def fit_size(height: int, width: int, factor: int, max_tokens: int) -> Tuple[int, int]:
    """(height, width) in whole factor x factor tiles, closest to the aspect ratio with at
    most max_tokens tiles."""
    ideal_h, ideal_w = height / factor, width / factor
    if ideal_h * ideal_w > max_tokens:
        ratio = ideal_w / ideal_h
        ideal_h = (max_tokens / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    tiles = [
        (h, w)
        for h, w in itertools.product({math.floor(ideal_h), math.ceil(ideal_h)}, {math.floor(ideal_w), math.ceil(ideal_w)})
        if h >= 1 and w >= 1 and h * w <= max_tokens
    ]
    if not tiles:
        tiles = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    h, w = min(tiles, key=lambda t: abs(t[0] / t[1] - height / width))
    return h * factor, w * factor


def _resize(img: Image.Image, size: Tuple[int, int]) -> np.ndarray:
    if (img.height, img.width) != size:
        img = img.resize((size[1], size[0]), Image.LANCZOS)
    return np.asarray(img)


def _patches(frames: np.ndarray) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
    """uint8 [2 * t, H, W, 3] -> patches [t * h * w, 2 * 3 * 14 * 14] in [-1, 1], grid."""
    x = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    t, h, w = x.shape[0] // 2, x.shape[2] // PATCH, x.shape[3] // PATCH
    x = x.reshape(t, 2, 3, h, PATCH, w, PATCH).permute(0, 3, 5, 1, 2, 4, 6)
    return x.reshape(t * h * w, -1), (t, h, w)


def image_patches(img: Image.Image, max_tokens: int):
    """A still image is a pair of equal frames."""
    size = fit_size(img.height, img.width, PATCH * MERGE, min(max_tokens, MAX_IMAGE_TOKENS))
    return _patches(np.stack([_resize(img.convert("RGB"), size)] * 2))


def open_image(path: str, max_tokens: int) -> Image.Image:
    """The image in RGB; a much larger JPEG is decoded at a reduced scale."""
    img = Image.open(path)
    height, width = fit_size(img.height, img.width, PATCH * MERGE, min(max_tokens, MAX_IMAGE_TOKENS))
    if img.width * img.height > 4 * width * height:
        # at least twice the target size, so the resize that follows still sets the quality
        img.draft("RGB", (2 * width, 2 * height))
    return img.convert("RGB")


def sample_frames(total: int, source_fps: float, fps: float) -> List[int]:
    """Evenly spread frame indices at about fps, an even count of at least two."""
    n = min(max(2, int(total * fps / source_fps)), MAX_VIDEO_FRAMES, total)
    n = max(2, n // 2 * 2)
    return torch.linspace(0, total - 1, n, dtype=torch.float64).long().tolist()


def video_patches(frames: np.ndarray, times: Sequence[float], max_tokens: int, pool: int):
    """uint8 [F, H, W, 3] with each frame's time in seconds -> (patches, grid, the time of
    each frame pair)."""
    size = fit_size(frames.shape[1], frames.shape[2], PATCH * MERGE * pool, min(max_tokens, MAX_FRAME_TOKENS))
    out = np.stack([_resize(Image.fromarray(f), size) for f in frames])
    times = list(times)
    if len(out) % 2:
        out = np.concatenate([out, out[-1:]])
        times.append(times[-1])
    patches, grid = _patches(out)
    return patches, grid, times[::2]
