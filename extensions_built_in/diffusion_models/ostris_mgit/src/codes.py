"""Which code cells are masked (training) or locked first (sampling): a Halton sequence over
(row, col, group), so the known cells are spread evenly over the image and over each position's
codes. And the straight through digits the decoded-image loss reads."""

from typing import Dict, Optional, Sequence

import torch


def _radical_inverse(index: torch.Tensor, base: int) -> torch.Tensor:
    index = index.clone()
    out = torch.zeros(index.shape, dtype=torch.float64, device=index.device)
    scale = 1.0
    while bool((index > 0).any()):
        scale /= base
        out += scale * (index % base).double()
        index //= base
    return out


_HALTON_POINTS: Dict[str, torch.Tensor] = {}  # per device, grown as needed: a shorter sequence is its start


def _halton_points(count: int, device) -> torch.Tensor:
    have = _HALTON_POINTS.get(str(device))
    if have is None or have.shape[1] < count:
        index = torch.arange(1, count + 1, device=device)
        have = _HALTON_POINTS[str(device)] = torch.stack([_radical_inverse(index, base) for base in (2, 3, 5)])
    return have[:, :count]  # (3, count)


def halton_rank(h: int, w: int, groups: int, batch: int, generator: Optional[torch.Generator] = None, device=None) -> torch.Tensor:
    """(B, n) rank per cell, cell = (y * w + x) * groups + g: when a Halton sequence in (row, col,
    group) first lands on it, under a random shift per row (Cranley-Patterson), so the seed changes
    the order but not its spread. Lower locks first. device None = the CPU, with the generator's draws."""
    device = torch.device("cpu" if device is None else device)
    n = h * w * groups
    count = 8 * n
    points = _halton_points(count, device)
    sizes = torch.tensor([h, w, groups], dtype=torch.float64, device=device)[:, None]
    # the generator is a CPU one: its draws are made there
    draw = {"dtype": torch.float64, "generator": generator} if generator is not None or device.type == "cpu" else {"dtype": torch.float64, "device": device}
    ranks = []
    for _ in range(batch):
        shifted = (points + torch.rand(3, 1, **draw).to(device)) % 1
        y, x, g = (shifted * sizes).long().unbind(0)
        cell = (y * w + x) * groups + g
        # a cell the sequence never reached goes last, in random order
        first = count + torch.rand(n, **draw).to(device)
        first.scatter_reduce_(0, cell, torch.arange(count, dtype=torch.float64, device=device), reduce="amin")
        ranks.append(first)
    return torch.stack(ranks)


def halton_mask(fraction: torch.Tensor, h: int, w: int, groups: int, device) -> torch.Tensor:
    """fraction (B, 1) of each row to mask -> (B, n) bool: the cells the sampler locks first stay
    known, the rest are masked. At least one cell is masked per row."""
    n = h * w * groups
    position = halton_rank(h, w, groups, fraction.shape[0], device=device).argsort(1).argsort(1)
    return position >= n - (fraction * n).round().clamp(1, n)


def straight_through_digits(logits: torch.Tensor, levels: Sequence[int]) -> torch.Tensor:
    """logits (n, codebook) -> (n, sum(levels)): per digit a weight for each of its counts, the
    digits side by side in order. In value the one-hot digits of the best code; its gradient is
    the gradient of each digit's distribution under softmax(logits)."""
    probs = torch.softmax(logits, dim=-1).view(-1, *reversed(levels))  # the first digit is the last dim
    dims = range(1, len(levels) + 1)
    soft = torch.cat([probs.sum(dim=[dim for dim in dims if dim != len(levels) - digit]) for digit in range(len(levels))], dim=-1)
    best = logits.argmax(-1)
    picks, place, start = [], 1, 0
    for count in levels:
        picks.append(best // place % count + start)
        place *= count
        start += count
    hard = torch.zeros_like(soft).scatter_(1, torch.stack(picks, 1), 1.0)
    return hard + (soft - soft.detach())
