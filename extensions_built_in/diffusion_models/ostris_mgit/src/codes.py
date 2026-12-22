"""Which code cells are masked (training) or locked first (sampling): a Halton sequence over
(row, col, group), so the known cells are spread evenly over the image and over each position's
codes. by_group: group by group instead, for a tokenizer whose code groups are coarse to fine, so
every position's first code is known before any second code; inside a group the positions follow a
Halton sequence over (row, col). And the straight through digits the decoded-image loss reads."""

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


def _first_landing(points: torch.Tensor, sizes: Sequence[int], draw: dict, device) -> torch.Tensor:
    """points (d, count), sizes: the d axis lengths of a grid -> (prod(sizes),) per cell (row major)
    the index of the first point that lands on it, under a random shift (Cranley-Patterson), so the
    seed changes the order but not its spread."""
    count, n = points.shape[1], 1
    shifted = (points + torch.rand(len(sizes), 1, **draw).to(device)) % 1
    coords = (shifted * torch.tensor(sizes, dtype=torch.float64, device=device)[:, None]).long()
    cell = torch.zeros(count, dtype=torch.long, device=device)
    for axis, size in enumerate(sizes):
        cell, n = cell * size + coords[axis], n * size
    # a cell the sequence never reached goes last, in random order
    first = count + torch.rand(n, **draw).to(device)
    first.scatter_reduce_(0, cell, torch.arange(count, dtype=torch.float64, device=device), reduce="amin")
    return first


def halton_rank(h: int, w: int, groups: int, batch: int, generator: Optional[torch.Generator] = None, device=None, by_group: bool = False) -> torch.Tensor:
    """(B, n) rank per cell, cell = (y * w + x) * groups + g: when a Halton sequence in (row, col,
    group) first lands on it. Lower locks first. by_group: all of group 0 before any of group 1, and
    so on; inside a group the positions go in the order of a Halton sequence in (row, col), its own
    per group. device None = the CPU, with the generator's draws."""
    device = torch.device("cpu" if device is None else device)
    # the generator is a CPU one: its draws are made there
    draw = {"dtype": torch.float64, "generator": generator} if generator is not None or device.type == "cpu" else {"dtype": torch.float64, "device": device}
    if not by_group:
        points = _halton_points(8 * h * w * groups, device)
        return torch.stack([_first_landing(points, (h, w, groups), draw, device) for _ in range(batch)])
    positions = h * w
    points = _halton_points(8 * positions, device)[:2]
    order = torch.stack([_first_landing(points, (h, w), draw, device).argsort().argsort() for _ in range(batch * groups)])
    rank = order.view(batch, groups, positions) + positions * torch.arange(groups, device=device)[None, :, None]
    return rank.transpose(1, 2).reshape(batch, positions * groups)


def halton_mask(fraction: torch.Tensor, h: int, w: int, groups: int, device, by_group: bool = False) -> torch.Tensor:
    """fraction (B, 1) of each row to mask -> (B, n) bool: the cells the sampler locks first stay
    known, the rest are masked. At least one cell is masked per row."""
    n = h * w * groups
    position = halton_rank(h, w, groups, fraction.shape[0], device=device, by_group=by_group).argsort(1).argsort(1)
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
