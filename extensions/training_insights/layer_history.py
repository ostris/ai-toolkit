"""Per-tensor weight norms across the whole run, for the Insights tab's
"Layer Weight History" panel.

param_tracker.py measures the trainable vector as one object: a snapshot of a
sampled 32k-coordinate subspace per step, PCA'd into a path. That answers "is
this run moving" but not "which layer is moving", and when a run goes burnt the
telling picture is usually a single curve -- one factor whose norm ran away
while every other one sat flat. This records the L2 norm, the mean and the
abs-max of every trainable tensor so that question has an answer without
loading a single checkpoint off disk.

Cheap by construction: three reductions per tensor on the device the weights
already live on, with no copies -- mean is asked for in fp32 accumulation
rather than by upcasting, and abs-max comes from max(x) and -min(x) instead of
materialising |x|. On a LoRA that is microseconds. On a full finetune it is a
read of every trainable byte, so the cadence is deliberately coarser than the
trajectory's and `layer_history_max_tensors` can cap the list.

On disk at <save_root>/insights/layer_history.json:
  {"steps": [...], "tensor_names": [...],
   "history": {name: [{"step", "l2", "mean", "max"}, ...]}}
Identical to what ui_scripts/compute_layer_history.py writes for a finished
job, so the UI cannot tell a live run from a backfilled one. The file is
rewritten atomically on each record: a few hundred steps of a few thousand
tensors is a couple of megabytes, and one write per `layer_history_every` steps
is nothing beside saving a checkpoint next to it.
"""
import json
import math
import os
from typing import List, Optional, Tuple

import torch


def _named_trainable(trainer) -> List[Tuple[str, torch.nn.Parameter]]:
    """(name, parameter) for every trainable tensor.

    trainer.sd is the BaseModel, whose named_parameters is overridden to walk
    the vae / text encoders / unet with checkpoint-style keys -- the same
    labelling the rest of the toolkit uses. The adapter is walked too because
    some adapters are registered outside the model, and it is the only thing
    there is to name on a LoRA-only run. Identity-deduped, since a LoRA lives
    under both views.
    """
    out: List[Tuple[str, torch.nn.Parameter]] = []
    seen = set()
    for source in (getattr(trainer, 'sd', None), getattr(trainer, 'network', None)):
        if source is None:
            continue
        try:
            items = source.named_parameters()
        except Exception:
            continue
        pairs = items.items() if isinstance(items, dict) else items
        for name, param in pairs:
            if param is None or not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            out.append((name, param))
    return out


def _num(value: float) -> Optional[float]:
    """JSON has no NaN/Infinity, and one non-finite weight would make the whole
    file unparseable in the browser. Nulls are allowed and skipped."""
    f = float(value)
    return f if math.isfinite(f) else None


@torch.no_grad()
def _measure(param: torch.nn.Parameter, step: int) -> Optional[dict]:
    d = param.detach()
    if d.numel() == 0:
        return None
    # abs-max from the two extremes rather than abs().max(): no temporary the
    # size of the weight. A burnt tensor reads as nulls here, which the UI skips
    # -- the point of the panel is the neighbours that stayed finite.
    abs_max = torch.maximum(d.max().float(), -d.min().float())
    return {
        'step': int(step),
        'l2': _num(torch.linalg.vector_norm(d, dtype=torch.float32)),
        'mean': _num(d.mean(dtype=torch.float32)),
        'max': _num(abs_max),
    }


class LayerHistory:
    def __init__(self, trainer, insights_dir: str, every: int = 100, max_tensors: int = 0):
        self.path = os.path.join(insights_dir, 'layer_history.json')
        os.makedirs(insights_dir, exist_ok=True)
        self.every = max(1, int(every))
        named = _named_trainable(trainer)
        if max_tensors and max_tensors > 0:
            named = named[: int(max_tensors)]
        if not named:
            raise ValueError('no named trainable parameters to record')
        self.named = named
        self.names = [n for n, _ in named]
        self.signature = f"{len(named)}:{sum(int(p.numel()) for _, p in named)}"
        self.steps: List[int] = []
        self.history: dict = {}
        self._last: Optional[int] = None
        self._restore(trainer.step_num)

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------

    def _restore(self, start_step: int) -> None:
        """Continue a previous run's file, dropping rows past the step we
        resumed from (the same rule ParamTracker and UILogger use). A different
        parameter set -- different adapter, different rank -- starts a new file
        rather than drawing two runs on one axis."""
        try:
            with open(self.path) as f:
                old = json.load(f)
        except Exception:
            return
        if old.get('signature') != self.signature:
            return
        history = old.get('history') or {}
        steps = [s for s in (old.get('steps') or []) if isinstance(s, int) and s <= start_step]
        if not steps:
            return
        self.steps = steps
        kept = set(steps)
        self.history = {
            name: [r for r in (history.get(name) or []) if isinstance(r, dict) and r.get('step') in kept]
            for name in self.names
        }
        self._last = steps[-1]

    def _write(self) -> None:
        tmp = self.path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(
                {
                    'signature': self.signature,
                    'steps': self.steps,
                    'tensor_names': self.names,
                    'history': self.history,
                },
                f,
            )
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------

    def due(self, step: int) -> bool:
        return self._last is None or step - self._last >= self.every

    def record(self, step: int) -> bool:
        """One row for every tracked tensor. Returns False if nothing was
        measurable, in which case no step is consumed and the next one tries
        again."""
        row = {name: _measure(p, step) for name, p in self.named}
        # nothing finite anywhere: weights are unreadable, do not spend a step on
        # a row of nulls -- the next update step tries again
        if not any(
            r is not None and any(r[k] is not None for k in ('l2', 'mean', 'max'))
            for r in row.values()
        ):
            return False
        self._last = step
        self.steps.append(int(step))
        for name in self.names:
            self.history.setdefault(name, []).append(row[name])
        self._write()
        return True
