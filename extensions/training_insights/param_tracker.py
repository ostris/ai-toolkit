"""
Cheap, always-on health signals for the trainable parameters, plus a
low-dimensional record of the path the weights take through parameter space.

Everything here works on a fixed random subset of the trainable coordinates
(`sample_dim` of them, spread across tensors proportionally to their size)
rather than on the full parameter vector. Distances and cosines over a random
coordinate subset are unbiased estimates of the full-vector ones, and it keeps
both the per-step cost and the on-disk trajectory tiny (64 KB per snapshot at
the default 32768 coordinates in fp16), regardless of whether this is a small
LoRA or a full finetune.

On-disk layout under <save_root>/insights/:
  trajectory.f16        raw rows, one snapshot of the sampled coordinates each
  trajectory_index.json steps / window losses for each row + the signature the
                        coordinate subset was drawn for (reset if it changes)
  trajectory.json       PCA projection of every row, what the UI draws
"""
import json
import math
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch


def _trainable_params(params) -> List[torch.nn.Parameter]:
    out = []
    for item in params:
        if isinstance(item, dict):
            out.extend(p for p in item['params'] if p.requires_grad)
        elif isinstance(item, torch.Tensor) and item.requires_grad:
            out.append(item)
    return out


def _write_json(path: str, data) -> None:
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(data, f)
    os.replace(tmp, path)


class ParamTracker:
    def __init__(
        self,
        params,
        insights_dir: str,
        start_step: int,
        sample_dim: int = 32768,
        every: int = 10,
        anchors: int = 48,
        project_every: int = 25,
        seed: int = 1234,
    ):
        self.params = _trainable_params(params)
        self.insights_dir = insights_dir
        self.every = max(1, int(every))
        self.anchors = max(3, int(anchors))
        self.project_every = max(1, int(project_every))
        os.makedirs(insights_dir, exist_ok=True)

        self.total_numel = sum(p.numel() for p in self.params)
        # distribute the sampled coordinates proportionally to tensor size,
        # at least one per tensor so small tensors (norms, biases) are seen too
        self.indices: List[torch.Tensor] = []
        gen = torch.Generator().manual_seed(seed)
        budget = min(int(sample_dim), self.total_numel)
        for p in self.params:
            n = p.numel()
            k = min(n, max(1, round(budget * n / max(1, self.total_numel))))
            self.indices.append(torch.randint(0, n, (k,), generator=gen))
        self.dim = sum(int(i.numel()) for i in self.indices)
        self._idx_on_device = {}
        self.signature = f"{len(self.params)}:{self.total_numel}:{self.dim}:{seed}"
        # sampled-norm -> full-norm scale estimate
        self.scale = math.sqrt(self.total_numel / max(1, self.dim))

        self.rows_path = os.path.join(insights_dir, 'trajectory.f16')
        self.index_path = os.path.join(insights_dir, 'trajectory_index.json')
        self.projection_path = os.path.join(insights_dir, 'trajectory.json')

        self.steps: List[int] = []
        self.window_losses: List[Optional[float]] = []
        # one entry per resume of this job: where, how far the weights jumped
        # on load, and whether the optimizer state came back with them
        self.resumes: List[dict] = []
        self._pending_resume: Optional[int] = None
        self.first: Optional[np.ndarray] = None
        self.prev: Optional[np.ndarray] = None
        self.prev_delta: Optional[np.ndarray] = None
        self.path_length = 0.0
        self._restore(start_step)

        self.last_measured_step: Optional[int] = None
        self._before: Optional[torch.Tensor] = None
        self._loss_window: List[float] = []
        self._grad_norms: List[float] = []
        self._nonfinite_grads = 0
        self._snapshots_since_projection = 0

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------

    def _restore(self, start_step: int) -> None:
        """Reload the trajectory from a previous run of this job, dropping any
        rows past the step we are resuming from (same rule UILogger uses)."""
        if not (os.path.exists(self.index_path) and os.path.exists(self.rows_path)):
            self._reset_files()
            return
        try:
            with open(self.index_path) as f:
                index = json.load(f)
        except Exception:
            self._reset_files()
            return
        if index.get('signature') != self.signature:
            # different trainable set (network changed, etc.) -> unrelated space
            self._reset_files()
            return

        steps = index.get('steps', [])
        losses = index.get('window_losses', [None] * len(steps))
        n_on_disk = os.path.getsize(self.rows_path) // (2 * self.dim)
        keep = 0
        while keep < min(len(steps), n_on_disk) and steps[keep] <= start_step:
            keep += 1
        self.steps = steps[:keep]
        self.window_losses = losses[:keep]
        self.resumes = [r for r in index.get('resumes', []) if r['step'] <= start_step]
        # a restart from step 0 is a fresh run over an old folder, not a resume
        if keep and start_step > 0:
            self._pending_resume = int(start_step)
        with open(self.rows_path, 'r+b') as f:
            f.truncate(keep * 2 * self.dim)

        # stream the rows once to recover path length and the last two points,
        # without holding the whole trajectory in memory
        if keep:
            rows = np.memmap(self.rows_path, dtype=np.float16, mode='r', shape=(keep, self.dim))
            self.first = rows[0].astype(np.float32)
            prev = self.first
            prev_delta = None
            for i in range(1, keep):
                cur = rows[i].astype(np.float32)
                delta = cur - prev
                self.path_length += float(np.linalg.norm(delta))
                prev_delta = delta
                prev = cur
            self.prev = prev
            self.prev_delta = prev_delta
            del rows
        self._write_index()

    def _reset_files(self) -> None:
        open(self.rows_path, 'wb').close()
        self.steps, self.window_losses = [], []
        self._write_index()

    def _write_index(self) -> None:
        _write_json(self.index_path, {
            'signature': self.signature,
            'sample_dim': self.dim,
            'total_params': self.total_numel,
            'steps': self.steps,
            'window_losses': self.window_losses,
            'resumes': self.resumes,
        })

    # ------------------------------------------------------------------
    # measurement
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _gather(self) -> torch.Tensor:
        # pick the values on each param's own device and copy each device's
        # batch over once: thousands of tensors would otherwise mean thousands
        # of tiny device->host copies (each a sync) per measurement
        by_device: Dict[torch.device, list] = {}
        for i, (p, idx) in enumerate(zip(self.params, self.indices)):
            key = (id(p), p.device)
            dev_idx = self._idx_on_device.get(key)
            if dev_idx is None:
                dev_idx = idx.to(p.device)
                self._idx_on_device[key] = dev_idx
            by_device.setdefault(p.device, []).append((i, p.detach().reshape(-1)[dev_idx].float()))
        parts: List[Optional[torch.Tensor]] = [None] * len(self.params)
        for items in by_device.values():
            flat = torch.cat([t for _, t in items]).cpu()
            for (i, _), chunk in zip(items, flat.split([t.numel() for _, t in items])):
                parts[i] = chunk
        return torch.cat(parts)

    @torch.no_grad()
    def _weight_norm(self) -> float:
        # fp32 accumulation without an fp32 copy of each weight, one sync per device
        total = 0.0
        by_device: Dict[torch.device, list] = {}
        for p in self.params:
            by_device.setdefault(p.device, []).append(
                torch.linalg.vector_norm(p.detach(), dtype=torch.float32)
            )
        for norms in by_device.values():
            total += float(torch.stack(norms).square().sum())
        return math.sqrt(total)

    def note_resume(self, optimizer_restored: bool) -> dict:
        """Called once before the first step of a resumed run. Compares the
        weights that were just loaded with the last snapshot of the previous run
        (normally the checkpoint step itself). A jump much larger than a normal
        snapshot-to-snapshot step means training resumed from different weights
        than it left off with, e.g. EMA weights, which is what gets saved when
        EMA is on."""
        if self._pending_resume is None or self.prev is None:
            return {}
        step, self._pending_resume = self._pending_resume, None
        jump = float(np.linalg.norm(self._gather().numpy() - self.prev)) * self.scale
        typical = self.path_length * self.scale / max(1, len(self.steps) - 1)
        self.resumes.append({
            'step': step,
            'from_step': self.steps[-1],
            'jump': jump,
            'typical_step': typical,
            'optimizer_restored': bool(optimizer_restored),
        })
        self._write_index()
        logs = {'insights/resume_jump': jump}
        if typical > 0:
            logs['insights/resume_jump_ratio'] = jump / typical
        return logs

    def is_due(self, step: int) -> bool:
        return self.last_measured_step is None or step - self.last_measured_step >= self.every

    def record_grad_norm(self, value: float) -> None:
        if not math.isfinite(value):
            self._nonfinite_grads += 1
        else:
            self._grad_norms.append(value)

    def before_step(self, step: int, will_update: bool) -> None:
        self._before = self._gather() if will_update and self.is_due(step) else None

    def after_step(self, step: int, loss: Optional[float], max_grad_norm: Optional[float]) -> dict:
        """Returns metrics to log for this step (empty most steps)."""
        if loss is not None and math.isfinite(loss):
            self._loss_window.append(loss)
        if self._before is None:
            return {}

        after = self._gather()
        before, self._before = self._before, None
        self.last_measured_step = step
        logs = {}

        w_norm = float(after.norm())
        step_delta = float((after - before).norm())
        if w_norm > 0:
            # ~1e-3 is the classic healthy value for Adam-style optimizers;
            # an order of magnitude above that and things usually blow up
            logs['insights/update_ratio'] = step_delta / w_norm
        logs['insights/weight_norm'] = self._weight_norm()

        if self._grad_norms:
            logs['insights/grad_norm'] = float(np.mean(self._grad_norms))
            logs['insights/grad_norm_max'] = float(np.max(self._grad_norms))
            if max_grad_norm:
                logs['insights/grad_clip_fraction'] = float(
                    np.mean([g > max_grad_norm for g in self._grad_norms])
                )
        logs['insights/nonfinite_grad_steps'] = float(self._nonfinite_grads)
        self._grad_norms = []
        self._nonfinite_grads = 0

        cur = after.numpy()
        if self.first is None:
            self.first = cur.copy()
        if self.prev is not None:
            delta = cur - self.prev
            self.path_length += float(np.linalg.norm(delta))
            if self.prev_delta is not None:
                denom = float(np.linalg.norm(delta) * np.linalg.norm(self.prev_delta))
                if denom > 0:
                    # >0 keeps heading the same way, ~0 random walk,
                    # <0 bouncing back and forth across a valley
                    logs['insights/direction_consistency'] = float(np.dot(delta, self.prev_delta)) / denom
            self.prev_delta = delta
        displacement = float(np.linalg.norm(cur - self.first))
        logs['insights/distance_from_start'] = displacement * self.scale
        if self.path_length > 0:
            logs['insights/path_efficiency'] = displacement / self.path_length
        self.prev = cur

        window_loss = float(np.mean(self._loss_window)) if self._loss_window else None
        self._loss_window = []
        with open(self.rows_path, 'ab') as f:
            f.write(cur.astype(np.float16).tobytes())
        self.steps.append(int(step))
        self.window_losses.append(window_loss)
        self._write_index()

        self._snapshots_since_projection += 1
        if self._snapshots_since_projection >= self.project_every:
            self.project()
        return logs

    # ------------------------------------------------------------------
    # projection
    # ------------------------------------------------------------------

    def project(self) -> None:
        """PCA of the trajectory. The axes are fitted on a handful of evenly
        spaced snapshots (always including the first and latest) so the cost
        stays flat as the run grows; every snapshot is then projected onto
        them in chunks straight from the memmap."""
        self._snapshots_since_projection = 0
        n = len(self.steps)
        if n < 3:
            return
        try:
            rows = np.memmap(self.rows_path, dtype=np.float16, mode='r', shape=(n, self.dim))
            anchor_idx = np.unique(np.linspace(0, n - 1, min(n, self.anchors)).round().astype(int))
            anchors = rows[anchor_idx].astype(np.float32)
            mean = anchors.mean(axis=0)
            _, s, vt = np.linalg.svd(anchors - mean, full_matrices=False)
            k = min(3, vt.shape[0])
            comps = vt[:k]
            # pin each axis' sign so the picture doesn't mirror between updates:
            # PC1 points from start to now, the others toward the start
            direction = anchors[-1] - anchors[0]
            for i in range(k):
                ref = direction if i == 0 else anchors[0] - mean
                if float(np.dot(comps[i], ref)) < 0:
                    comps[i] = -comps[i]

            coords = np.empty((n, k), dtype=np.float32)
            for start in range(0, n, 256):
                chunk = rows[start:start + 256].astype(np.float32)
                coords[start:start + 256] = (chunk - mean) @ comps.T
            del rows

            var = s ** 2
            explained = (var[:k] / var.sum()).tolist() if var.sum() > 0 else [0.0] * k
            _write_json(self.projection_path, {
                'updated_at': time.time(),
                'steps': self.steps,
                'window_losses': self.window_losses,
                'resumes': self.resumes,
                # back to the full-parameter scale so distances read in real units
                'coords': (coords * self.scale).round(6).tolist(),
                'explained_variance': explained,
                'anchor_steps': [self.steps[i] for i in anchor_idx],
                'sample_dim': self.dim,
                'total_params': self.total_numel,
                'path_length': self.path_length * self.scale,
                'displacement': float(np.linalg.norm(self.prev - self.first)) * self.scale
                if self.prev is not None and self.first is not None else 0.0,
            })
        except Exception as e:
            print(f"[training_insights] trajectory projection failed: {e}")
