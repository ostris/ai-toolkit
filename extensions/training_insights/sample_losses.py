"""
Signals from the per-sample losses and their timesteps (wrapped out of
SDTrainer._log_per_file_loss, see patches.py).

  loss_noise/<band>    mean raw loss per noise band over the logging window.
                       The classic diffusion overfitting signature is the
                       low-noise (detail) bands still falling while the
                       high-noise (composition) bands stall or rise.
  file_loss_spread     coefficient of variation of the per-file
                       noise-adjusted loss. Rising = the model is treating
                       some images very differently from the rest.
  memorized_fraction   share of files whose noise-adjusted loss is under half
                       the median: images the model reproduces far more easily
                       than the rest, i.e. likely memorised.

"Noise-adjusted" = loss / the run's running mean loss at that timestep, since
raw diffusion loss depends mostly on which timestep a sample drew. The running
means are the shared toolkit.util.noise_normalizer ones, so these numbers match
live_learning_monitor's per-file table exactly.
"""
from typing import Dict, List, Optional

import numpy as np

from toolkit.util.noise_normalizer import NoiseNormalizer

BANDS = 5  # over timesteps 0..1000, 0 = least noise
MIN_SEEN = 3  # per-file EMA is trusted after this many samples of the file


def band_label(i: int) -> str:
    lo, hi = i * 100 // BANDS, (i + 1) * 100 // BANDS
    return f"{lo:02d}-{hi:02d}"


class SampleLossTracker:
    def __init__(self, norm: NoiseNormalizer, owns_update: bool):
        # owns_update False: the per-file loss writer updates the shared
        # normaliser for the same samples right after us, we only read it
        self._norm = norm
        self.owns_update = owns_update
        self._band_sum = [0.0] * BANDS
        self._band_n = [0] * BANDS
        # per-file EMA of the noise-adjusted loss, and how often it was seen
        self._file_rel: Dict[str, float] = {}
        self._file_seen: Dict[str, int] = {}

    def record(self, paths: List[str], losses: List[float], timesteps: List[Optional[float]]) -> None:
        for path, loss, t in zip(paths, losses, timesteps):
            if t is None or not np.isfinite(loss):
                continue
            band = min(BANDS - 1, max(0, int(t / 1000.0 * BANDS)))
            self._band_sum[band] += loss
            self._band_n[band] += 1
            rel = self._norm.update(loss, t) if self.owns_update else self._norm.relative(loss, t)
            if rel is None:
                continue
            seen = self._file_seen.get(path, 0) + 1
            self._file_seen[path] = seen
            prev = self._file_rel.get(path)
            # a file comes round about once per epoch; weigh recent epochs more
            self._file_rel[path] = rel if prev is None else prev + 0.3 * (rel - prev)

    def flush(self) -> dict:
        """Metrics for the window since the last flush."""
        logs = {}
        for i in range(BANDS):
            if self._band_n[i]:
                logs[f'insights/loss_noise/{band_label(i)}'] = self._band_sum[i] / self._band_n[i]
        self._band_sum = [0.0] * BANDS
        self._band_n = [0] * BANDS

        trusted = np.array([v for p, v in self._file_rel.items() if self._file_seen[p] >= MIN_SEEN])
        if len(trusted) >= 4:
            mean = float(trusted.mean())
            if mean > 0:
                logs['insights/file_loss_spread'] = float(trusted.std()) / mean
            logs['insights/memorized_fraction'] = float((trusted < 0.5 * np.median(trusted)).mean())
        return logs

    def memorized_files(self, limit: int = 20) -> List[dict]:
        trusted = {p: v for p, v in self._file_rel.items() if self._file_seen[p] >= MIN_SEEN}
        if len(trusted) < 4:
            return []
        med = float(np.median(list(trusted.values())))
        low = sorted((v, p) for p, v in trusted.items() if v < 0.5 * med)
        return [{'path': p, 'rel_loss': v, 'vs_median': v / med} for v, p in low[:limit]]
