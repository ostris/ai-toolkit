"""
Does the model use the captions, and does each caption fit its image?

Every `caption_probe_every` steps, right after the normal prediction, the same
noisy latents at the same timestep are predicted again (no gradients) with
other conditioning, and pushed through the trainer's own calculate_loss so the
numbers compare exactly with the real loss:

  own        the real caption (the normal training loss)
  empty      blank caption
  other      the previous batch's caption, i.e. a caption of a different image
  no_trigger the caption with the trigger word removed (only when the text
             encoder is loaded; cached text embeddings can't be re-encoded)

From those, as relative loss differences (positive = the real caption helps):
  caption gain         (empty - own) / own       does conditioning matter at all
  caption specificity  (other - own) / own       does *this* caption fit *this*
                                                 image better than another one
  trigger gain         (no_trigger - own) / own  is the trigger word bound

Near-zero gain and specificity while the loss plateaus = the model is not using
the captions (or they carry no information); near-zero specificity with real
gain = captions are too generic to tell images apart. Per image, a caption with
specificity well below the rest fits its image worse than its neighbours do.
"""
import json
import os
import re
import time
from typing import Dict, List, Optional

import numpy as np

BANDS = 5


def _write_json(path: str, data) -> None:
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(data, f)
    os.replace(tmp, path)


class CaptionProbe:
    def __init__(self, insights_dir: str, every: int = 25, keep: int = 400):
        self.every = max(1, int(every))
        self.keep = keep
        self.path = os.path.join(insights_dir, 'caption_probe.json')
        os.makedirs(insights_dir, exist_ok=True)
        self.last_probe: Optional[int] = None
        self.probes: List[dict] = []
        self.files: Dict[str, dict] = {}
        self._blank = None
        self._blank_failed = False
        # what the probe has been doing, shown in the UI when there are no
        # numbers yet: attempts, the variants it could build, why it skipped
        self.status = {'attempts': 0, 'recorded': 0, 'last_step': None, 'variants': [], 'skipped': None, 'error': None}
        self._said = set()
        try:
            with open(self.path) as f:
                old = json.load(f)
            self.probes = old.get('probes', [])
            self.files = old.get('files', {})
        except Exception:
            pass

    def _save(self, extra: Optional[dict] = None) -> None:
        data = {'updated_at': time.time(), 'probes': self.probes, 'files': self.files, 'status': self.status}
        if extra:
            data.update(extra)
        _write_json(self.path, data)

    def say_once(self, key: str, text: str) -> None:
        if key not in self._said:
            self._said.add(key)
            print(f"[training_insights] caption probe: {text}")

    def skipped(self, step: int, reason: str, error: bool = False) -> None:
        """A probe step that produced no numbers: keep the reason visible."""
        self.last_probe = step
        self.status.update({'attempts': self.status['attempts'] + 1, 'last_step': step})
        self.status['error' if error else 'skipped'] = reason
        self.say_once(('e:' if error else 's:') + reason[:60], reason)
        self._save()

    def prune(self, step: int) -> None:
        self.probes = [p for p in self.probes if p['step'] <= step]

    def due(self, step: int) -> bool:
        return self.last_probe is None or step - self.last_probe >= self.every

    # -- conditioning variants -----------------------------------------------

    def blank_embeds(self, trainer):
        if trainer.cached_blank_embeds is not None:
            return trainer.cached_blank_embeds
        if self._blank is None and not self._blank_failed:
            try:
                self._blank = trainer.sd.encode_prompt("").detach()
            except Exception:
                # text encoder unloaded (cached text embeddings): no blank variant
                self._blank_failed = True
        return self._blank

    @staticmethod
    def strip_trigger(caption: str, trigger: str) -> str:
        out = re.sub(re.escape(trigger), '', caption, flags=re.IGNORECASE)
        return re.sub(r'\s*,\s*,', ',', re.sub(r'\s{2,}', ' ', out)).strip(' ,')

    # -- recording -------------------------------------------------------------

    def record(self, step: int, timestep: float, files: List[str], losses: Dict[str, float]) -> dict:
        self.last_probe = step
        own = losses.get('own')
        if not own or own <= 0:
            self.skipped(step, f'training loss was {own}, nothing to compare against')
            return {}
        variants = sorted(k for k in losses if k != 'own')
        self.status.update({
            'attempts': self.status['attempts'] + 1,
            'recorded': self.status['recorded'] + 1,
            'last_step': step,
            'variants': variants,
            'skipped': None,
            'error': None,
        })
        self.say_once('ok', f"running every {self.every} steps with variants: {', '.join(variants)}")
        entry = {'step': step, 'timestep': timestep, 'files': files, **losses}
        rel = {}
        for name, key in (('empty', 'gain'), ('other', 'specificity'), ('no_trigger', 'trigger_gain')):
            if losses.get(name) is not None:
                rel[key] = (losses[name] - own) / own
        entry.update(rel)
        self.probes.append(entry)
        self.probes = self.probes[-self.keep:]
        for f in files:
            agg = self.files.setdefault(f, {'n': 0})
            agg['n'] += 1
            for key, v in rel.items():
                prev = agg.get(key)
                agg[key] = v if prev is None else prev + 0.3 * (v - prev)

        # summaries over the recent probes: a single probe is noisy (one random
        # timestep), the median of the last 40 settles quickly
        recent = self.probes[-40:]
        logs = {}
        for key in ('gain', 'specificity', 'trigger_gain'):
            vals = [p[key] for p in recent if key in p]
            if vals:
                logs[f'insights/caption/{key}'] = float(np.median(vals))
        by_band = {}
        for p in self.probes:
            if 'gain' in p:
                b = min(BANDS - 1, max(0, int(p['timestep'] / 1000.0 * BANDS)))
                by_band.setdefault(b, []).append(p)
        self._save({
            # how much the caption matters at each noise level (it should matter
            # most at high noise, where composition is decided)
            'by_band': {
                str(b): {
                    'gain': float(np.median([p['gain'] for p in ps])),
                    'specificity': float(np.median([p['specificity'] for p in ps if 'specificity' in p]))
                    if any('specificity' in p for p in ps) else None,
                    'n': len(ps),
                }
                for b, ps in sorted(by_band.items())
            },
        })
        return logs
