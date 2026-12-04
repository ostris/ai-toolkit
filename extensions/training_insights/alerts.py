"""
Acting on clear warning signs instead of only showing them.

Checks a few unambiguous conditions on the metrics the trackers just logged:
  - NaN/Inf gradients in the window
  - a gradient spike > 10x the run's median gradient norm
  - update/weight ratio over 5% (steps too large to refine detail), or
    > 10x its recent level (a sudden jump; not the early
    level, since optimizers like automagic/Prodigy ramp up from tiny steps)
  - sample variety down > 50% from the first samples
  - samples near-copies of training images

and then, per `on_warning`:
  'save'   save a checkpoint now (a known-good point from just before things go
           wrong); counts toward max_step_saves_to_keep like any other save
  'none'   only record it
plus, when `notify_url` is set, POSTs a short text message to it (works with
ntfy.sh topics and most webhooks). At most one action per `alert_cooldown` steps.
Every alert is appended to <save_root>/insights/events.json for the UI.
"""
import json
import os
import re
import threading
import time
import urllib.request
from typing import List, Optional

import numpy as np


class Alerts:
    def __init__(self, insights_dir: str, on_warning: str = 'save', notify_url: Optional[str] = None,
                 cooldown: int = 500, copy_threshold: float = 0.97):
        self.path = os.path.join(insights_dir, 'events.json')
        self.on_warning = on_warning or 'none'
        self.notify_url = notify_url
        self.cooldown = max(1, int(cooldown))
        self.copy_threshold = copy_threshold
        self.events: List[dict] = []
        self._last_action: Optional[int] = None
        self._grad_norms: List[float] = []
        self._update_ratios: List[float] = []
        self._first_diversity: Optional[float] = None
        try:
            with open(self.path) as f:
                self.events = json.load(f).get('events', [])
        except Exception:
            pass

    def prune(self, step: int) -> None:
        self.events = [e for e in self.events if e['step'] <= step]

    def check(self, logs: dict) -> List[str]:
        reasons = []
        if logs.get('insights/nonfinite_grad_steps', 0) > 0:
            reasons.append(f"{int(logs['insights/nonfinite_grad_steps'])} steps with NaN/Inf gradients")
        g = logs.get('insights/grad_norm')
        gmax = logs.get('insights/grad_norm_max')
        if g is not None:
            self._grad_norms.append(g)
            if gmax is not None and len(self._grad_norms) >= 10:
                med = float(np.median(self._grad_norms))
                if med > 0 and gmax > 10 * med:
                    reasons.append(f"gradient spike {gmax / med:.0f}x the median")
        u = logs.get('insights/update_ratio')
        if u is not None and u > 0.05:
            # absolute ceiling: no optimizer refines detail at >5% weight change
            # per step; self-tuning ones (automagic, prodigy) can ramp past it
            # gradually, which the jump check below never sees
            reasons.append(f"each step changes the weights by {u * 100:.0f}% (over 5%)")
        if u is not None:
            if len(self._update_ratios) >= 20:
                base = float(np.median(self._update_ratios[-50:]))
                if base > 0 and u > 10 * base:
                    reasons.append(f"update size jumped to {u / base:.0f}x its recent level")
            self._update_ratios.append(u)
        d = logs.get('insights/sample_diversity')
        if d is not None:
            if self._first_diversity is None:
                self._first_diversity = d
            elif self._first_diversity > 0 and d < 0.5 * self._first_diversity:
                reasons.append(f"sample variety down {(1 - d / self._first_diversity) * 100:.0f}%")
        bleed = logs.get('insights/concept_bleed')
        if bleed is not None and bleed > 0.8:
            reasons.append(f"prompts without the trigger change {bleed * 100:.0f}% as much as with it (concept bleed)")
        sim = logs.get('insights/sample_dataset_similarity')
        if sim is not None and sim > self.copy_threshold:
            reasons.append(f"samples are near-copies of training images ({sim:.3f})")
        return reasons

    def handle(self, trainer, logs: dict) -> None:
        reasons = self.check(logs)
        if not reasons:
            return
        step = trainer.step_num
        acting = self._last_action is None or step - self._last_action >= self.cooldown
        # the same condition persisting is one event, not one per measurement
        kinds = sorted(re.sub(r'[\d.]+', '#', r) for r in reasons)
        if not acting and kinds == getattr(self, '_last_kinds', None):
            return
        self._last_kinds = kinds
        action = 'none'
        if acting:
            self._last_action = step
            if self.on_warning == 'save':
                try:
                    trainer.save(step)
                    action = 'saved'
                except Exception as e:
                    action = f'save failed: {e}'
            if self.notify_url:
                self._notify(f"[{trainer.job.name}] step {step}: " + '; '.join(reasons))
                action += ' + notified'
        self.events.append({'step': step, 'time': time.time(), 'reasons': reasons, 'action': action})
        self.events = self.events[-200:]
        tmp = self.path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump({'events': self.events}, f)
        os.replace(tmp, self.path)
        print(f"\n[training_insights] warning at step {step}: {'; '.join(reasons)} -> {action}")

    def _notify(self, text: str) -> None:
        url = self.notify_url

        def send():
            try:
                req = urllib.request.Request(url, data=text.encode('utf-8'), method='POST',
                                             headers={'Title': 'AI Toolkit training warning'})
                urllib.request.urlopen(req, timeout=10).close()
            except Exception as e:
                print(f"[training_insights] notification failed: {e}")

        # never block training on the network
        threading.Thread(target=send, daemon=True).start()
