"""
Hooks the insights trackers into training by subscribing to the event bus in
toolkit/train_hooks.py, same approach as extensions/live_learning_monitor:

  - batch_start/step_end snapshot the sampled weights before and after the
    optimizer step (ParamTracker).
  - accelerator.clip_grad_norm_ is still wrapped per trainer instance (the
    only remaining patch) to capture the pre-clip gradient norm it already
    computes and returns. When nothing was clipped (adafactor,
    max_grad_norm 0), the wrapped optimizer.step measures the norm itself
    just before stepping. Those are third-party objects with no event
    surface of their own.
  - CapacityProbe (capacity.py) attaches hooks to a few wrapped layers on its
    probe steps only, and reads the adapter factors for SVD saturation.
  - LayerHistory (layer_history.py) records the norm of every trainable tensor
    on update steps, for the "Layer Weight History" panel.
  - after_primary_pred/loss_calculated drive the caption probe
    (caption_probe.py): extra no-grad predictions on its probe steps only.
  - per_sample_loss (priority -10, so it can cancel the event for
    live_learning_monitor while probing) feeds SampleLossTracker: loss per
    noise band, per-file memorisation.
  - sample_end embeds the freshly written samples against the dataset
    (EmbeddingMap), by default in the model's own latent space using the
    latents the dataset already cached.

Everything is configured by an optional `insights:` block in the process
config (see DEFAULTS) and fails soft: an error disables that one tracker for
the rest of the run and training carries on.
"""
import json
import math
import os
import traceback

import torch

from toolkit import train_hooks
from toolkit.print import print_acc
from extensions_built_in.sd_trainer.SDTrainer import SDTrainer

from .param_tracker import ParamTracker
from .embedding_map import EmbeddingMap, LatentEncoder, ClipEncoder, sample_files
from .concept import ConceptScorer
from .report import write_report
from .sample_losses import SampleLossTracker
from .capacity import CapacityProbe
from .layer_history import LayerHistory
from .caption_probe import CaptionProbe
from .alerts import Alerts
from toolkit.prompt_utils import concat_prompt_embeds
from toolkit.util.noise_normalizer import get_normalizer

_PATCHED_ATTR = "_training_insights_patched"

DEFAULTS = {
    'enabled': True,
    # weights are measured every N training steps (same unit as the job's steps)
    'every': 10,
    # number of weight coordinates tracked for the trajectory
    'sample_dim': 32768,
    # snapshots used to fit the trajectory's PCA axes
    'anchors': 48,
    # re-project the trajectory every N snapshots (also done at every sample)
    'project_every': 25,
    # per-tensor norms for the Layer Weight History panel, every N steps. Coarser
    # than `every` on purpose: on a full finetune this reads every trainable byte.
    'layer_history': True,
    'layer_history_every': 100,
    # 0 tracks every trainable tensor; lower it if the panel's JSON gets huge
    'layer_history_max_tensors': 0,
    'embedding_map': True,
    # 'latent' = the model's own VAE latents (cached ones for the dataset);
    # or a CLIP checkpoint such as 'openai/clip-vit-base-patch32'
    'embedding_model': 'latent',
    # only used by CLIP
    'embedding_device': 'cpu',
    'max_dataset_images': 1500,
    # concept strength: with a concept_prompt (e.g. "translucent slime skin"), a
    # CLIP model scores samples and dataset images against it, relative to
    # concept_neutral, at sample steps (~600 MB model, CPU by default)
    'concept_prompt': None,
    'concept_neutral': 'a photo',
    'concept_model': 'openai/clip-vit-base-patch32',
    'concept_device': 'cpu',
    # adapter capacity: SVD saturation of every module every `capacity_every`
    # steps, and a gradient probe (what the loss asks for vs what the adapter
    # can follow) on `probe_modules` rotating layers every `probe_every` steps,
    # accumulated over `probe_span` steps
    'capacity': True,
    'capacity_every': 100,
    'probe_every': 250,
    'probe_span': 4,
    'probe_modules': 8,
    'probe_tokens': 1024,
    # caption probe: every N steps, re-predict one batch (no gradients) with a
    # blank caption, another image's caption and without the trigger word
    'caption_probe': True,
    'caption_probe_every': 25,
    # on a clear warning sign (NaN grads, gradient spike, runaway update size,
    # sample collapse, copying): 'save' a checkpoint right away, or 'none'.
    # notify_url: POST a short message there too (e.g. https://ntfy.sh/<topic>)
    'on_warning': 'save',
    'notify_url': None,
    'alert_cooldown': 500,
}


class _Insights:
    def __init__(self, trainer):
        conf = dict(DEFAULTS)
        conf.update(trainer.get_conf('insights', {}) or {})
        self.conf = conf
        self.enabled = bool(conf['enabled'])
        self.dir = os.path.join(trainer.save_root, 'insights')
        self._trainer = trainer
        self.tracker = None
        self.tracker_failed = False
        self.emb = None
        self.emb_failed = not conf['embedding_map']
        self._grad_sq = None
        # created on first use: it needs the trainer's logger (shared normaliser)
        self.samples = None
        self._last_sample_flush = None
        self.capacity = None
        self.capacity_failed = not conf['capacity']
        self.layers = None
        self.layers_failed = not conf['layer_history']
        self.captions = CaptionProbe(self.dir, conf['caption_probe_every']) if conf['caption_probe'] else None
        if self.captions is not None:
            self.captions.prune(trainer.step_num)
        # previous primary prediction's conditioning, the "other caption"
        self._prev_cond = None
        self._prev_files = None
        self._caption_pending = None
        # set while probe-only losses are computed, so they are not logged
        self.probing = False
        self.alerts = Alerts(
            self.dir,
            on_warning=conf['on_warning'],
            notify_url=conf['notify_url'],
            cooldown=conf['alert_cooldown'],
            copy_threshold=0.97 if conf['embedding_model'] == 'latent' else 0.95,
        )
        self.alerts.prune(trainer.step_num)

    def _fail(self, what, e):
        print_acc(f"[training_insights] {what} disabled after error: {e}")
        traceback.print_exc()

    # -- weights ------------------------------------------------------

    def _ensure_tracker(self, trainer):
        if self.tracker is None and not self.tracker_failed:
            try:
                self.tracker = ParamTracker(
                    trainer.params,
                    self.dir,
                    start_step=trainer.step_num,
                    sample_dim=self.conf['sample_dim'],
                    every=self.conf['every'],
                    anchors=self.conf['anchors'],
                    project_every=self.conf['project_every'],
                )
            except Exception as e:
                self.tracker_failed = True
                self._fail('parameter tracking', e)
        return self.tracker

    def _wrap_clip(self, trainer):
        acc = trainer.accelerator
        if getattr(acc.clip_grad_norm_, _PATCHED_ATTR, False):
            return
        original = acc.clip_grad_norm_

        def clip_grad_norm_(*args, **kwargs):
            norm = original(*args, **kwargs)
            if self._grad_sq is not None and norm is not None:
                self._grad_sq.append(norm)
            return norm

        setattr(clip_grad_norm_, _PATCHED_ATTR, True)
        acc.clip_grad_norm_ = clip_grad_norm_

    def _wrap_optimizer_step(self, trainer):
        opt = trainer.optimizer
        if getattr(opt.step, _PATCHED_ATTR, False):
            return
        original = opt.step

        @torch.no_grad()
        def step(*args, **kwargs):
            # no clip_grad_norm_ call reported a norm this step: measure it here,
            # where the gradients are final
            if self._grad_sq is not None and not self._grad_sq and self.tracker is not None:
                by_device = {}
                for p in self.tracker.params:
                    if p.grad is not None:
                        by_device.setdefault(p.grad.device, []).append(
                            torch.linalg.vector_norm(p.grad.detach(), dtype=torch.float32)
                        )
                if by_device:
                    sq = sum(float(torch.stack(n).square().sum()) for n in by_device.values())
                    self._grad_sq.append(math.sqrt(sq))
            return original(*args, **kwargs)

        setattr(step, _PATCHED_ATTR, True)
        opt.step = step

    def before_step(self, trainer):
        tracker = self._ensure_tracker(trainer)
        if tracker is None:
            return
        self._wrap_clip(trainer)
        self._wrap_optimizer_step(trainer)
        self._grad_sq = []
        try:
            if tracker._pending_resume is not None:
                # an optimizer whose state loaded already holds per-param state
                # before its first step; a fresh one has none
                logs = tracker.note_resume(optimizer_restored=len(trainer.optimizer.state) > 0)
                if tracker.resumes and not tracker.resumes[-1]['optimizer_restored']:
                    print_acc(
                        f"[training_insights] resumed at step {tracker.resumes[-1]['step']} without optimizer "
                        f"state: the optimizer is starting over (adaptive optimizers like Prodigy re-estimate "
                        f"their step size from scratch)"
                    )
                if logs:
                    trainer.logger.log(logs)
            tracker.before_step(trainer.step_num, will_update=not trainer.is_grad_accumulation_step)
        except Exception as e:
            self.tracker, self.tracker_failed = None, True
            self._fail('parameter tracking', e)

    def after_step(self, trainer, loss_dict):
        self._flush_samples(trainer)
        tracker = self.tracker
        if tracker is None:
            return
        try:
            if self._grad_sq:
                # one call per param group; combine into a single global norm
                tracker.record_grad_norm(math.sqrt(sum(float(n) ** 2 for n in self._grad_sq)))
            self._grad_sq = None
            loss = loss_dict.get('loss') if isinstance(loss_dict, dict) else None
            logs = tracker.after_step(trainer.step_num, loss, trainer.train_config.max_grad_norm)
            if logs:
                trainer.logger.log(logs)
                self.alerts.handle(trainer, logs)
        except Exception as e:
            self.tracker, self.tracker_failed = None, True
            self._fail('parameter tracking', e)

    # -- caption probe -------------------------------------------------

    def after_primary_pred(self, trainer, pred, noisy_latents, timesteps, conditional_embeds,
                           unconditional_embeds, batch, extra_kwargs):
        """Runs right after the normal training prediction. On probe steps,
        predicts the same input again with other conditioning (no grad)."""
        cond = conditional_embeds
        prev_cond, prev_files = self._prev_cond, self._prev_files
        files = [f.path for f in batch.file_items] if batch is not None else []
        self._prev_cond, self._prev_files = cond.detach() if hasattr(cond, 'detach') else cond, files
        probe = self.captions
        if probe is None or self.probing or batch is None or not probe.due(trainer.step_num):
            return
        try:
            bs = noisy_latents.shape[0]
            variants = {}
            blank = probe.blank_embeds(trainer)
            if blank is not None:
                variants['empty'] = concat_prompt_embeds([blank] * bs) if bs > 1 else blank
            if prev_cond is not None and prev_files != files:
                if getattr(prev_cond, 'text_embeds', None) is not None and \
                        _batch_size(prev_cond) == bs:
                    variants['other'] = prev_cond
            trigger = getattr(trainer, 'trigger_word', None)
            if trigger and not trainer.train_config.cache_text_embeddings:
                captions = batch.get_caption_list()
                stripped = [probe.strip_trigger(c, trigger) for c in captions]
                if stripped != captions:
                    try:
                        variants['no_trigger'] = trainer.sd.encode_prompt(stripped).detach()
                    except Exception:
                        pass
            if not variants:
                why = []
                if blank is None:
                    why.append('no blank-caption embedding (text encoder unloaded and nothing cached)')
                if prev_cond is None:
                    why.append('no previous batch yet')
                elif prev_files == files:
                    why.append('previous batch was the same image')
                else:
                    why.append('previous batch had a different batch size / embedding layout')
                probe.skipped(trainer.step_num, 'no caption variant available: ' + '; '.join(why))
                return
            preds = {}
            with torch.no_grad():
                for name, emb in variants.items():
                    preds[name] = SDTrainer.predict_noise(
                        trainer,
                        noisy_latents=noisy_latents,
                        timesteps=timesteps,
                        conditional_embeds=emb,
                        unconditional_embeds=unconditional_embeds,
                        batch=batch,
                        is_primary_pred=False,
                        **extra_kwargs,
                    ).detach()
            t = timesteps.detach().float().flatten()
            self._caption_pending = {'preds': preds, 'files': files, 'timestep': float(t.mean())}
        except Exception as e:
            self._caption_pending = None
            probe.skipped(trainer.step_num, f'prediction with another caption failed: {type(e).__name__}: {e}', error=True)

    def after_loss(self, trainer, loss, call_kwargs):
        pending, self._caption_pending = self._caption_pending, None
        if pending is None:
            return
        try:
            losses = {'own': float(loss.detach().float().mean())}
            saved_logs = dict(trainer.additional_logs or {})
            self.probing = True
            try:
                with torch.no_grad():
                    for name, pred in pending['preds'].items():
                        kw = dict(call_kwargs)
                        extra = kw.pop('extra_kwargs', {})
                        kw['noise_pred'] = pred
                        losses[name] = float(SDTrainer.calculate_loss(
                            trainer, **kw, **extra).detach().float().mean())
            finally:
                self.probing = False
                trainer.additional_logs = saved_logs
            logs = self.captions.record(trainer.step_num, pending['timestep'], pending['files'], losses)
            if logs:
                trainer.logger.log(logs)
        except Exception as e:
            self.probing = False
            self.captions.skipped(trainer.step_num, f'loss of the probe predictions failed: {type(e).__name__}: {e}', error=True)

    # -- adapter capacity ----------------------------------------------

    def capacity_before(self, trainer):
        if self.capacity_failed:
            return
        try:
            if self.capacity is None:
                network = getattr(trainer, 'network', None)
                if network is None:
                    # full finetune: no adapter whose capacity could run out
                    self.capacity_failed = True
                    return
                compiled = bool(getattr(trainer.model_config, 'compile', False))
                if compiled:
                    print_acc("[training_insights] model is compiled: capacity gradient probe off (hooks would force recompiles)")
                self.capacity = CapacityProbe(
                    network,
                    self.dir,
                    capacity_every=self.conf['capacity_every'],
                    probe_every=self.conf['probe_every'],
                    probe_span=self.conf['probe_span'],
                    probe_modules=self.conf['probe_modules'],
                    max_tokens=self.conf['probe_tokens'],
                    allow_probe=not compiled,
                )
                if not self.capacity.adapters:
                    self.capacity, self.capacity_failed = None, True
                    return
            self.capacity.before_step(trainer.step_num, will_update=not trainer.is_grad_accumulation_step)
        except Exception as e:
            self._disable_capacity(e)

    def capacity_after(self, trainer):
        if self.capacity is None:
            return
        try:
            logs = self.capacity.after_step(
                trainer.step_num, will_update=not trainer.is_grad_accumulation_step, device=trainer.device_torch
            )
            if logs:
                trainer.logger.log(logs)
        except Exception as e:
            self._disable_capacity(e)

    def _disable_capacity(self, e):
        if self.capacity is not None:
            self.capacity._detach()
        self.capacity, self.capacity_failed = None, True
        self._fail('capacity analysis', e)

    # -- per-tensor weight history -----------------------------------

    def layers_after(self, trainer):
        """Norms after the optimizer step, so what gets recorded is the weights
        the next step will train from. Update steps only: mid-accumulation the
        weights have not moved yet."""
        if self.layers_failed or trainer.is_grad_accumulation_step:
            return
        try:
            if self.layers is None:
                self.layers = LayerHistory(
                    trainer,
                    self.dir,
                    every=self.conf['layer_history_every'],
                    max_tensors=self.conf['layer_history_max_tensors'],
                )
            if self.layers.due(trainer.step_num):
                self.layers.record(trainer.step_num)
        except Exception as e:
            self.layers, self.layers_failed = None, True
            self._fail('layer history', e)

    # -- per-sample losses ---------------------------------------------

    def record_samples(self, batch, per_sample_loss, timesteps):
        try:
            paths = [f.path for f in batch.file_items]
            if self.capacity is not None:
                # the backward about to run belongs to these files
                self.capacity.note_files(paths)
            if (timesteps is None or per_sample_loss.numel() != len(paths)
                    or timesteps.numel() != per_sample_loss.numel()):
                return
            if self.samples is None:
                self.samples = SampleLossTracker(
                    get_normalizer(self._trainer.logger),
                    # the live_learning_monitor writer updates it when installed
                    owns_update=not train_hooks.has_listener('live_learning_monitor.file_loss'),
                )
            self.samples.record(
                paths,
                per_sample_loss.detach().float().cpu().tolist(),
                timesteps.detach().float().cpu().flatten().tolist(),
            )
        except Exception as e:
            print_acc(f"[training_insights] could not record per-sample losses: {e}")

    def _flush_samples(self, trainer):
        if self.samples is None:
            return
        step = trainer.step_num
        if self._last_sample_flush is not None and step - self._last_sample_flush < self.conf['every']:
            return
        self._last_sample_flush = step
        try:
            logs = self.samples.flush()
            if logs:
                trainer.logger.log(logs)
            memorized = self.samples.memorized_files()
            os.makedirs(self.dir, exist_ok=True)
            path = os.path.join(self.dir, 'memorized.json')
            with open(path + '.tmp', 'w') as f:
                json.dump({'step': step, 'files': memorized}, f)
            os.replace(path + '.tmp', path)
        except Exception as e:
            print_acc(f"[training_insights] could not log per-sample loss metrics: {e}")

    # -- samples ------------------------------------------------------

    @staticmethod
    def _dataset_items(trainer) -> list:
        items = []
        if trainer.data_loader is None:
            return items
        for ds in getattr(trainer.data_loader.dataset, 'datasets', [trainer.data_loader.dataset]):
            items.extend(item for item in getattr(ds, 'file_list', []) if isinstance(getattr(item, 'path', None), str))
        return items

    @staticmethod
    def _control_prompts(trainer) -> set:
        """Indices of sample prompts without the trigger word: controls for bleed."""
        trigger = (getattr(trainer, 'trigger_word', None) or '').lower()
        if not trigger:
            return set()
        out = set()
        for i, item in enumerate(getattr(trainer.sample_config, 'samples', None) or []):
            prompt = (getattr(item, 'prompt', '') or '').lower()
            if trigger not in prompt and '[trigger]' not in prompt:
                out.add(i)
        return out

    def after_sample(self, trainer, step):
        if self.tracker is not None:
            self.tracker.project()
        if step is None:
            return
        controls = self._control_prompts(trainer)
        self._update_concept(trainer, int(step), controls)
        self._update_map(trainer, int(step), controls)
        # per-image report for dataset tools (MediaTagger reads it from the job folder)
        try:
            write_report(trainer.save_root, trainer.job.name)
        except Exception as e:
            print_acc(f"[training_insights] could not write training_report.json: {e}")

    def _update_map(self, trainer, step: int, controls: set):
        if self.emb_failed:
            return
        try:
            if self.emb is None:
                if trainer.data_loader is None:
                    return
                items = self._dataset_items(trainer)
                if self.conf['embedding_model'] == 'latent':
                    encoder = LatentEncoder(trainer.sd)
                else:
                    encoder = ClipEncoder(self.conf['embedding_model'], self.conf['embedding_device'])
                self.emb = EmbeddingMap(
                    self.dir,
                    os.path.join(trainer.save_root, 'samples'),
                    items,
                    start_step=trainer.step_num,
                    encoder=encoder,
                    max_dataset_images=self.conf['max_dataset_images'],
                )
            logs = self.emb.update(step, controls)
            if logs:
                trainer.logger.log(logs)
                self.alerts.handle(trainer, logs)
        except Exception as e:
            self.emb, self.emb_failed = None, True
            self._fail('dataset embedding map', e)

    def _update_concept(self, trainer, step: int, controls: set):
        if not self.conf['concept_prompt'] or getattr(self, '_concept_failed', False):
            return
        try:
            if getattr(self, '_concept', None) is None:
                self._concept = ConceptScorer(
                    self.dir,
                    self.conf['concept_prompt'],
                    self.conf['concept_neutral'],
                    model_name=self.conf['concept_model'],
                    device=self.conf['concept_device'],
                    start_step=trainer.step_num,
                )
            files = sample_files(os.path.join(trainer.save_root, 'samples'), step)
            logs = self._concept.update(step, files, controls, [i.path for i in self._dataset_items(trainer)])
            if logs:
                trainer.logger.log(logs)
        except Exception as e:
            self._concept, self._concept_failed = None, True
            self._fail('concept strength', e)


def _batch_size(embeds) -> int:
    t = embeds.text_embeds
    if isinstance(t, (list, tuple)):
        # per-sample list (variable-length text encoders, e.g. Qwen-style):
        # one entry per sample, each without a batch dim
        return len(t)
    return int(t.shape[0])


def _get(trainer):
    if not trainer.accelerator.is_main_process:
        return None
    ins = getattr(trainer, '_training_insights', None)
    if ins is None:
        ins = _Insights(trainer)
        trainer._training_insights = ins
    return ins if ins.enabled else None


def _on_batch_start(trainer, batch_list):
    # the trackers were built around the SD trainers; other process types
    # keep their old behavior (only sample_end applied to them)
    if not isinstance(trainer, SDTrainer):
        return
    ins = _get(trainer)
    if ins is None:
        return
    ins.before_step(trainer)
    ins.capacity_before(trainer)


def _on_step_end(trainer, batch_list, loss_dict):
    if not isinstance(trainer, SDTrainer):
        return
    ins = _get(trainer)
    if ins is None:
        return
    ins.after_step(trainer, loss_dict)
    ins.capacity_after(trainer)
    ins.layers_after(trainer)


def _on_per_sample_loss(trainer, batch, per_sample_loss, timesteps):
    ins = _get(trainer)
    if ins is None:
        return
    if ins.probing:
        # a caption-probe loss, not a training sample: hide it from the
        # live_learning_monitor writer too
        return True
    ins.record_samples(batch, per_sample_loss, timesteps)


def _on_after_primary_pred(trainer, pred, conditional_embeds=None, **call_kwargs):
    if conditional_embeds is None:
        return
    ins = _get(trainer)
    if ins is None:
        return
    ins.after_primary_pred(trainer, pred, conditional_embeds=conditional_embeds, **call_kwargs)


def _on_loss_calculated(trainer, loss, call_kwargs):
    ins = _get(trainer)
    if ins is None or ins._caption_pending is None or ins.probing:
        return
    ins.after_loss(trainer, loss, call_kwargs)


def _on_sample_end(trainer, step):
    ins = _get(trainer)
    if ins is None:
        return
    ins.after_sample(trainer, step)


def apply():
    train_hooks.subscribe('batch_start', _on_batch_start, name='training_insights.batch_start')
    train_hooks.subscribe('step_end', _on_step_end, name='training_insights.step_end')
    # priority < 0 so we run before live_learning_monitor and can cancel
    # probe-only losses
    train_hooks.subscribe(
        'per_sample_loss', _on_per_sample_loss, priority=-10,
        name='training_insights.per_sample_loss',
    )
    train_hooks.subscribe('after_primary_pred', _on_after_primary_pred, name='training_insights.caption_probe')
    train_hooks.subscribe('loss_calculated', _on_loss_calculated, name='training_insights.caption_loss')
    train_hooks.subscribe('sample_end', _on_sample_end, name='training_insights.sample')
