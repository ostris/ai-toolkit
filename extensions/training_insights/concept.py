"""
Is the model learning the concept, or just the look of the dataset?

The latent map measures how close samples get to the training images, which
rises both when the concept is learned and when everything else in the dataset
(subjects, poses, style) bleeds in. This scores the concept itself: with
`concept_prompt` set (e.g. "translucent slime skin"), a CLIP model compares
every sample with that text, relative to `concept_neutral` (default "a photo"):

  score              cos(image, concept text) - cos(image, neutral text)
  concept_strength   (samples' score - first samples' score)
                     / (dataset images' score - first samples' score)
                     0 = no more of the concept than before training,
                     1 = as much as in the training images

Read it together with sample_dataset_similarity / drift: likeness rising much
faster than concept_strength is "copying the dataset more than the concept".
Only the prompts with the trigger word count; control prompts (no trigger) are
scored too and should stay near 0.

CLIP runs on CPU by default and only at sample steps; the dataset's score is
computed once on up to `max_dataset` evenly spread images and cached.
"""
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image


def _write_json(path: str, data) -> None:
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(data, f)
    os.replace(tmp, path)


class ConceptScorer:
    def __init__(self, insights_dir: str, concept_prompt: str, neutral_prompt: str = 'a photo',
                 model_name: str = 'openai/clip-vit-base-patch32', device: str = 'cpu',
                 max_dataset: int = 200, start_step: int = 0):
        self.concept_prompt = concept_prompt
        self.neutral_prompt = neutral_prompt or 'a photo'
        self.model_name = model_name
        self.device = device
        self.max_dataset = max_dataset
        self.path = os.path.join(insights_dir, 'concept.json')
        os.makedirs(insights_dir, exist_ok=True)
        self._model = None
        self._processor = None
        self._text = None
        self.dataset_score: Optional[float] = None
        self.base_score: Optional[float] = None
        self.steps: List[dict] = []
        try:
            with open(self.path) as f:
                old = json.load(f)
            # cached numbers only hold for the same prompts and model
            if (old.get('concept_prompt'), old.get('neutral_prompt'), old.get('model')) == \
                    (concept_prompt, self.neutral_prompt, model_name):
                self.dataset_score = old.get('dataset_score')
                self.base_score = old.get('base_score')
                self.steps = [s for s in old.get('steps', []) if s['step'] <= start_step]
        except Exception:
            pass

    def _load(self):
        if self._model is None:
            from transformers import CLIPModel, CLIPProcessor
            self._processor = CLIPProcessor.from_pretrained(self.model_name)
            # eager attention: the SDPA mask path probes CUDA graph capture, which
            # crashes the process on machines with a broken CUDA install, and a
            # model this small gains nothing from SDPA on CPU anyway
            self._model = CLIPModel.from_pretrained(self.model_name, attn_implementation='eager').eval()
        return self._model, self._processor

    @staticmethod
    def _features(out) -> torch.Tensor:
        # older transformers return the projected embeddings, newer ones an
        # output object with them in pooler_output
        return out if torch.is_tensor(out) else out.pooler_output

    @torch.no_grad()
    def _scores(self, paths: List[str]) -> np.ndarray:
        model, processor = self._load()
        dtype = torch.float16 if self.device.startswith('cuda') else torch.float32
        model.to(self.device, dtype=dtype)
        try:
            if self._text is None:
                t = processor(text=[self.concept_prompt, self.neutral_prompt], return_tensors='pt', padding=True)
                emb = self._features(model.get_text_features(**{k: v.to(self.device) for k, v in t.items()})).float()
                self._text = torch.nn.functional.normalize(emb, dim=-1).cpu()
            out = []
            for start in range(0, len(paths), 16):
                images = []
                for p in paths[start:start + 16]:
                    try:
                        images.append(Image.open(p).convert('RGB'))
                    except Exception:
                        images.append(Image.new('RGB', (224, 224)))
                px = processor(images=images, return_tensors='pt')['pixel_values'].to(self.device, dtype=dtype)
                emb = torch.nn.functional.normalize(self._features(model.get_image_features(pixel_values=px)).float(), dim=-1).cpu()
                sims = emb @ self._text.T
                out.append((sims[:, 0] - sims[:, 1]).numpy())
            return np.concatenate(out) if out else np.zeros(0)
        finally:
            if self.device != 'cpu':
                model.to('cpu')
                torch.cuda.empty_cache()

    def update(self, step: int, files: List[Tuple[int, str]], controls: set, dataset_paths: List[str]) -> dict:
        """files: (prompt_idx, path) of this step's image samples."""
        if not files:
            return {}
        if self.dataset_score is None and dataset_paths:
            paths = sorted(p for p in dataset_paths if p.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.bmp')))
            if len(paths) > self.max_dataset:
                keep = np.linspace(0, len(paths) - 1, self.max_dataset).round().astype(int)
                paths = [paths[i] for i in keep]
            if paths:
                print(f"[training_insights] scoring {len(paths)} dataset images for '{self.concept_prompt}'...")
                self.dataset_score = float(np.mean(self._scores(paths)))
        scores = self._scores([p for _, p in files])
        concept = [float(s) for (i, _), s in zip(files, scores) if i not in controls]
        control = [float(s) for (i, _), s in zip(files, scores) if i in controls]
        if not concept:
            return {}
        mean = float(np.mean(concept))
        if self.base_score is None:
            # the first samples are the reference: ideally the pre-training ones
            self.base_score = mean
        logs = {'insights/concept_score': mean}
        span = (self.dataset_score - self.base_score) if self.dataset_score is not None else None
        entry = {'step': step, 'score': mean, 'per_prompt': {str(i): float(s) for (i, _), s in zip(files, scores)}}
        if span is not None and abs(span) > 1e-4:
            logs['insights/concept_strength'] = (mean - self.base_score) / span
            entry['strength'] = logs['insights/concept_strength']
            if control:
                # the concept showing up where it was not asked for
                logs['insights/control_concept'] = (float(np.mean(control)) - self.base_score) / span
                entry['control_strength'] = logs['insights/control_concept']
        self.steps = [s for s in self.steps if s['step'] != step] + [entry]
        self.steps.sort(key=lambda s: s['step'])
        _write_json(self.path, {
            'updated_at': time.time(),
            'concept_prompt': self.concept_prompt,
            'neutral_prompt': self.neutral_prompt,
            'model': self.model_name,
            'dataset_score': self.dataset_score,
            'base_score': self.base_score,
            'steps': self.steps,
        })
        return logs
