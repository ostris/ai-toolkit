"""
Where do the samples sit relative to the training images?

At every sample step the generated images and the dataset images are compared
in a shared embedding space:

  sample_dataset_similarity  mean over samples of the cosine similarity to the
                             closest training image. Rising = the concept is
                             being picked up. Pinned near the top = samples are
                             near-copies of specific training images.
  sample_diversity           1 - mean pairwise similarity between this step's
                             samples. Different prompts should look different;
                             a steady fall is the early sign of collapse, where
                             every prompt turns into the same picture.
  sample_drift_from_base     mean distance of each prompt's sample from that
                             same prompt's first (pre-training) sample. Should
                             grow then level off; still accelerating late in a
                             run usually means overcooking.

The default space is the model's own latent space ("latent"): dataset images
are the latents ai-toolkit already cached for training, read with
FileItemDTO.get_latent() (so this needs cache_latents / cache_latents_to_disk;
without it only the sample-side metrics are produced), and samples are encoded
with the model's own encode_images and the VAE that is already loaded. No extra model is downloaded or loaded, which matters when the model's
other encoders are a multi-GB LLM. Latents are reduced to a resolution
independent feature (4x4 pooled channels + per-channel std) and standardised
per feature, so different bucket sizes and aspect ratios stay comparable. This
captures layout and colour rather than semantics, which is what copying and
collapse look like anyway.

Setting `embedding_model` to a CLIP checkpoint switches to CLIP image
embeddings instead (semantic, but a separate ~600 MB model).

The 2D map axes are a PCA fitted once, on the dataset plus the baseline
samples, and then kept fixed so every later step lands in the same picture.
"""
import glob
import json
import os
import re
import time
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
_SAMPLE_RE = re.compile(r'__(\d{9})_(\d+)\.[^.]+$')


def sample_files(samples_dir: str, step: int) -> List[Tuple[int, str]]:
    """(prompt_idx, path) of the image samples written for `step`."""
    files = []
    for path in glob.glob(os.path.join(samples_dir, f'*__{step:09d}_*')):
        m = _SAMPLE_RE.search(os.path.basename(path))
        if m and path.lower().endswith(IMAGE_EXTS):
            files.append((int(m.group(2)), path))
    return sorted(files)


def _write_json(path: str, data) -> None:
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(data, f)
    os.replace(tmp, path)


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------------
# encoders: each returns one feature row per input, or None for inputs it
# could not handle (they are dropped from the map)
# ---------------------------------------------------------------------------

def latent_features(latent: torch.Tensor) -> Optional[np.ndarray]:
    t = getattr(latent, 'tensor', latent).detach().float().cpu()
    if t.ndim == 5 or (t.ndim == 4 and t.shape[0] == 1):
        t = t[0]
    if t.ndim == 4:
        # (C, T, H, W) video latent -> average over time
        t = t.mean(dim=1)
    if t.ndim == 3:
        pooled = F.adaptive_avg_pool2d(t[None], 4)[0].flatten()
        return torch.cat([pooled, t.flatten(1).std(dim=1)]).numpy()
    if t.ndim == 2:
        # packed (seq, dim) latent
        return torch.cat([t.mean(dim=0), t.std(dim=0)]).numpy()
    return None


class LatentEncoder:
    standardize = True

    def __init__(self, sd):
        self.sd = sd
        self.name = f"latent:{type(sd).__name__}"

    @torch.no_grad()
    def _encode_image(self, image: Image.Image) -> Optional[np.ndarray]:
        image = image.convert('RGB')
        w, h = max(16, image.width // 16 * 16), max(16, image.height // 16 * 16)
        if (w, h) != image.size:
            image = image.resize((w, h), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(image, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
        vae = getattr(self.sd, 'vae', None)
        vae_device = getattr(vae, 'device', None)
        try:
            latent = self.sd.encode_images(x[None])
        finally:
            # encode_images pulls an offloaded VAE onto the GPU; put it back
            if vae is not None and vae_device is not None and getattr(vae, 'device', None) != vae_device:
                vae.to(vae_device)
                torch.cuda.empty_cache()
        return latent_features(latent)

    def embed_dataset(self, items) -> List[Optional[np.ndarray]]:
        # the latents ai-toolkit already cached for training, read through its
        # own accessor; nothing is encoded here. Without cache_latents there
        # are none and the map only shows the samples.
        out = []
        missing = 0
        for item in items:
            try:
                latent = item.get_latent()
                if latent is None:
                    missing += 1
                    out.append(None)
                    continue
                out.append(latent_features(latent))
                # drops a disk-loaded latent again unless the dataset keeps them in memory
                item.cleanup_latent()
            except Exception as e:
                print(f"[training_insights] could not embed {item.path}: {e}")
                out.append(None)
        if missing:
            print(f"[training_insights] {missing} dataset images have no cached latent and are left off the "
                  f"dataset map (turn on cache_latents or cache_latents_to_disk to include them)")
        return out

    def embed_images(self, paths: List[str]) -> List[Optional[np.ndarray]]:
        out = []
        for p in paths:
            try:
                out.append(self._encode_image(Image.open(p)))
            except Exception as e:
                print(f"[training_insights] could not embed {p}: {e}")
                out.append(None)
        return out


class ClipEncoder:
    standardize = False

    def __init__(self, model_name: str, device: str = 'cpu'):
        self.name = model_name
        self.device = device
        self._model = None
        self._processor = None

    @torch.no_grad()
    def embed_images(self, paths: List[str]) -> List[Optional[np.ndarray]]:
        if self._model is None:
            from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
            self._processor = CLIPImageProcessor.from_pretrained(self.name)
            self._model = CLIPVisionModelWithProjection.from_pretrained(self.name).eval()
        dtype = torch.float16 if self.device.startswith('cuda') else torch.float32
        self._model.to(self.device, dtype=dtype)
        out: List[Optional[np.ndarray]] = []
        try:
            for start in range(0, len(paths), 16):
                images, ok = [], []
                for p in paths[start:start + 16]:
                    try:
                        images.append(Image.open(p).convert('RGB'))
                        ok.append(True)
                    except Exception:
                        ok.append(False)
                emb = iter([])
                if images:
                    pixels = self._processor(images=images, return_tensors='pt')['pixel_values']
                    emb = iter(self._model(pixel_values=pixels.to(self.device, dtype=dtype)).image_embeds.float().cpu().numpy())
                out.extend(next(emb) if good else None for good in ok)
        finally:
            if self.device != 'cpu':
                # hand the VRAM back to training between sample steps
                self._model.to('cpu')
                torch.cuda.empty_cache()
        return out

    def embed_dataset(self, items) -> List[Optional[np.ndarray]]:
        return self.embed_images([item.path for item in items])


# ---------------------------------------------------------------------------


class EmbeddingMap:
    def __init__(
        self,
        insights_dir: str,
        samples_dir: str,
        dataset_items: list,
        start_step: int,
        encoder,
        max_dataset_images: int = 1500,
    ):
        self.insights_dir = insights_dir
        self.samples_dir = samples_dir
        self.encoder = encoder
        os.makedirs(insights_dir, exist_ok=True)

        by_path = {}
        for item in dataset_items:
            if item.path.lower().endswith(IMAGE_EXTS):
                by_path.setdefault(item.path, item)
        paths = sorted(by_path)
        if len(paths) > max_dataset_images:
            keep = np.linspace(0, len(paths) - 1, max_dataset_images).round().astype(int)
            paths = [paths[i] for i in keep]
        self._pending_items = [by_path[p] for p in paths]
        # cache key: what was asked for. dataset_paths shrinks to those that had a latent
        self.requested_paths = paths
        self.dataset_paths = paths

        self.map_path = os.path.join(insights_dir, 'embedding_map.json')
        self.state_path = os.path.join(insights_dir, 'embedding_state.npz')

        # raw encoder features; embeddings are standardised + normalised from these
        self.dataset_raw: Optional[np.ndarray] = None
        self.dataset_emb: Optional[np.ndarray] = None
        self.feat_mu: Optional[np.ndarray] = None
        self.feat_sigma: Optional[np.ndarray] = None
        self.mean: Optional[np.ndarray] = None
        self.comps: Optional[np.ndarray] = None
        # prompt index -> embedding of the first sample we ever saw for it
        self.base_emb: Dict[int, np.ndarray] = {}
        self.samples: List[dict] = []
        self.metrics: List[dict] = []
        self._restore(start_step)

    # ------------------------------------------------------------------

    def _restore(self, start_step: int) -> None:
        if os.path.exists(self.state_path):
            try:
                state = np.load(self.state_path, allow_pickle=False)
                if list(state['dataset_paths']) == self.requested_paths and state['model'].item() == self.encoder.name:
                    self.dataset_paths = list(state['kept_paths'])
                    self.dataset_raw = state['dataset_raw']
                    if state['mean'].size:
                        self.feat_mu, self.feat_sigma = state['feat_mu'], state['feat_sigma']
                        self.mean, self.comps = state['mean'], state['comps']
                        self.dataset_emb = self._to_emb(self.dataset_raw)
                    for i, e in zip(state['base_idx'].tolist(), state['base_emb']):
                        self.base_emb[int(i)] = e
            except Exception as e:
                print(f"[training_insights] ignoring unreadable embedding cache: {e}")
        if os.path.exists(self.map_path) and self.mean is not None:
            try:
                with open(self.map_path) as f:
                    data = json.load(f)
                self.samples = [s for s in data.get('samples', []) if s['step'] <= start_step]
                self.metrics = [m for m in data.get('metrics', []) if m['step'] <= start_step]
            except Exception:
                pass

    def _save_state(self) -> None:
        base_idx = sorted(self.base_emb)
        empty = np.zeros(0, np.float32)
        np.savez(
            self.state_path,
            model=np.array(self.encoder.name),
            dataset_paths=np.array(self.requested_paths),
            kept_paths=np.array(self.dataset_paths),
            dataset_raw=self.dataset_raw,
            feat_mu=self.feat_mu if self.feat_mu is not None else empty,
            feat_sigma=self.feat_sigma if self.feat_sigma is not None else empty,
            mean=self.mean if self.mean is not None else empty,
            comps=self.comps if self.comps is not None else empty,
            base_idx=np.array(base_idx, dtype=np.int64),
            base_emb=np.stack([self.base_emb[i] for i in base_idx]) if base_idx
            else np.zeros((0, self.dataset_raw.shape[1]), np.float32),
        )

    def _to_emb(self, raw: np.ndarray) -> np.ndarray:
        if self.encoder.standardize:
            raw = (raw - self.feat_mu) / self.feat_sigma
        return _normalize(raw.astype(np.float32))

    def _duplicates(self, limit: int = 200) -> List[list]:
        """Pairs of near-identical training images [i, j, similarity]: the most
        common cause of memorisation. Same embeddings as the map, so free."""
        emb = self.dataset_emb
        if emb is None or len(emb) < 2:
            return []
        threshold = 0.97 if isinstance(self.encoder, LatentEncoder) else 0.95
        sim = emb @ emb.T
        i, j = np.where(np.triu(sim, k=1) > threshold)
        order = np.argsort(-sim[i, j])[:limit]
        return [[int(i[k]), int(j[k]), float(sim[i[k], j[k]])] for k in order]

    def _project(self, emb: np.ndarray) -> np.ndarray:
        return (emb - self.mean) @ self.comps.T

    # ------------------------------------------------------------------

    def update(self, step: int, controls: Optional[Set[int]] = None) -> dict:
        """Process the samples written for `step`. Returns metrics to log.
        controls: prompt indices without the trigger word."""
        controls = controls or set()
        files = sample_files(self.samples_dir, step)
        if not files:
            return {}

        sample_raw = self.encoder.embed_images([p for _, p in files])
        kept = [(f, r) for f, r in zip(files, sample_raw) if r is not None]
        if not kept:
            return {}
        dim = len(kept[0][1])
        kept = [(f, r) for f, r in kept if len(r) == dim]
        files = [f for f, _ in kept]
        sample_raw = np.stack([r for _, r in kept]).astype(np.float32)

        if self.dataset_raw is None:
            print(f"[training_insights] embedding {len(self._pending_items)} dataset images for the dataset map...")
            rows = self.encoder.embed_dataset(self._pending_items)
            good = [(p, r) for p, r in zip(self.dataset_paths, rows) if r is not None and len(r) == dim]
            self.dataset_paths = [p for p, _ in good]
            self.dataset_raw = np.stack([r for _, r in good]).astype(np.float32) if good \
                else np.zeros((0, dim), np.float32)
        self._pending_items = []

        if self.mean is None:
            # one-time fit: feature standardisation, then the 2D map axes
            fit_raw = np.concatenate([self.dataset_raw, sample_raw])
            self.feat_mu = fit_raw.mean(axis=0)
            self.feat_sigma = fit_raw.std(axis=0) + 1e-6
            fit = self._to_emb(fit_raw)
            self.mean = fit.mean(axis=0)
            _, _, vt = np.linalg.svd(fit - self.mean, full_matrices=False)
            comps = vt[:2]
            if comps.shape[0] < 2:
                comps = np.concatenate([comps, np.zeros((2 - comps.shape[0], fit.shape[1]), np.float32)])
            self.comps = comps.astype(np.float32)
            self.dataset_emb = self._to_emb(self.dataset_raw) if len(self.dataset_raw) else \
                np.zeros((0, dim), np.float32)

        sample_emb = self._to_emb(sample_raw)
        for (i, _), e in zip(files, sample_emb):
            self.base_emb.setdefault(i, e)
        self._save_state()

        # a restarted step overwrites its earlier entries
        self.samples = [s for s in self.samples if s['step'] != step]
        self.metrics = [m for m in self.metrics if m['step'] != step]

        logs = {}
        sim = sample_emb @ self.dataset_emb.T if len(self.dataset_emb) else None
        xy = self._project(sample_emb)
        for row, (i, path) in enumerate(files):
            entry = {
                'step': step,
                'prompt_idx': i,
                'path': path,
                'x': float(xy[row, 0]),
                'y': float(xy[row, 1]),
                'base_drift': float(1.0 - np.dot(sample_emb[row], self.base_emb[i])),
                'control': i in controls,
            }
            if sim is not None:
                j = int(sim[row].argmax())
                entry['nearest_dataset_idx'] = j
                entry['nearest_similarity'] = float(sim[row, j])
            self.samples.append(entry)

        if sim is not None:
            logs['insights/sample_dataset_similarity'] = float(sim.max(axis=1).mean())
        if len(sample_emb) > 1:
            pair = sample_emb @ sample_emb.T
            n = len(sample_emb)
            logs['insights/sample_diversity'] = float(1.0 - (pair.sum() - np.trace(pair)) / (n * (n - 1)))
        logs['insights/sample_drift_from_base'] = float(
            np.mean([s['base_drift'] for s in self.samples if s['step'] == step])
        )
        # concept bleed: prompts without the trigger word should keep looking like
        # the base model. Their drift relative to the trigger prompts' drift: ~0 =
        # the concept stays on the trigger, ~1 = everything changes the same way.
        now = [s for s in self.samples if s['step'] == step]
        control = [s['base_drift'] for s in now if s.get('control')]
        concept = [s['base_drift'] for s in now if not s.get('control')]
        if control and concept:
            logs['insights/control_drift'] = float(np.mean(control))
            logs['insights/concept_drift'] = float(np.mean(concept))
            if logs['insights/concept_drift'] > 1e-4:
                logs['insights/concept_bleed'] = logs['insights/control_drift'] / logs['insights/concept_drift']
        self.metrics.append({'step': step, **{k.split('/', 1)[1]: v for k, v in logs.items()}})
        self.metrics.sort(key=lambda m: m['step'])
        self.samples.sort(key=lambda s: (s['step'], s['prompt_idx']))

        dataset_xy = self._project(self.dataset_emb) if len(self.dataset_emb) else np.zeros((0, 2))
        _write_json(self.map_path, {
            'updated_at': time.time(),
            'model': self.encoder.name,
            'space': 'latent' if isinstance(self.encoder, LatentEncoder) else 'clip',
            'dataset': [
                {'path': p, 'x': float(x), 'y': float(y)}
                for p, (x, y) in zip(self.dataset_paths, dataset_xy[:, :2].tolist())
            ],
            'samples': self.samples,
            'duplicates': self._duplicates(),
            'metrics': self.metrics,
        })
        return logs
