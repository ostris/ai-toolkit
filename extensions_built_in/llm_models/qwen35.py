"""Qwen3.5 (dense 0.8B / 2B / 4B / 9B) as a trainable text-generation model (arch ``qwen35``).

Same architecture as Qwen3.8 (hybrid Gated DeltaNet + gated attention text stack,
Qwen3.5 vision tower, MTP draft head), so this is the qwen38 arch with other weights:
same training path, LoRA keys, sampling, CUDA-graph decode and MTP speculative
decoding (see qwen38.py for the model_kwargs).

Weights: the ComfyUI files in Comfy-Org/Qwen3.5/text_encoders
  qwen3.5_9b_int8_convrot   int8 convrot layers kept as-is (default)
  qwen3.5_9b_w4a8_gptq      W4A8 codebook layers kept as-is
  qwen3.5_{2b,4b,9b}_bf16   bf16; quantized on load when quantize is set
or an HF repo / dir (Qwen/Qwen3.5-9B, ...). Config and processor come from the
Qwen/Qwen3.5-* repo whose text stack matches the checkpoint's tensor shapes
(model.extras_name_or_path overrides). 0.8B-4B tie lm_head to the embedding table.

Training takes a batch (train.batch_size > 1) of media with the same number of media
tokens, which a bucket's images have; the captions can differ in length.
"""

import json
import os
import struct
from typing import Optional

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from toolkit.dto import DTO
from toolkit.print import print_acc

from .qwen38 import KIND_IMAGE, KIND_VIDEO, Qwen38LLM
from .src.qwen38_model import build_sequence_embeds

DEFAULT_CHECKPOINT = "Comfy-Org/Qwen3.5/text_encoders/qwen3.5_9b_int8_convrot.safetensors"

# (hidden_size, num_hidden_layers) of the text stack -> config / processor repo
SIZE_REPOS = {
    (1024, 24): "Qwen/Qwen3.5-0.8B",
    (2048, 24): "Qwen/Qwen3.5-2B",
    (2560, 32): "Qwen/Qwen3.5-4B",
    (4096, 32): "Qwen/Qwen3.5-9B",
}
EMBED_KEY = "model.language_model.embed_tokens.weight"
LAYER_PREFIX = "model.language_model.layers."


def _text_stack_shape(path: str):
    """(hidden_size, num_hidden_layers) from a single file's safetensors header."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    if EMBED_KEY not in header:
        raise ValueError(f"{os.path.basename(path)} has no {EMBED_KEY}; not a Qwen3.5 checkpoint")
    hidden = int(header[EMBED_KEY]["shape"][1])
    layers = 1 + max(int(k[len(LAYER_PREFIX) :].split(".")[0]) for k in header if k.startswith(LAYER_PREFIX))
    return hidden, layers


class Qwen35LLM(Qwen38LLM):
    arch = "qwen35"
    model_label = "Qwen3.5"
    default_checkpoint = DEFAULT_CHECKPOINT
    base_repo = SIZE_REPOS[(4096, 32)]

    def _config_source(self, ckpt: Optional[str] = None) -> str:
        extras = self.model_config.extras_name_or_path
        if extras and extras != self.model_config.name_or_path and not extras.endswith(".safetensors"):
            return extras
        if ckpt is None:
            return self.base_repo
        shape = _text_stack_shape(ckpt)
        if shape not in SIZE_REPOS:
            raise ValueError(
                f"No Qwen3.5 config for a text stack of hidden size {shape[0]} and {shape[1]} layers "
                f"({os.path.basename(ckpt)}); set model.extras_name_or_path to the matching HF repo"
            )
        return SIZE_REPOS[shape]

    @torch.no_grad()
    def encode_images(self, image_list: torch.Tensor, device=None, dtype=None):
        """One item as the parent takes it, or a batch of same-sized items."""
        if image_list.shape[0] == 1:
            return super().encode_images(image_list, device, dtype)
        return DTO.cat([super(Qwen35LLM, self).encode_images(image_list[i : i + 1], device, dtype) for i in range(image_list.shape[0])])

    def get_llm_loss(self, batch) -> torch.Tensor:
        """Next-token cross-entropy on the captions of a batch, mean over its caption
        tokens. A shorter sequence is padded on the right with a real token: the text
        stack is causal and everything else in it is per token, so the padding changes
        no real token and needs no mask. The loss reads only the caption positions."""
        model = self.model
        if model.device == torch.device("cpu"):
            model.to(self.device_torch)
        lat = batch.latents
        if not isinstance(lat, DTO) or lat.get("media_ids") is None:
            if batch.tensor is None:
                raise ValueError(f"{self.arch} got a batch with neither media tensors nor cached embeddings")
            lat = self.encode_images(batch.tensor)
        captions = batch.get_caption_list()
        rows = []
        for i in range(lat.shape[0]):
            ids, types, start = self._sequence(lat.get("media_ids")[i].long(), lat.get("media_types")[i].long(), captions[i])
            rows.append((ids, types, start))
        length = max(ids.shape[0] for ids, _, _ in rows)
        embeds, positions = [], []
        for i, (ids, types, _) in enumerate(rows):
            pad = length - ids.shape[0]
            # all-zero rows would not survive the int8 activation scale: pad with a token
            ids = F.pad(ids, (0, pad), value=self._eos_ids[-1])
            types = F.pad(types, (0, pad))
            kind = int(lat.get("kind")[i])
            grid = torch.tensor([lat.get("grid_thw")[i].tolist()], device=ids.device)
            media = lat.tensor[i].to(self.device_torch, self.torch_dtype)
            embeds.append(build_sequence_embeds(model, ids, media, [self._placeholder[kind]]))
            position_ids, _ = model.get_rope_index(
                ids, types, image_grid_thw=grid if kind == KIND_IMAGE else None, video_grid_thw=grid if kind == KIND_VIDEO else None
            )
            positions.append(position_ids)
        hidden = model.forward_hidden(torch.cat(embeds, dim=0), torch.cat(positions, dim=1))
        hidden = torch.cat([hidden[i, start - 1 : ids.shape[0] - 1] for i, (ids, _, start) in enumerate(rows)])
        targets = torch.cat([ids[start:] for ids, _, start in rows])
        lm_head = model.lm_head

        def chunk_ce(h, t):
            return F.cross_entropy(lm_head(h).float(), t, reduction="sum")

        total = hidden.new_zeros((), dtype=torch.float32)
        for s0 in range(0, targets.shape[0], self.loss_chunk):
            h, t = hidden[s0 : s0 + self.loss_chunk], targets[s0 : s0 + self.loss_chunk]
            if torch.is_grad_enabled():
                total = total + torch.utils.checkpoint.checkpoint(chunk_ce, h, t, use_reentrant=False)
            else:
                total = total + chunk_ce(h, t)
        ce = total / targets.shape[0]
        if self.debug:
            print_acc(
                f"{self.arch}: batch {len(rows)} seq {length} target {targets.shape[0]} ce {ce.item():.4f} "
                f"peak {torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0:.1f} GB"
            )
        self.additional_loss_logs = {"loss/ce": ce.detach().float().item()}
        return ce
