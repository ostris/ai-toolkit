"""SenseNova sampling (training previews / inference engine).

Matches the vendor's t2i / it2i generate: sigmas shift * s / (1 + (shift - 1)
* s) over linspace(1, 0, steps + 1) (shift 3), noise std scaled by
resolution, Euler on the velocity derived from the predicted clean image with
the denominator clamped at t_eps, CFG on that velocity (4.0). Edit references
condition both passes; the negative is the references alone. The prefix
keys / values are computed once per prompt and reused by every step.
"""

from typing import List, Optional

import torch
from PIL import Image

from toolkit.sample_sigmas import sigmas_with_terminal

DEFAULT_GUIDANCE = 4.0
DEFAULT_STEPS = 50
DEFAULT_SHIFT = 3.0


def sensenova_sigmas(num_steps: int, shift: float = DEFAULT_SHIFT) -> torch.Tensor:
    s = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64)
    return (shift * s / (1 + (shift - 1) * s)).float()


class _GraphedForward:
    """One generation forward captured as a CUDA graph and replayed every step:
    shapes and the prefix are fixed for one image, and at small sizes the
    eager step is launch bound (several hundred small kernels per layer)."""

    def __init__(self, transformer, x, t, prefix):
        self.x = x.contiguous().clone()
        self.t = t.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # warmup outside the capture: triton autotune, lazy cuBLAS / mask init
            transformer(self.x, self.t, prefix)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = transformer(self.x, self.t, prefix)

    def __call__(self, x, t):
        self.x.copy_(x)
        self.t.copy_(t)
        self.graph.replay()
        return self.out


class SenseNovaPipeline:
    """Lightweight sampler used by ai-toolkit's preview generation."""

    def __init__(self, model):
        # the SenseNovaModel holder: transformer, prefix encoder, decode
        self.model = model

    @property
    def device(self):
        return self.model.device_torch

    def to(self, *args, **kwargs):
        return self

    def set_progress_bar_config(self, **kwargs):
        pass

    @torch.no_grad()
    def __call__(
        self,
        conditional_embeds,
        unconditional_embeds,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = DEFAULT_STEPS,
        guidance_scale: float = DEFAULT_GUIDANCE,
        latents: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        references: Optional[List[torch.Tensor]] = None,
        sigmas: Optional[List[float]] = None,
        shift: float = DEFAULT_SHIFT,
        **kwargs,
    ):
        model = self.model
        device = model.device_torch
        transformer = model.transformer
        p = transformer.params
        t_eps = p.t_eps

        do_cfg = unconditional_embeds is not None and guidance_scale > 1.0
        # cond (+ uncond) as one batch: one prefix pass, one forward per step
        items = [(conditional_embeds.text_embeds[0], references)]
        if do_cfg:
            items.append((unconditional_embeds.text_embeds[0], references))
        prefix = model.build_prefix(items)

        if latents is None:
            latents = torch.randn(
                (1, 3, height, width),
                generator=generator,
                device=generator.device if generator is not None else device,
                dtype=torch.float32,
            )
        scale = model.noise_scale_for(height, width)
        latents = latents.to(device, torch.float32) * scale

        if sigmas is not None:
            sigmas = torch.tensor(sigmas_with_terminal(sigmas), dtype=torch.float32)
        else:
            sigmas = sensenova_sigmas(num_inference_steps, shift)
        sigmas = sigmas.to(device)
        num_inference_steps = len(sigmas) - 1

        forward = lambda x, t: transformer(x, t, prefix)
        # offloaded modules move weights per layer: never capture those
        if (
            model.use_cuda_graphs
            and torch.device(device).type == "cuda"
            and not hasattr(transformer, "_memory_manager")
            and num_inference_steps > 1
        ):
            try:
                x0 = latents.to(transformer.dtype).expand(len(items), -1, -1, -1)
                forward = _GraphedForward(transformer, x0, (1.0 - sigmas[0]).reshape(1), prefix)
            except Exception as e:
                print(f"SenseNova: CUDA graph capture failed, sampling eagerly ({e})")

        for step_index in range(num_inference_steps):
            sigma, sigma_next = sigmas[step_index], sigmas[step_index + 1]
            t = (1.0 - sigma).reshape(1)
            x = latents.to(transformer.dtype).expand(len(items), -1, -1, -1)
            denom = sigma.clamp_min(t_eps)
            # toolkit direction: velocity = noise - clean
            velocity = (latents - forward(x, t).float()) / denom
            if do_cfg:
                velocity, velocity_uncond = velocity.chunk(2)
                velocity = velocity_uncond + guidance_scale * (velocity - velocity_uncond)
            if getattr(model, "sample_step_hook", None) is not None:
                model._emit_sample_step(
                    latents - sigma * velocity, step_index, num_inference_steps
                )
            latents = latents + (sigma_next - sigma) * velocity

        images = latents.float().clamp(-1.0, 1.0)
        images = ((images + 1.0) * 127.5).round().to(torch.uint8)
        images = images.permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(arr) for arr in images]
