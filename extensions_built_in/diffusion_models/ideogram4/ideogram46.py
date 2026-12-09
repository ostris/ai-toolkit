import os
from typing import TYPE_CHECKING, List, Optional

import huggingface_hub
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.config_modules import GenerateImageConfig, ModelConfig, NetworkConfig
from toolkit.lora_special import LoRASpecialNetwork

from toolkit.models.v2.vae.flux2_kl import AutoEncoder, convert_diffusers_state_dict
from transformers import AutoTokenizer

from .ideogram4 import HF_TOKEN, Ideogram4Model
from .src.checkpoints46 import (
    CONVROT_QTYPE,
    QWEN3_VL_8B_REPO,
    Ideogram46TextEncoder,
    resolve_hub_file,
    text_encoder_source,
    transformer_source,
    vae_source,
)
from .src.pipeline import pad_text_features, predict_velocity
from .src.pipeline46 import (
    MAX_REFERENCE_TOKENS,
    Ideogram46Pipeline,
    patchify_reference_latents,
    prepare_reference_image,
)
from .src.transformer import Ideogram4Config, Ideogram4Transformer2DModel

if TYPE_CHECKING:
    from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO

# the chat template's generation prompt, "<|im_start|>assistant\n"
GENERATION_PROMPT = "<|im_start|>assistant\n"


class Ideogram46Model(Ideogram4Model):
    """Ideogram 4.6: the Ideogram 4 backbone with reference-image conditioning.

    One model for text to image and editing: it edits when the dataset (or the
    sample) has control images and is plain text to image when it does not.
    """

    arch = "ideogram4.6"

    def __init__(
        self,
        device,
        model_config: ModelConfig,
        dtype="bf16",
        custom_pipeline=None,
        noise_scheduler=None,
        **kwargs,
    ):
        super().__init__(
            device, model_config, dtype, custom_pipeline, noise_scheduler, **kwargs
        )
        self.max_text_length = int(
            self.model_config.model_kwargs.get("max_text_length", 2048)
        )
        # references keep their own size/aspect and arrive as a list per sample
        self.has_multiple_control_images = True
        self.use_raw_control_images = True
        self.generation_prompt_length = 3

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _transformer_config(self, state_dict: dict) -> Ideogram4Config:
        return Ideogram4Transformer2DModel.aitk_config_from_state_dict(state_dict)

    def _load_transformer(self, base: str):
        qtype = self.model_config.qtype if self.model_config.quantize else None
        # the int8 file is kept only as it is: an accuracy recovery adapter
        # quantizes from full weights
        convrot8 = (
            qtype == CONVROT_QTYPE and not self.model_config.accuracy_recovery_adapter
        )
        path, base = transformer_source(
            base,
            convrot8=convrot8,
            hf_token=HF_TOKEN,
            status_fn=self.print_and_status_update,
        )
        if path is None:
            return super()._load_transformer(base)
        self.print_and_status_update("Loading transformer")
        self.print_and_status_update(f"  - transformer weights: {path}")
        transformer = Ideogram4Transformer2DModel.load_model(
            path, dtype=self.torch_dtype, qtype=qtype, quantize_on_load=False
        )
        self._rebuild_rope(transformer)
        return transformer

    def _load_text_encoder(self, base: str):
        te_kwargs = self.component_load_kwargs("te")
        te_path = self.model_config.model_kwargs.get("text_encoder_path")
        if te_path is None:
            te_path = text_encoder_source(
                base,
                convrot8=te_kwargs["qtype"] == CONVROT_QTYPE,
                hf_token=HF_TOKEN,
                status_fn=self.print_and_status_update,
            )
        if te_path is None or not te_path.endswith(".safetensors"):
            return super()._load_text_encoder(base)
        te_path = resolve_hub_file(
            te_path, hf_token=HF_TOKEN, status_fn=self.print_and_status_update
        )
        self.print_and_status_update(f"Loading Qwen3-VL text encoder from {te_path}")
        tokenizer = AutoTokenizer.from_pretrained(QWEN3_VL_8B_REPO, token=HF_TOKEN)
        text_encoder = Ideogram46TextEncoder.load_model(
            te_path,
            dtype=te_kwargs["dtype"],
            config_path=QWEN3_VL_8B_REPO,
            subfolder="",
            qtype=te_kwargs["qtype"],
            quantize_on_load=False,
            use_comfy_weights=False,
        )
        text_encoder.eval()
        text_encoder.requires_grad_(False)
        return tokenizer, text_encoder

    def _load_vae(self, base: str):
        path = self.model_config.vae_path
        if path is None:
            path, base = vae_source(
                base, hf_token=HF_TOKEN, status_fn=self.print_and_status_update
            )
            if path is None:
                return super()._load_vae(base)
        elif not os.path.exists(path):
            path = resolve_hub_file(
                path, hf_token=HF_TOKEN, status_fn=self.print_and_status_update
            )
        self.print_and_status_update(f"Loading VAE from {path}")
        state_dict = load_file(path)
        if any(k.startswith("encoder.down_blocks.") for k in state_dict):
            state_dict = convert_diffusers_state_dict(state_dict)
        vae = AutoEncoder.load_from_state_dict(state_dict, self.vae_torch_dtype)
        vae.to(self.vae_device_torch, dtype=self.torch_dtype)
        return vae.eval().requires_grad_(False)

    def _post_load_transformer(self, transformer: Ideogram4Transformer2DModel):
        load_kwargs = self.component_load_kwargs("transformer")
        if self.model_config.assistant_lora_path is None:
            transformer.aitk_post_load(**load_kwargs)
            return
        # the adapter stays a live LoRA on the quantized linears, attached
        # after quantization (it must wrap the quantized forward) and
        # before layer offloading (the offloader routes through it)
        offload = load_kwargs.pop("offload", 0.0)
        transformer.aitk_post_load(offload=0.0, **load_kwargs)
        self.load_training_adapter(transformer)
        if offload and offload > 0:
            from toolkit.memory_management import MemoryManager

            MemoryManager.attach(
                transformer,
                torch.device(load_kwargs["quantize_device"]),
                offload_percent=offload,
                ignore_modules=list(transformer.get_offload_ignore_modules() or []),
            )

    def load_training_adapter(self, transformer: Ideogram4Transformer2DModel):
        """Attach the training adapter (a LoRA on the DiT) as a live assistant:
        on at 1.0 while training, off while sampling so samples show the
        distilled model. It is never merged: the weights may be int8."""
        self.print_and_status_update("Loading assistant LoRA")
        lora_path = self.model_config.assistant_lora_path
        if not os.path.exists(lora_path):
            # assume it is a hub path
            lora_splits = lora_path.split("/")
            if len(lora_splits) != 3:
                raise ValueError(
                    f"Assistant LoRA path {lora_path} is not a valid local path or hub path."
                )
            repo_id = "/".join(lora_splits[:2])
            filename = lora_splits[2]
            try:
                lora_path = huggingface_hub.hf_hub_download(repo_id=repo_id, filename=filename)
                self.model_config.assistant_lora_path = lora_path
            except Exception as e:
                raise ValueError(f"Failed to download assistant LoRA from {lora_path}: {e}")
        lora_state_dict = load_file(lora_path)
        dim_key = next(
            k for k in lora_state_dict if k.endswith(("lora_A.weight", "lora_down.weight"))
        )
        dim = int(lora_state_dict[dim_key].shape[0])
        lora_state_dict = {
            key.replace("diffusion_model.", "transformer."): value
            for key, value in lora_state_dict.items()
        }
        # blocks only, unless the file also adapts layers outside them
        transformer_only = all(
            key.startswith("transformer.layers.") for key in lora_state_dict
        )

        network_config = NetworkConfig(
            type="lora", linear=dim, linear_alpha=dim, transformer_only=transformer_only
        )
        LoRASpecialNetwork.LORA_PREFIX_UNET = "lora_transformer"
        network = LoRASpecialNetwork(
            text_encoder=None,
            unet=transformer,
            lora_dim=network_config.linear,
            multiplier=1.0,
            alpha=network_config.linear_alpha,
            train_unet=True,
            train_text_encoder=False,
            network_config=network_config,
            network_type=network_config.type,
            transformer_only=network_config.transformer_only,
            is_transformer=True,
            target_lin_modules=self.target_lora_modules,
            is_assistant_adapter=True,
            is_ara=True,
            # transformer_only filters to the block list only through the holder
            base_model=self,
        )
        network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
        network.force_to(self.device_torch, dtype=self.torch_dtype)
        network.eval()
        network.requires_grad_(False)
        network._update_torch_multiplier()
        network.load_weights(lora_state_dict)
        self.assistant_lora: LoRASpecialNetwork = network
        self.assistant_lora.multiplier = 1.0
        self.assistant_lora.is_active = True
        self.invert_assistant_lora = False

    def load_model(self):
        super().load_model()
        self.generation_prompt_length = len(
            self.tokenizer(GENERATION_PROMPT, add_special_tokens=False)["input_ids"]
        )
        self.pipeline = Ideogram46Pipeline(self)

    # ------------------------------------------------------------------
    # Reference images
    # ------------------------------------------------------------------
    @property
    def match_target_res(self) -> bool:
        """References are scaled to the target's pixel area (own aspect kept).
        model_kwargs.match_target_res: false -> control_image_max_pixels cap only."""
        return bool(self.model_config.model_kwargs.get("match_target_res", True))

    @property
    def control_image_max_pixels(self) -> int:
        return int(
            self.model_config.model_kwargs.get("control_image_max_pixels", 1024 * 1024)
        )

    def _normalize_control_images(self, control_images, batch_size: int) -> List[List]:
        """Any of the shapes the toolkit hands over -> one list per batch item:
        a `(B, C, H, W)` batch tensor, a `(B, N, C, H, W)` multi-reference
        tensor, or a per-sample list of lists."""
        if control_images is None:
            return [[] for _ in range(batch_size)]
        if isinstance(control_images, torch.Tensor):
            if control_images.dim() == 5:
                control_images = [list(sample) for sample in control_images]
            else:
                control_images = [[sample] for sample in control_images]
        elif len(control_images) > 0 and not isinstance(control_images[0], list):
            control_images = [list(control_images)]
        if len(control_images) != batch_size:
            raise ValueError(
                f"got {len(control_images)} control image sets for {batch_size} samples"
            )
        return control_images

    @torch.no_grad()
    def encode_reference_images(
        self, control_images: List[List[torch.Tensor]], target_pixels: int
    ):
        """Per-sample lists of `(C, H, W)` / `(1, C, H, W)` images in [0, 1] ->
        per-sample reference tokens `(N_i, 512)` and their token grids."""
        match = self.match_target_res
        budget = target_pixels if match else self.control_image_max_pixels
        ref_tokens, ref_grids = [], []
        for sample in control_images:
            tokens, grids = [], []
            for image in sample:
                if image.dim() == 3:
                    image = image.unsqueeze(0)
                image = prepare_reference_image(
                    image[:, :3].to(self.vae_device_torch), budget, match=match
                )
                latent = self.encode_images(image * 2 - 1)
                z, grid = patchify_reference_latents(latent.float())
                tokens.append(z)
                grids.append(grid)
            if tokens:
                tokens = torch.cat(tokens, dim=0)
                if tokens.shape[0] > MAX_REFERENCE_TOKENS:
                    raise ValueError(
                        f"reference images need {tokens.shape[0]} tokens, more than "
                        f"the model's {MAX_REFERENCE_TOKENS}; lower "
                        "model_kwargs.control_image_max_pixels or use fewer references"
                    )
            ref_tokens.append(tokens if grids else None)
            ref_grids.append(grids)
        if not any(ref_grids):
            return None, None
        return ref_tokens, ref_grids

    def text_features_for_references(
        self, embeds: AdvancedPromptEmbeds, ref_tokens
    ) -> List[torch.Tensor]:
        """Prompts are encoded with the generation prompt, which the model only
        sees without references. The language model is causal, so dropping
        those trailing tokens gives exactly the features of a prompt encoded
        without it."""
        features = list(embeds.text_embeds)
        if ref_tokens is None:
            return features
        drop = self.generation_prompt_length
        return [
            f[:-drop] if r is not None and f.shape[0] > drop else f
            for f, r in zip(features, ref_tokens)
        ]

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def get_generation_pipeline(self):
        return Ideogram46Pipeline(self)

    def generate_single_image(
        self,
        pipeline: Ideogram46Pipeline,
        gen_config: GenerateImageConfig,
        conditional_embeds: AdvancedPromptEmbeds,
        unconditional_embeds: AdvancedPromptEmbeds,
        generator: torch.Generator,
        extra: dict,
    ):
        if self.model.device == torch.device("cpu"):
            self.model.to(self.device_torch)

        sc = self.get_bucket_divisibility()
        gen_config.width = int(gen_config.width // sc * sc)
        gen_config.height = int(gen_config.height // sc * sc)

        # ctrl_img_1 defaults to ctrl_img, so the same path can show up twice
        paths = []
        for path in (
            gen_config.ctrl_img,
            gen_config.ctrl_img_1,
            gen_config.ctrl_img_2,
            gen_config.ctrl_img_3,
        ):
            if path is not None and path not in paths:
                paths.append(path)

        ref_tokens, ref_grids = None, None
        if paths:
            images = [
                torch.from_numpy(
                    np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
                ).permute(2, 0, 1)
                for path in paths
            ]
            ref_tokens, ref_grids = self.encode_reference_images(
                [images], gen_config.width * gen_config.height
            )

        return pipeline(
            conditional_embeds=conditional_embeds,
            unconditional_embeds=unconditional_embeds,
            height=gen_config.height,
            width=gen_config.width,
            num_inference_steps=gen_config.num_inference_steps,
            guidance_scale=gen_config.guidance_scale,
            latents=gen_config.latents,
            generator=generator,
            ref_tokens=ref_tokens,
            ref_grids=ref_grids,
        )[0]

    # ------------------------------------------------------------------
    # Training hooks
    # ------------------------------------------------------------------
    def condition_noisy_latents(
        self, latents: torch.Tensor, batch: "DataLoaderBatchDTO"
    ):
        # reference latents join the sequence in get_noise_prediction, clean
        return latents.detach()

    def get_noise_prediction(
        self,
        latent_model_input: torch.Tensor,  # (B, 128, gh, gw)
        timestep: torch.Tensor,  # 0 to 1000 scale
        text_embeddings: AdvancedPromptEmbeds,
        batch: "DataLoaderBatchDTO" = None,
        **kwargs,
    ):
        if self.model.device == torch.device("cpu"):
            self.model.to(self.device_torch)
        batch_size, _, gh, gw = latent_model_input.shape

        t01 = timestep.to(self.device_torch, dtype=torch.float32) / 1000.0
        if t01.dim() == 0:
            t01 = t01.unsqueeze(0)
        if t01.shape[0] != batch_size:
            t01 = t01.expand(batch_size)

        ref_tokens, ref_grids = None, None
        if batch is not None:
            control = batch.control_tensor_list
            if control is None:
                control = batch.control_tensor
            if control is not None:
                pixels_per_token = self.vae_scale_factor * self.patch_size
                ref_tokens, ref_grids = self.encode_reference_images(
                    self._normalize_control_images(control, batch_size),
                    gh * pixels_per_token * gw * pixels_per_token,
                )

        # Pad the per-sample caption features to the batch max here.
        llm_features, text_mask = pad_text_features(
            self.text_features_for_references(text_embeddings, ref_tokens),
            self.device_torch,
            self.torch_dtype,
        )

        return predict_velocity(
            self.transformer,
            latent_model_input.to(self.device_torch),
            t01,
            llm_features,
            text_mask,
            ref_tokens=ref_tokens,
            ref_grids=ref_grids,
        )

    def get_base_model_version(self):
        return "ideogram4.6"
