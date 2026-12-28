"""Qwen3.5 (2B / 4B / 9B) image / video captioner: the Qwen3.8 captioner on the qwen35
arch from extensions_built_in/llm_models (same model stack, CUDA-graph decode, MTP
speculative decoding, caption grounding). Default weights: the ComfyUI int8 convrot 9B
file, kept in its quantization; the bf16 files are quantized to qtype on load."""

from .Qwen38Captioner import Qwen38CaptionConfig, Qwen38Captioner


class Qwen35Captioner(Qwen38Captioner):
    caption_config_class = Qwen38CaptionConfig
    llm_arch = "qwen35"
    llm_label = "Qwen3.5"

    @staticmethod
    def _llm_class():
        from extensions_built_in.llm_models.qwen35 import Qwen35LLM

        return Qwen35LLM
