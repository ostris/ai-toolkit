"""Muse Glimmer 1.5 30B image / video captioner: the Qwen3.8 captioner's loop on the
muse_glimmer arch from extensions_built_in/llm_models (ComfyUI W4A8 weights kept in their
quantization, CUDA-graph decode, DFlash speculative decoding). The mtp options drive the
DFlash drafter: mtp_depth is the number of tokens it proposes per step."""

from .Qwen38Captioner import Qwen38CaptionConfig, Qwen38Captioner


class MuseGlimmerCaptionConfig(Qwen38CaptionConfig):
    def __init__(self, **kwargs):
        from extensions_built_in.llm_models.muse_glimmer import DEFAULT_DRAFT_DEPTH

        kwargs.setdefault("mtp_depth", DEFAULT_DRAFT_DEPTH)
        super().__init__(**kwargs)


class MuseGlimmerCaptioner(Qwen38Captioner):
    caption_config_class = MuseGlimmerCaptionConfig
    llm_arch = "muse_glimmer"
    llm_label = "Muse Glimmer 1.5"

    @staticmethod
    def _llm_class():
        from extensions_built_in.llm_models.muse_glimmer import MuseGlimmerLLM

        return MuseGlimmerLLM
