"""Qwen4-35B-A3B image / video captioner on the qwen4 arch from
extensions_built_in/llm_models: our W4A8 single file (codebook linears and MoE expert
banks), CUDA-graph decode and optional MTP speculative decoding. Everything else
(worker threads, grounding pass, LoRA sidechains) is the Qwen3.8 captioner."""

from collections import OrderedDict

from .Qwen38Captioner import MAX_THINKING_TOKENS, Qwen38CaptionConfig, Qwen38Captioner


class Qwen4CaptionConfig(Qwen38CaptionConfig):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # chat-template reasoning level when thinking is on (xhigh | high | low)
        self.reasoning_effort = kwargs.get("reasoning_effort", None) or None
        self.mtp_depth = int(kwargs.get("mtp_depth", 2))


class Qwen4Captioner(Qwen38Captioner):
    caption_config_class = Qwen4CaptionConfig

    def __init__(self, process_id: int, job, config: OrderedDict, **kwargs):
        super(Qwen4Captioner, self).__init__(process_id, job, config, **kwargs)

    def load_model(self):
        from toolkit.config_modules import ModelConfig
        from extensions_built_in.llm_models.qwen4 import Qwen4LLM

        cc = self.caption_config
        if cc.low_vram:
            print("[AITK] low_vram: the Qwen4 n-gram table stays in system RAM (~20 GB), the rest on the GPU.")
        model_config = ModelConfig(
            arch="qwen4",
            name_or_path=cc.model_name_or_path,
            quantize=cc.quantize,
            qtype=cc.qtype,
            model_kwargs={
                "instruction": cc.caption_prompt,
                "system_prompt": cc.system_prompt,
                "enable_thinking": cc.thinking,
                "reasoning_effort": cc.reasoning_effort,
                "max_pixels": cc.max_res * cc.max_res,
                "max_new_tokens": cc.max_new_tokens + (MAX_THINKING_TOKENS if cc.thinking else 0),
                "mtp_depth": cc.mtp_depth if cc.mtp else 0,
                "cuda_graph": cc.cuda_graph,
                "video_fps": cc.video_fps,
                "ngram_device": "cpu" if cc.low_vram else None,
            },
        )
        llm = Qwen4LLM(self.device_torch, model_config, dtype=cc.dtype)
        llm.add_status_update_hook(lambda s: self.update_status("running", s))
        llm.load_model()
        self.llm = llm
        # LoRA sidechains and the stop/compile machinery key off self.model
        self.model = llm.model
        self.processor = llm.processor
        mode = f"MTP depth {cc.mtp_depth}" if cc.mtp else "plain decode"
        print(f"[AITK] Qwen4 ready: {mode}, cuda graphs {'on' if cc.cuda_graph else 'off'}")
