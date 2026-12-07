"""Qwen3.8-27B image / video captioner on the qwen38 arch from
extensions_built_in/llm_models: ComfyUI W4A8 weights kept in their quantization,
custom DeltaNet + attention stack, CUDA-graph decode and optional MTP speculative
decoding. LoRAs trained with the qwen38 arch attach as sidechains (BaseCaptioner).
Text only in the output; audio files are not captioned (use Qwen2.5/3-Omni).
caption_grounding: a second pass per image locates the caption's words and the file
becomes the JSON of toolkit/caption_grounding.py. With grounding_caption_extension the
caption is not written but read from the file's existing caption with that extension."""

from collections import OrderedDict

import concurrent.futures
import os
import traceback
from collections import deque

import torch

from toolkit.caption_grounding import build_grounding_prompt, caption_from_file_text, format_grounding_caption, parse_grounding_response

from .BaseCaptioner import BaseCaptioner, CaptionConfig
import logging
import warnings

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
# reasoning budget on top of max_new_tokens when thinking is on
MAX_THINKING_TOKENS = 4096
# answer budget of the grounding pass (about 40 tokens per box)
GROUNDING_MAX_NEW_TOKENS = 1024


class Qwen38CaptionConfig(CaptionConfig):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # MTP speculative decoding (draft depth tokens per step, verified in one pass)
        self.mtp = bool(kwargs.get("mtp", True))
        self.mtp_depth = int(kwargs.get("mtp_depth", 3))
        # capture the decode step as a CUDA graph (off = eager, for debugging)
        self.cuda_graph = bool(kwargs.get("cuda_graph", True))
        # vision tower on dequantized bf16 weights (int8 activations drift image embeddings ~6%)
        self.vision_bf16 = bool(kwargs.get("vision_bf16", True))
        # frames per second sampled from videos
        self.video_fps = float(kwargs.get("video_fps", 2))
        self.system_prompt = kwargs.get("system_prompt", None) or None
        # second pass per image: where the caption's words are (toolkit/caption_grounding.py)
        self.caption_grounding = bool(kwargs.get("caption_grounding", False))
        # ground the existing caption file with this extension instead of writing a caption
        self.grounding_caption_extension = str(kwargs.get("grounding_caption_extension", None) or "").strip().lstrip(".") or None


class Qwen38Captioner(BaseCaptioner):
    caption_config_class = Qwen38CaptionConfig
    # subclasses (other Qwen3.5-family archs) override these
    llm_arch = "qwen38"
    llm_label = "Qwen3.8"

    @staticmethod
    def _llm_class():
        from extensions_built_in.llm_models.qwen38 import Qwen38LLM

        return Qwen38LLM

    def __init__(self, process_id: int, job, config: OrderedDict, **kwargs):
        super(Qwen38Captioner, self).__init__(process_id, job, config, **kwargs)
        self.llm = None

    def load_model(self):
        from toolkit.config_modules import ModelConfig

        cc = self.caption_config
        if cc.low_vram:
            print(f"[AITK] low_vram has no effect for {self.llm_label} (the weights stay resident).")
        model_config = ModelConfig(
            arch=self.llm_arch,
            name_or_path=cc.model_name_or_path,
            quantize=cc.quantize,
            qtype=cc.qtype,
            model_kwargs={
                "instruction": cc.caption_prompt,
                "system_prompt": cc.system_prompt,
                "enable_thinking": cc.thinking,
                "max_pixels": cc.max_res * cc.max_res,
                "max_new_tokens": cc.max_new_tokens + (MAX_THINKING_TOKENS if cc.thinking else 0),
                "mtp_depth": cc.mtp_depth if cc.mtp else 0,
                "cuda_graph": cc.cuda_graph,
                "vision_bf16": cc.vision_bf16,
                "video_fps": cc.video_fps,
            },
        )
        llm = self._llm_class()(self.device_torch, model_config, dtype=cc.dtype)
        llm.add_status_update_hook(lambda s: self.update_status("running", s))
        llm.load_model()
        self.llm = llm
        # LoRA sidechains and the stop/compile machinery key off self.model
        self.model = llm.model
        self.processor = llm.processor
        mode = f"MTP depth {cc.mtp_depth}" if cc.mtp else "plain decode"
        print(f"[AITK] {self.llm_label} ready: {mode}, cuda graphs {'on' if cc.cuda_graph else 'off'}")

    def maybe_compile_models(self):
        # the decode step is already a captured CUDA graph; torch.compile would only
        # re-trace the custom stack
        return

    @staticmethod
    def _is_image_file(file_path: str) -> bool:
        return os.path.splitext(file_path)[1].lower().lstrip(".") in IMAGE_EXTENSIONS

    def _prep_media(self, file_path: str) -> dict:
        """CPU side of one file (image decode / frame extraction, processor); runs in a
        worker thread ahead of the GPU."""
        existing = self._existing_caption(file_path)
        if existing:
            from extensions_built_in.llm_models.qwen38 import KIND_IMAGE, _media_kind

            # only images are located: anything else keeps its caption and never reaches the GPU
            if _media_kind(file_path) != KIND_IMAGE:
                return {"file": file_path, "caption": existing, "inputs": None}
            item = self._grounding_inputs(file_path, existing)
            item["caption"] = existing
        else:
            item = self.llm.prepare_caption_inputs(file_path, self.resolve_prompt(self.caption_config.caption_prompt, file_path))
        item["file"] = file_path
        return item

    def _existing_caption(self, file_path: str) -> str:
        """The caption to ground instead of writing one: the file's caption with
        grounding_caption_extension, or "" (not asked for, no such file, empty)."""
        cc = self.caption_config
        if not (cc.caption_grounding and cc.grounding_caption_extension):
            return ""
        try:
            with open(f"{os.path.splitext(file_path)[0]}.{cc.grounding_caption_extension}", "r", encoding="utf-8") as f:
                return caption_from_file_text(f.read())
        except OSError:
            return ""

    def _grounding_inputs(self, file_path: str, caption: str) -> dict:
        # the user's system prompt is written for captions, not for this question
        return self.llm.prepare_caption_inputs(file_path, build_grounding_prompt(caption), use_system_prompt=False)

    def _generate(self, item: dict) -> str:
        if item.get("caption"):
            # an existing caption: the prepared inputs are already the grounding question
            masks = self._locate(item, item["caption"]) if item["inputs"] is not None else []
            return format_grounding_caption(item["caption"], masks)
        out_ids = self.llm.generate_from_inputs(item)
        caption = self.llm.decode_text(out_ids)
        if self.caption_config.caption_grounding:
            return self._ground(item, caption)
        return caption

    def _locate(self, prepared: dict, caption: str) -> list:
        """The masks of a caption from inputs that ask the grounding question."""
        budget = GROUNDING_MAX_NEW_TOKENS + (MAX_THINKING_TOKENS if self.caption_config.thinking else 0)
        answer = self.llm.decode_text(self.llm.generate_from_inputs(prepared, max_new_tokens=budget))
        return parse_grounding_response(answer, caption)

    def _ground(self, item: dict, caption: str) -> str:
        """The grounding JSON for a caption just written: the model is asked again, about
        the same image, where the caption's words are. Videos get no masks."""
        from extensions_built_in.llm_models.qwen38 import KIND_IMAGE

        masks = []
        if caption and item["kind"] == KIND_IMAGE:
            masks = self._locate(self._grounding_inputs(item["file"], caption), caption)
        return format_grounding_caption(caption, masks)

    def run_caption_loop(self):
        """Worker threads preprocess files ahead of the GPU; generation runs one file
        at a time on the main thread (the decode step is weight-bandwidth bound and
        CUDA-graphed, so there is no CPU slack to hide)."""
        import tqdm as tqdm_mod

        pbar = tqdm_mod.tqdm(total=len(self.file_paths), desc="Captioning files", unit="file", smoothing=0.9)

        def finish(file_path, caption):
            if caption is not None:
                self.save_caption_for_file(file_path, caption)
            self.step_num += 1
            self.update_step()
            pbar.update(1)

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(self.caption_config.num_workers)))
        try:
            futures = deque()
            file_iter = iter(self.file_paths)
            lookahead = max(2, int(self.caption_config.num_workers)) + 1
            for _ in range(lookahead):
                path = next(file_iter, None)
                if path is None:
                    break
                futures.append((path, executor.submit(self._prep_media, path)))
            while futures:
                if self.is_ui_captioner:
                    self.maybe_stop()
                    if self.is_stopping:
                        break
                path, fut = futures.popleft()
                nxt = next(file_iter, None)
                if nxt is not None:
                    futures.append((nxt, executor.submit(self._prep_media, nxt)))
                try:
                    item = fut.result()
                except Exception as e:
                    print(f"Error preprocessing {path}: {e}")
                    finish(path, None)
                    continue
                try:
                    caption = self._generate(item)
                    # unset until the first file that reaches the GPU
                    st = getattr(self.llm, "last_generation_stats", {})
                    if st.get("seconds"):
                        pbar.set_postfix_str(f"{st['tokens'] / st['seconds']:.1f} tok/s, prompt {st['prompt_tokens']}")
                except Exception as e:
                    print(f"Error captioning {path}: {e}")
                    traceback.print_exc()
                    caption = None
                finish(path, caption)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
            pbar.close()

    def get_caption_for_file(self, file_path: str) -> str:
        try:
            return self._generate(self._prep_media(file_path))
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            traceback.print_exc()
            return None
