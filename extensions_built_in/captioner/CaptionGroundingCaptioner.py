"""Caption grounding with a model trained for it: grounds the captions a dataset
already has and writes each one's boxes file (toolkit/caption_grounding.py). No caption
is written and no prompt is used.

The model is a Qwen3.5 or the Qwen3.8 27B (archs qwen35 and qwen38 of
extensions_built_in/llm_models), or one with a LoRA, trained to answer with numbers
only. A single weight file is a Qwen3.5 when its text stack has one of that family's
sizes, and a Qwen3.8 otherwise. The user turn is the image, at up to 1024 x 1024 pixels, and its caption
with each word's position written before it ("0:A 1:blue 2:bird"), with no instruction
and no system prompt. The answer is one line per word range:

    first last x1 y1 x2 y2 [x1 y1 x2 y2 ...]      the boxes of a word range
    first last x1 y1,x2 y2,x3 y3[,x y ...]        one polygon of a word range

Images only. A file with no caption, or an empty one, is left out. Without recaption
an image that has a boxes file is left out too; with recaption every image is grounded
again. An image nothing is found in gets an empty boxes file, so it counts as done.

batch_size images are decoded together (extensions_built_in/llm_models, generate_stream):
one decode step reads all the weights whatever the number of images in it."""

import asyncio
import concurrent.futures
import os
import threading
import time
import traceback
from collections import deque

from toolkit.caption_grounding import boxes_path, number_caption_words, parse_grounding_lines

from .BaseCaptioner import STEP_UPDATE_SECONDS
from .Qwen38Captioner import Qwen38CaptionConfig, Qwen38Captioner

# polygon answers run to a few thousand tokens; box answers stop far short of this
MAX_NEW_TOKENS = 4096
MAX_RES = 1024
BATCH_SIZE = 16


class CaptionGroundingConfig(Qwen38CaptionConfig):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.max_res = MAX_RES
        # a job's max_new_tokens is a caption length, not an answer's
        self.max_new_tokens = MAX_NEW_TOKENS
        self.batch_size = int(kwargs.get("batch_size", BATCH_SIZE))
        # the model is trained without these
        self.system_prompt = None
        self.thinking = False
        # the parent reads a file's caption instead of writing one
        self.caption_grounding = True
        self.use_existing_caption = True


class CaptionGroundingCaptioner(Qwen38Captioner):
    caption_config_class = CaptionGroundingConfig

    def _llm_class(self):
        return self._llm

    def load_model(self):
        from extensions_built_in.llm_models.qwen35 import SIZE_REPOS, Qwen35LLM, _text_stack_shape
        from extensions_built_in.llm_models.qwen38 import Qwen38LLM
        from toolkit.models.v2.resolver import resolve_component_file

        name = self.caption_config.model_name_or_path
        if name.endswith(".safetensors"):
            ckpt = resolve_component_file(name, folder="text_encoders", component="Caption Grounding")
            is_qwen35 = _text_stack_shape(ckpt) in SIZE_REPOS
        else:
            # a repo or folder brings its own config: both classes load it the same way
            is_qwen35 = "3.5" in os.path.basename(name.rstrip("/"))
        self._llm = Qwen35LLM if is_qwen35 else Qwen38LLM
        self.llm_arch, self.llm_label = self._llm.arch, self._llm.model_label
        super().load_model()

    def find_files(self):
        super().find_files()
        found = len(self.file_paths)
        self.file_paths = [path for path in self.file_paths if self._is_image_file(path) and self._existing_caption(path)]
        if found != len(self.file_paths):
            print(f"{found - len(self.file_paths)} of them have no caption to ground and are left out.")

    def has_caption(self, file_path: str) -> bool:
        # done when the boxes file is there
        return os.path.exists(boxes_path(self._caption_path(file_path)))

    def _prep_media(self, file_path: str) -> dict:
        caption = self._existing_caption(file_path)
        item = self.llm.prepare_caption_inputs(file_path, number_caption_words(caption), use_system_prompt=False)
        item["file"] = file_path
        item["caption"] = caption
        return item

    def _generate(self, item: dict) -> str:
        self._read_answer(item, self.llm.generate_from_inputs(item, max_new_tokens=self.caption_config.max_new_tokens))
        # the parent's _save leaves an existing caption alone and writes the masks
        return item["caption"]

    def _read_answer(self, item: dict, out_ids: list):
        """The masks of a generated answer, into item["masks"]."""
        answer = self.llm.decode_text(out_ids)
        if len(out_ids) >= self.caption_config.max_new_tokens:
            # cut off at the budget: the last line can end in the middle of a number
            answer = answer.rpartition("\n")[0]
        item["masks"] = parse_grounding_lines(answer, len(item["caption"].split()))

    def _sync_ui(self, step: int):
        """The step count to the UI's database, and a look at its stop flags. On its own
        thread: a commit can wait a second on the disk, and the GPU waits with it."""
        try:
            asyncio.run(self._update_key("step", step))
            if self.should_stop() or self.should_return_to_queue():
                self._stop_seen = True
        except Exception as e:
            print(f"[AITK] Step update failed: {e}")

    def run_caption_loop(self):
        """Worker threads preprocess files ahead of the GPU, which decodes batch_size of
        them at a time: a finished image's row goes to the next one."""
        batch = max(1, int(self.caption_config.batch_size))
        if batch == 1:
            return super().run_caption_loop()
        import tqdm as tqdm_mod

        pbar = tqdm_mod.tqdm(total=len(self.file_paths), desc="Grounding captions", unit="file", smoothing=0.3)
        workers = max(1, int(self.caption_config.num_workers))

        self._stop_seen = False
        sync = {"at": 0.0, "thread": None}

        def finish():
            self.step_num += 1
            pbar.update(1)
            now = time.monotonic()
            if not self.is_ui_captioner or now - sync["at"] < STEP_UPDATE_SECONDS:
                return
            if sync["thread"] is not None and sync["thread"].is_alive():
                return
            sync["at"] = now
            sync["thread"] = threading.Thread(target=self._sync_ui, args=(self.step_num,), daemon=True)
            sync["thread"].start()

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)

        def prepared():
            futures = deque()
            file_iter = iter(self.file_paths)

            def top_up():
                while len(futures) < batch + workers:
                    path = next(file_iter, None)
                    if path is None:
                        return
                    futures.append((path, executor.submit(self._prep_media, path)))

            top_up()
            while futures:
                path, fut = futures.popleft()
                top_up()
                try:
                    yield fut.result()
                except Exception as e:
                    print(f"Error preprocessing {path}: {e}")
                    finish()

        try:
            for item, out_ids in self.llm.generate_stream(prepared(), batch, max_new_tokens=self.caption_config.max_new_tokens):
                try:
                    if isinstance(out_ids, Exception):
                        raise out_ids
                    self._read_answer(item, out_ids)
                    self._save(item, item["caption"])
                except Exception as e:
                    print(f"Error captioning {item['file']}: {e}")
                    traceback.print_exc()
                finish()
                if self._stop_seen:
                    # raises, as it does in the one-file loop
                    self.maybe_stop()
            if sync["thread"] is not None:
                # the caller writes the last step after this
                sync["thread"].join()
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
            pbar.close()
