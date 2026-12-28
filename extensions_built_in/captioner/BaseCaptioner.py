import asyncio
from collections import OrderedDict

import sqlite3
import os
import re
from typing import Literal, Optional
import threading
import time
import signal
import concurrent.futures
from PIL import Image

import torch
from jobs.process import BaseExtensionProcess
import tqdm

from toolkit.caption_grounding import boxes_path
from toolkit.train_tools import get_torch_dtype

AITK_Status = Literal["running", "stopped", "error", "completed"]

# prompt special token: <caption.ext> -> contents of the media file's sibling <stem>.ext.
# ext is dot-separated alphanumeric segments only: no separators, no empty segments (..)
_CAPTION_TOKEN_RE = re.compile(r"<caption\.([A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)>")


# seconds between step counts written to the UI's database
STEP_UPDATE_SECONDS = 5.0


def _resolve_caption_device(requested_device: Optional[str]) -> str:
    device = str(requested_device or "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            print("[AITK] CUDA is not available; falling back to MPS device.")
            return "mps"
        print("[AITK] CUDA is not available; falling back to CPU device.")
        return "cpu"
    return device


class CaptionConfig:
    def __init__(self, **kwargs):
        self.model_name_or_path = kwargs.get("model_name_or_path", None)
        if self.model_name_or_path is None:
            raise ValueError("model_name_or_path is required in config")
        self.model_name_or_path2 = kwargs.get("model_name_or_path2", None)
        self.extensions = kwargs.get("extensions", [])
        if self.extensions is None or len(self.extensions) == 0:
            raise ValueError("At least one extension is required in config")
        self.path_to_caption = kwargs.get("path_to_caption", None)
        if self.path_to_caption is None:
            raise ValueError("path_to_caption is required in config")
        self.dtype = kwargs.get("dtype", "bf16")
        self.device = kwargs.get("device", "cuda")
        self.quantize = kwargs.get("quantize", False)
        self.qtype = kwargs.get("qtype", "float8")
        self.low_vram = kwargs.get("low_vram", False)
        self.caption_extension = kwargs.get("caption_extension", "txt")
        self.recaption = kwargs.get("recaption", False)
        self.max_res = kwargs.get("max_res", 512)
        self.max_new_tokens = kwargs.get("max_new_tokens", 128)
        self.thinking = kwargs.get("thinking", False)
        self.caption_prompt = kwargs.get(
            "caption_prompt", "Describe this image in detail."
        )
        self.compile = kwargs.get("compile", False)
        # batched captioners: files generated per model.generate call, and CPU
        # preprocessing threads that keep the GPU fed. Default 1 for VRAM
        # safety; raise it to saturate a large GPU.
        self.batch_size = kwargs.get("batch_size", 1)
        self.num_workers = kwargs.get("num_workers", 3)
        # stream weights from CPU per layer instead of keeping them resident
        # (low-vram machines); percent is the fraction of linears offloaded
        self.layer_offloading = kwargs.get("layer_offloading", False)
        self.layer_offloading_percent = kwargs.get("layer_offloading_percent", 1.0)
        # [{path, strength, name}] applied as sidechains, never merged
        self.loras = kwargs.get("loras", None) or []


class BaseCaptioner(BaseExtensionProcess):
    caption_config_class = CaptionConfig

    def __init__(self, process_id: int, job, config: OrderedDict, **kwargs):
        super(BaseCaptioner, self).__init__(process_id, job, config, **kwargs)
        self.sqlite_db_path = self.config.get("sqlite_db_path", "./aitk_db.db")
        self.job_id = os.environ.get("AITK_JOB_ID", None)
        self.job_id = self.job_id.strip() if self.job_id is not None else None
        self.is_ui_captioner = True
        if not os.path.exists(self.sqlite_db_path):
            self.is_ui_captioner = False
        else:
            print(f"Using SQLite database at {self.sqlite_db_path}")
        if self.job_id is None:
            self.is_ui_captioner = False
        else:
            print(f'Job ID: "{self.job_id}"')

        self.is_stopping = False

        if self.is_ui_captioner:
            self.is_stopping = False
            # Create a thread pool for database operations
            self.thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            # Track all async tasks
            self._async_tasks = []
            # Initialize the status
            self._run_async_operation(self._update_status("running", "Starting"))
            self._stop_watcher_started = False
            # self.start_stop_watcher(interval_sec=2.0)

        caption_conf = dict(self.get_conf("caption", {}))
        if caption_conf.get("device") is None:
            process_device = self.get_conf("device", None)
            if process_device:
                caption_conf["device"] = process_device
        self.caption_config = self.caption_config_class(**caption_conf)
        self.caption_config.device = _resolve_caption_device(self.caption_config.device)
        self.model = None
        self.lora_stack = None
        self.processor = None
        self.model2 = None
        self.processor2 = None
        self.file_paths = []
        self.step_num = 0
        self.device_torch = torch.device(self.caption_config.device)
        self.torch_dtype = get_torch_dtype(self.caption_config.dtype)

    def run(self):
        super(BaseCaptioner, self).run()
        with torch.no_grad():
            self.start_stop_watcher()
            self.update_status("running", "Loading Model")
            self.load_model()
            self.load_loras()
            self.maybe_compile_models()
            self.update_status("running", "Looking for files")
            self.find_files()
            self.update_db_key("total_steps", len(self.file_paths))
            self.update_step()
            self.update_status("running", f"Captioning {len(self.file_paths)} files")
            self.run_caption_loop()
            self.update_step(force=True)
            self.update_status("completed", "Captioning completed")
            print("")

            print("****************************************************")
            print("Captioning complete")
            print("****************************************************")

    def run_caption_loop(self):
        for file_path in tqdm.tqdm(
            self.file_paths, desc="Captioning files", unit="file"
        ):
            if self.is_ui_captioner:
                self.maybe_stop()
                if self.is_stopping:
                    break
            try:
                file_caption = self.get_caption_for_file(file_path)
                if file_caption is not None:
                    self.save_caption_for_file(file_path, file_caption)
            except Exception as e:
                print(f"Error captioning file {file_path}: {e}")
                continue
            finally:
                self.step_num += 1
                self.update_step()

    def load_pil_image(self, file_path: str, max_res: Optional[int] = None) -> Image:
        image = Image.open(file_path).convert("RGB")
        if max_res is not None:
            max_pixels = max_res * max_res
            image_pixels = image.width * image.height
            if image_pixels > max_pixels:
                scale_factor = (max_pixels / image_pixels) ** 0.5
                new_width = int(image.width * scale_factor)
                new_height = int(image.height * scale_factor)
                image = image.resize((new_width, new_height), resample=Image.BICUBIC)
        return image

    def resolve_prompt(self, prompt: Optional[str], file_path: str) -> Optional[str]:
        """Expand special tokens in a caption prompt for one media file. <caption.ext>
        becomes the text of <stem>.ext next to the file (json included, inserted as-is),
        or blank when that file does not exist."""
        if not prompt or "<caption." not in prompt:
            return prompt
        media_dir = os.path.dirname(os.path.abspath(file_path))
        stem = os.path.splitext(os.path.basename(file_path))[0]

        def sub(m):
            target = os.path.join(media_dir, f"{stem}.{m.group(1)}")
            # only a file sitting next to the media file is ever read
            if os.path.dirname(os.path.abspath(target)) != media_dir:
                return ""
            try:
                with open(target, "r", encoding="utf-8") as f:
                    return f.read().strip()
            except OSError:
                return ""

        return _CAPTION_TOKEN_RE.sub(sub, prompt)

    def save_caption_for_file(self, file_path: str, caption: str):
        filename_no_ext = os.path.splitext(file_path)[0]
        caption_file_path = f"{filename_no_ext}.{self.caption_config.caption_extension}"
        # delete it if it already exists
        if os.path.exists(caption_file_path):
            os.remove(caption_file_path)
        with open(caption_file_path, "w", encoding="utf-8") as f:
            f.write(caption)
        # the boxes file was for the caption this one replaces
        stale_boxes = boxes_path(caption_file_path)
        if os.path.exists(stale_boxes):
            os.remove(stale_boxes)

    def has_caption(self, file_path: str) -> bool:
        """The file is done: a run without recaption leaves it out."""
        filename_no_ext = os.path.splitext(file_path)[0]
        caption_file_path = f"{filename_no_ext}.{self.caption_config.caption_extension}"
        if not os.path.exists(caption_file_path):
            return False
        with open(caption_file_path, "r", encoding="utf-8") as f:
            return f.read().strip() != ""

    def get_caption_for_file(self, file_path: str) -> str:
        raise NotImplementedError("Captioning not implemented for this captioner")

    def print_and_status_update(self, status: str):
        print(status)
        self.update_status("running", status)

    def find_files(self):
        # recursivly find all the files in the path_to_caption with the specified extensions and save the paths to self.file_paths
        for root, dirs, files in os.walk(self.caption_config.path_to_caption):
            # skip _controls and hidden dirs (.thumbs, .tmp)
            dirs[:] = [d for d in dirs if d != "_controls" and not d.startswith(".")]
            for file in files:
                if any(
                    file.lower().endswith(f".{ext}") and not file.startswith(".")
                    for ext in self.caption_config.extensions
                ):
                    full_path = os.path.join(root, file)
                    self.file_paths.append(full_path)
        # sort
        self.file_paths.sort()
        # it not recaption, remove the ones with captions
        if not self.caption_config.recaption:
            filtered_file_paths = []
            for file_path in self.file_paths:
                if not self.has_caption(file_path):
                    filtered_file_paths.append(file_path)
            print(
                f"Found {len(self.file_paths)} files. {len(filtered_file_paths)} need captioning."
            )
            self.file_paths = filtered_file_paths
        else:
            print(f"Found {len(self.file_paths)} files to caption")

    def load_model(self):
        raise NotImplementedError("Model loading not implemented for this captioner")

    def load_loras(self):
        """Attach the configured LoRAs to self.model as forward-hook sidechains
        (the inference engine's hook mode): the low-rank branch runs alongside
        the layer in the model's compute dtype and the base weights are never
        touched, so quantized weights stay on their grid and nothing is merged."""
        specs = [
            l for l in self.caption_config.loras if isinstance(l, dict) and l.get("path")
        ]
        if not specs or self.model is None:
            return
        from toolkit.inference_lora import LoRAStack

        # self is the holder: LoRAStack reads .model (and .text_encoder, unused here)
        stack = LoRAStack(self, mode="hook").load(
            specs, status_fn=self.print_and_status_update
        )
        stack.apply(status_fn=self.print_and_status_update)
        self.lora_stack = stack
        self.print_and_status_update(
            f"Applied {len(stack.loras)} LoRA(s) as sidechains"
        )

    def maybe_compile_models(self):
        if not self.caption_config.compile:
            return
        if self.device_torch.type != "cuda":
            print(
                f"[AITK] Model compilation is CUDA-only (device is {self.device_torch}); skipping compilation."
            )
            return
        import importlib.util

        if importlib.util.find_spec("triton") is None:
            print(
                "[AITK] compile requested but triton is not installed, skipping compilation."
            )
            return
        try:
            # compilation happens lazily on first forward, so fall back to
            # eager there too if the backend fails (e.g. broken triton install)
            torch._dynamo.config.suppress_errors = True
            for model in [self.model, self.model2]:
                if model is not None and isinstance(model, torch.nn.Module):
                    # compile per transformer block instead of the whole model:
                    # small graphs compile far faster and identical blocks hit
                    # the inductor cache, vs many minutes tracing one huge graph
                    compiled_blocks = self._compile_blocks(model)
                    if compiled_blocks == 0:
                        # no repeated block lists found; compile the whole model
                        # dynamic=True avoids recompiling for every new image/token shape
                        model.compile(dynamic=True)
            print(
                "[AITK] Model compilation enabled. The first few items will be slow while the model compiles."
            )
        except Exception as e:
            print(f"[AITK] Failed to compile model, continuing without compile: {e}")

    def _compile_blocks(self, model: torch.nn.Module) -> int:
        """Compile the repeated transformer blocks individually, leaving one-off
        modules (embeddings, mergers, lm_head) eager. Returns the number of
        blocks compiled."""
        # candidate lists: ModuleLists of >= 2 blocks that all share one class
        # and have submodules of their own (i.e. real transformer blocks, not
        # lists of leaf layers)
        candidates = []
        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.ModuleList) or len(module) < 2:
                continue
            classes = {type(b) for b in module}
            if len(classes) != 1:
                continue
            if next(module[0].children(), None) is None:
                continue
            candidates.append(name)
        # skip lists nested inside another candidate list
        candidates = [
            name
            for name in candidates
            if not any(
                name != other and name.startswith(other + ".") for other in candidates
            )
        ]
        count = 0
        for name in candidates:
            block_list = model.get_submodule(name)
            for i, block in enumerate(block_list):
                block_list[i] = torch.compile(block, dynamic=True)
                count += 1
        return count

    def start_stop_watcher(self, interval_sec: float = 5.0):
        """
        Start a daemon thread that periodically checks should_stop()
        and terminates the process immediately when triggered.
        """
        if not self.is_ui_captioner:
            return
        if getattr(self, "_stop_watcher_started", False):
            return
        self._stop_watcher_started = True
        t = threading.Thread(
            target=self._stop_watcher_thread, args=(interval_sec,), daemon=True
        )
        t.start()

    def _stop_watcher_thread(self, interval_sec: float):
        while True:
            try:
                if self.should_stop():
                    if self.is_stopping:
                        # maybe_stop() already started the graceful shutdown;
                        # a second interrupt would only break its cleanup.
                        return
                    print("")
                    print("****************************************************")
                    print("    Stop signal received; terminating process.      ")
                    print("****************************************************")
                    # Deliver a real KeyboardInterrupt to the main thread so
                    # on_error runs the normal shutdown (final DB write, last
                    # log). os.kill(pid, SIGINT) must not be used here: on
                    # Windows it is TerminateProcess and kills us instantly.
                    # Leave the thread pool alone -- on_error still needs it.
                    signal.raise_signal(signal.SIGINT)
                    return
                time.sleep(interval_sec)
            except Exception:
                time.sleep(interval_sec)

    def _run_async_operation(self, coro):
        """Helper method to run an async coroutine and track the task."""
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            # No event loop exists, create a new one
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        # Create a task and track it
        if loop.is_running():
            task = asyncio.run_coroutine_threadsafe(coro, loop)
            self._async_tasks.append(asyncio.wrap_future(task))
        else:
            task = loop.create_task(coro)
            self._async_tasks.append(task)
            loop.run_until_complete(task)

    async def _execute_db_operation(self, operation_func):
        """Execute a database operation in a separate thread with retry on lock."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self.thread_pool, lambda: self._retry_db_operation(operation_func)
        )

    def _db_connect(self):
        """Create a new connection for each operation to avoid locking."""
        conn = sqlite3.connect(self.sqlite_db_path, timeout=30.0)
        conn.isolation_level = None  # Enable autocommit mode
        return conn

    def _retry_db_operation(self, operation_func, max_retries=3, base_delay=2.0):
        """Retry a database operation with exponential backoff on lock errors."""
        last_error = None
        for attempt in range(max_retries + 1):
            try:
                return operation_func()
            except sqlite3.OperationalError as e:
                if "database is locked" in str(e):
                    last_error = e
                    if attempt < max_retries:
                        delay = base_delay * (2**attempt)  # 2s, 4s, 8s
                        print(
                            f"[AITK] Database locked (attempt {attempt + 1}/{max_retries + 1}), retrying in {delay:.1f}s..."
                        )
                        time.sleep(delay)
                    else:
                        print(
                            f"[AITK] Database locked after {max_retries + 1} attempts, giving up."
                        )
                else:
                    raise
        raise last_error

    def should_stop(self):
        if not self.is_ui_captioner:
            return False

        def _check_stop():
            with self._db_connect() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT stop FROM Job WHERE id = ?", (self.job_id,))
                stop = cursor.fetchone()
                return False if stop is None else stop[0] == 1

        return self._retry_db_operation(_check_stop)

    def should_return_to_queue(self):
        if not self.is_ui_captioner:
            return False

        def _check_return_to_queue():
            with self._db_connect() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT return_to_queue FROM Job WHERE id = ?", (self.job_id,)
                )
                return_to_queue = cursor.fetchone()
                return False if return_to_queue is None else return_to_queue[0] == 1

        return self._retry_db_operation(_check_return_to_queue)

    def maybe_stop(self):
        if not self.is_ui_captioner:
            return
        if self.should_stop():
            self._run_async_operation(self._update_status("stopped", "Job stopped"))
            self.is_stopping = True
            raise Exception("Job stopped")
        if self.should_return_to_queue():
            self._run_async_operation(self._update_status("queued", "Job queued"))
            self.is_stopping = True
            raise Exception("Job returning to queue")

    async def _update_key(self, key, value):
        def _do_update():
            with self._db_connect() as conn:
                cursor = conn.cursor()
                cursor.execute("BEGIN IMMEDIATE")
                try:
                    # Convert the value to string if it's not already
                    if isinstance(value, str):
                        value_to_insert = value
                    else:
                        value_to_insert = str(value)

                    # Use parameterized query for both the column name and value
                    update_query = f"UPDATE Job SET {key} = ? WHERE id = ?"
                    cursor.execute(update_query, (value_to_insert, self.job_id))
                finally:
                    cursor.execute("COMMIT")

        await self._execute_db_operation(_do_update)

    def update_step(self, force: bool = False):
        """The step count to the UI's database, at most once every STEP_UPDATE_SECONDS: each
        write is a commit, which can wait a second on the disk. force writes it now."""
        if not self.is_ui_captioner:
            return
        now = time.monotonic()
        last = getattr(self, "_last_step_update", None)
        if not force and last is not None and now - last < STEP_UPDATE_SECONDS:
            return
        self._last_step_update = now
        self._run_async_operation(self._update_key("step", self.step_num))

    def update_db_key(self, key, value):
        """Non-blocking update a key in the database."""
        if self.is_ui_captioner:
            self._run_async_operation(self._update_key(key, value))

    async def _update_status(self, status: AITK_Status, info: Optional[str] = None):
        if not self.is_ui_captioner:
            return

        def _do_update():
            with self._db_connect() as conn:
                cursor = conn.cursor()
                cursor.execute("BEGIN IMMEDIATE")
                try:
                    if info is not None:
                        cursor.execute(
                            "UPDATE Job SET status = ?, info = ? WHERE id = ?",
                            (status, info, self.job_id),
                        )
                    else:
                        cursor.execute(
                            "UPDATE Job SET status = ? WHERE id = ?",
                            (status, self.job_id),
                        )
                finally:
                    cursor.execute("COMMIT")

        await self._execute_db_operation(_do_update)

    def update_status(self, status: AITK_Status, info: Optional[str] = None):
        if self.is_ui_captioner:
            """Non-blocking update of status."""
            self._run_async_operation(self._update_status(status, info))

    def on_error(self, e: Exception):
        super(BaseCaptioner, self).on_error(e)
        if self.is_ui_captioner:
            try:
                if isinstance(e, KeyboardInterrupt):
                    # SIGINT (UI stop button or ctrl+c) is a stop, not an error
                    self.is_stopping = True
                    self.update_status("stopped", "Job stopped")
                elif not self.is_stopping:
                    self.update_status("error", str(e))
                asyncio.run(self.wait_for_all_async())
            except Exception as db_err:
                print(
                    f"[AITK] Warning: failed to update DB during error handling: {db_err}"
                )
            finally:
                self.thread_pool.shutdown(wait=True)

    async def wait_for_all_async(self):
        """Wait for all tracked async operations to complete."""
        if not self._async_tasks:
            return

        try:
            await asyncio.gather(*self._async_tasks)
        except Exception as e:
            pass
        finally:
            # Clear the task list after completion
            self._async_tasks.clear()
