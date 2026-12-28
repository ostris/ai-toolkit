import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Dict, Iterator, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from toolkit.data_transfer_object.data_loader import FileItemDTO


class PathTable:
    # NUL-joined utf-8 blob + offsets: one python object for all paths, so forked
    # workers don't copy-on-write millions of str pages through refcount updates
    def __init__(self, paths: Optional[List[str]] = None):
        paths = paths or []
        if len(paths) == 0:
            self.raw = b''
            self.offsets = np.zeros(1, dtype=np.int64)
            return
        self.raw = '\0'.join(paths).encode('utf-8', 'surrogateescape')
        seps = np.flatnonzero(np.frombuffer(self.raw, dtype=np.uint8) == 0)
        self.offsets = np.empty(len(paths) + 1, dtype=np.int64)
        self.offsets[0] = 0
        self.offsets[1:-1] = seps + 1
        self.offsets[-1] = len(self.raw) + 1

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i: int) -> str:
        return self.raw[self.offsets[i]:self.offsets[i + 1] - 1].decode('utf-8', 'surrogateescape')

    @staticmethod
    def concat(tables: List['PathTable']) -> 'PathTable':
        out = PathTable()
        parts = []
        offsets = [np.zeros(1, dtype=np.int64)]
        base = 0
        for t in tables:
            if len(t) == 0:
                continue
            parts.append(t.raw)
            offsets.append(t.offsets[1:] + base)
            base += len(t.raw) + 1
        out.raw = b'\0'.join(parts)
        out.offsets = np.concatenate(offsets)
        return out


class ItemSDView:
    # picklable snapshot of the sd attributes FileItemDTO reads at init, so items
    # build identically in the main process and in spawned dataloader workers
    def __init__(self, sd):
        self._frame_count_snapper = sd.get_frame_count_snapper() if hasattr(sd, 'get_frame_count_snapper') else None
        self.load_rgba = sd.load_rgba
        self.use_raw_control_images = sd.use_raw_control_images
        self.supports_video_control_images = getattr(sd, 'supports_video_control_images', False)
        self.adapter = SimpleNamespace()
        sd_adapter = getattr(sd, 'adapter', None)
        if hasattr(sd_adapter, 'clip_image_processor'):
            self.adapter.clip_image_processor = sd_adapter.clip_image_processor

    def get_frame_count_snapper(self):
        return self._frame_count_snapper


def add_control_path_to_file_item(file_item: 'FileItemDTO', control_path: str, control_type: str):
    if control_type == 'inpaint':
        file_item.inpaint_path = control_path
        file_item.has_inpaint_image = True
    elif control_type == 'mask' or control_type == 'sapiens2_mask':
        file_item.mask_path = control_path
        file_item.has_mask_image = True
    else:
        if file_item.control_path is None:
            file_item.control_path = [control_path]
        elif isinstance(file_item.control_path, str):
            file_item.control_path = [file_item.control_path, control_path]
        elif isinstance(file_item.control_path, list):
            file_item.control_path.append(control_path)
        else:
            raise Exception(f"Error: control_path is not a string or list: {file_item.control_path}")
        file_item.has_control_image = True


class LazyFileList:
    """Dataset items as compact per-record arrays; FileItemDTOs are built on access.

    Positions (what buckets and batch indices hold) map to record ids through
    `order`, so removing items never shifts record-indexed state. State the setup
    passes used to write onto every persistent item lives here instead:
    `shared` (identical on every item), bucket geometry, generated control paths,
    and `pinned` items that must stay live (in-memory latent caches, randomized
    captions whose cached text embedding key cannot be rebuilt).
    """

    def __init__(self, sd_view: Optional[ItemSDView] = None):
        self.sd_view = sd_view
        self.sources: List[dict] = []
        self.paths = PathTable()
        self.path_id = np.zeros(0, dtype=np.int64)
        self.src = np.zeros(0, dtype=np.int32)
        self.width = np.zeros(0, dtype=np.int32)
        self.height = np.zeros(0, dtype=np.int32)
        # nan fps = no video info
        self.total_frames = np.zeros(0, dtype=np.int64)
        self.fps = np.zeros(0, dtype=np.float64)
        self.num_frames = np.zeros(0, dtype=np.int64)
        self.is_video = np.zeros(0, dtype=bool)
        self.is_audio = np.zeros(0, dtype=bool)
        self.flip_x = np.zeros(0, dtype=bool)
        self.flip_y = np.zeros(0, dtype=bool)
        # bucket geometry (scale_w, scale_h, crop_x, crop_y, crop_w, crop_h), set by setup_buckets
        self.geometry: Optional[np.ndarray] = None
        self.has_geometry: Optional[np.ndarray] = None
        self.order = np.zeros(0, dtype=np.int64)
        self.shared: Dict[str, object] = {}
        # text embeddings were cached: reproduce the caption + TE paths the caching pass left on the item
        self.te_cached = False
        self.control_tables: Dict[str, PathTable] = {}
        self.pinned: Dict[int, 'FileItemDTO'] = {}

    def add_source(
            self,
            item_kwargs: dict,
            paths: List[str],
            width: List[int],
            height: List[int],
            total_frames: List[int],
            fps: List[float],
            num_frames: List[int],
            is_video: List[bool],
            is_audio: List[bool],
            flip_x: bool = False,
            flip_y: bool = False,
    ):
        src_idx = len(self.sources)
        self.sources.append(item_kwargs)
        n = len(paths)
        path_id = np.arange(n, dtype=np.int64) + len(self.paths)
        cols = {
            'path_id': path_id,
            'width': np.asarray(width, dtype=np.int32),
            'height': np.asarray(height, dtype=np.int32),
            'total_frames': np.asarray(total_frames, dtype=np.int64),
            'fps': np.asarray(fps, dtype=np.float64),
            'num_frames': np.asarray(num_frames, dtype=np.int64),
            'is_video': np.asarray(is_video, dtype=bool),
            'is_audio': np.asarray(is_audio, dtype=bool),
            'flip_x': np.zeros(n, dtype=bool),
            'flip_y': np.zeros(n, dtype=bool),
        }
        # flips duplicate the records (sharing the path) the same way the old deepcopy did:
        # x flips copy the originals, y flips copy everything so far
        if flip_x:
            cols = {k: np.concatenate([v, v]) for k, v in cols.items()}
            cols['flip_x'][n:] = True
        if flip_y:
            m = len(cols['path_id'])
            cols = {k: np.concatenate([v, v]) for k, v in cols.items()}
            cols['flip_y'][m:] = True
        self.paths = PathTable.concat([self.paths, PathTable(paths)])
        start = len(self.src)
        for k, v in cols.items():
            setattr(self, k, np.concatenate([getattr(self, k), v]))
        self.src = np.concatenate([self.src, np.full(len(cols['path_id']), src_idx, dtype=np.int32)])
        self.order = np.concatenate([self.order, np.arange(start, len(self.src), dtype=np.int64)])

    def __len__(self):
        return len(self.order)

    def path(self, rid: int) -> str:
        return self.paths[self.path_id[rid]]

    def config(self, rid: int):
        return self.sources[self.src[rid]]['dataset_config']

    def build(self, rid: int) -> 'FileItemDTO':
        from toolkit.data_transfer_object.data_loader import FileItemDTO
        rid = int(rid)
        if np.isnan(self.fps[rid]):
            total_frames = fps = None
        else:
            total_frames = int(self.total_frames[rid])
            fps = float(self.fps[rid])
        item = FileItemDTO(
            sd=self.sd_view,
            path=self.path(rid),
            item_size=(int(self.width[rid]), int(self.height[rid]), total_frames, fps),
            is_audio_model=bool(self.is_audio[rid]),
            **self.sources[self.src[rid]],
        )
        if self.flip_x[rid]:
            item.flip_x = True
        if self.flip_y[rid]:
            item.flip_y = True
        if self.has_geometry is not None and self.has_geometry[rid]:
            sw, sh, cx, cy, cw, ch = self.geometry[rid].tolist()
            item.scale_to_width = sw
            item.scale_to_height = sh
            item.crop_x = cx
            item.crop_y = cy
            item.crop_width = cw
            item.crop_height = ch
        for k, v in self.shared.items():
            setattr(item, k, v)
        if self.te_cached:
            self._resolve_text_embedding_paths(item)
        for control_type in item.dataset_config.controls:
            table = self.control_tables.get(control_type)
            if table is not None:
                control_path = table[rid]
                if control_path:
                    add_control_path_to_file_item(item, control_path, control_type)
        return item

    @staticmethod
    def _resolve_text_embedding_paths(item: 'FileItemDTO'):
        # the caching pass loads the caption without the caption dict and resolves the
        # TE paths before generated controls are attached; the cache keys depend on both
        item.load_caption()
        cfg = item.dataset_config
        item.get_text_embedding_path()
        if cfg.diff_output_preservation:
            item.get_dop_text_embedding_path()
        if cfg.caption_dropout_rate > 0:
            item.get_blank_text_embedding_path()
            if cfg.diff_output_preservation:
                item.get_dop_blank_text_embedding_path()
        if getattr(item, 'dopsd_self_ref', False):
            item.get_dopsd_text_embedding_path()
            if cfg.caption_dropout_rate > 0:
                item.get_dopsd_blank_text_embedding_path()

    def get_rid(self, pos: int) -> int:
        return int(self.order[pos])

    def __getitem__(self, pos: int) -> 'FileItemDTO':
        # pinned items are returned live so setup passes can keep mutating them
        rid = self.get_rid(pos)
        pinned = self.pinned.get(rid)
        return pinned if pinned is not None else self.build(rid)

    def get_for_load(self, pos: int) -> 'FileItemDTO':
        rid = self.get_rid(pos)
        pinned = self.pinned.get(rid)
        return copy.deepcopy(pinned) if pinned is not None else self.build(rid)

    def __iter__(self) -> Iterator['FileItemDTO']:
        for pos in range(len(self.order)):
            yield self[pos]

    def iter_with_rid(self) -> Iterator[Tuple[int, 'FileItemDTO']]:
        for pos in range(len(self.order)):
            rid = self.get_rid(pos)
            pinned = self.pinned.get(rid)
            yield rid, (pinned if pinned is not None else self.build(rid))

    def pin(self, rid: int, item: 'FileItemDTO'):
        self.pinned[int(rid)] = item

    def remove_rids(self, rids) -> Dict[int, int]:
        # returns old position -> new position for the kept items
        remove = np.isin(self.order, np.asarray(list(rids), dtype=np.int64))
        keep_pos = np.flatnonzero(~remove)
        for rid in rids:
            self.pinned.pop(int(rid), None)
        self.order = self.order[keep_pos]
        return dict(zip(keep_pos.tolist(), range(len(keep_pos))))
