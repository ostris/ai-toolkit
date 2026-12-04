import json
import os
from typing import Dict, List, Optional

import numpy as np

from toolkit.print import print_acc

SIZE_DB_FILE = '.aitk_size.npz'
LEGACY_SIZE_DB_FILE = '.aitk_size.json'
# a format change must migrate older files; rebuilding reopens every file in the dataset
SIZE_DB_VERSION = '0.2.0'
LEGACY_SIZE_DB_VERSION = '0.1.2'

_COLUMNS = (
    ('width', np.int32),
    ('height', np.int32),
    # size + mtime are the file signature; a mismatch invalidates the row
    ('file_size', np.int64),
    ('mtime', np.int64),
    ('has_video', np.bool_),
    ('total_frames', np.int64),
    ('fps', np.float64),
)


def _encode_keys(keys: List[str]) -> bytes:
    return '\0'.join(keys).encode('utf-8', 'surrogatepass')


class SizeDatabase:
    """Stored media sizes for one dataset folder as flat arrays, one row per file key.

    Replaces the .aitk_size.json dict: loading is a few array reads instead of
    parsing millions of JSON entries, and an unchanged dataset is matched with a
    single bytes comparison instead of a dict lookup per file.
    """

    def __init__(self, path: Optional[str] = None):
        self.path = path
        # NUL-joined keys in row order
        self.names = b''
        self.count = 0
        for name, dtype in _COLUMNS:
            setattr(self, name, np.zeros(0, dtype=dtype))
        self.dirty = False
        self.legacy_path: Optional[str] = None
        self._index: Optional[Dict[str, int]] = None

    def __len__(self):
        return self.count

    @classmethod
    def load(cls, folder: str) -> 'SizeDatabase':
        db = cls(os.path.join(folder, SIZE_DB_FILE))
        if os.path.exists(db.path):
            try:
                db._read(db.path)
            except Exception as e:
                print_acc(f"Error loading size database: {db.path}")
                print_acc(e)
                db._clear()
        legacy_path = os.path.join(folder, LEGACY_SIZE_DB_FILE)
        if os.path.exists(legacy_path):
            db._merge_legacy(legacy_path)
            db.legacy_path = legacy_path
            # always write the binary file so the json can be removed
            db.dirty = True
        return db

    def _clear(self):
        self.names = b''
        self.count = 0
        for name, dtype in _COLUMNS:
            setattr(self, name, np.zeros(0, dtype=dtype))
        self._index = None

    def _read(self, path: str):
        # closed before returning: an open handle blocks the replace on Windows
        with np.load(path, allow_pickle=False) as data:
            version = str(data['version'])
            if version != SIZE_DB_VERSION:
                print_acc(f"Size database version {version} is not supported, rebuilding")
                return
            columns = {name: np.ascontiguousarray(data[name], dtype=dtype) for name, dtype in _COLUMNS}
            names = data['names'].tobytes()
        count = len(columns['width'])
        if any(len(col) != count for col in columns.values()):
            raise ValueError("column lengths do not match")
        if (names.count(b'\0') + 1 if count > 0 else 0) != count:
            raise ValueError("key count does not match row count")
        self.names = names
        self.count = count
        for name, col in columns.items():
            setattr(self, name, col)

    def _merge_legacy(self, legacy_path: str):
        print_acc("Migrating size database to the binary format")
        try:
            with open(legacy_path, 'r') as f:
                legacy = json.load(f)
        except Exception as e:
            print_acc(f"Error loading size database: {legacy_path}")
            print_acc(e)
            return
        if not isinstance(legacy, dict) or legacy.get('__version__') != LEGACY_SIZE_DB_VERSION:
            # older json versions were always discarded
            return
        index = self._get_index() if self.count > 0 else {}
        keys = []
        columns = {name: [] for name, _ in _COLUMNS}
        for key, entry in legacy.items():
            if key == '__version__' or key in index:
                continue
            try:
                # entries are [w, h, "size:mtime"] or [w, h, "size:mtime", total_frames, fps]
                file_size, mtime = entry[2].split(':')
                row = (int(entry[0]), int(entry[1]), int(file_size), int(mtime))
                if len(entry) >= 5:
                    row += (True, int(entry[3]), float(entry[4]))
                else:
                    row += (False, 0, float('nan'))
            except Exception:
                # unreadable entry; the file is read again by the scan
                continue
            keys.append(key)
            for (name, _), value in zip(_COLUMNS, row):
                columns[name].append(value)
        if len(keys) > 0:
            self.set_rows(keys, np.full(len(keys), -1, dtype=np.int64), **columns)

    def save(self):
        if self.dirty:
            tmp_path = f"{self.path}.{os.getpid()}.tmp"
            try:
                with open(tmp_path, 'wb') as f:
                    np.savez(
                        f,
                        version=np.array(SIZE_DB_VERSION),
                        names=np.frombuffer(self.names, dtype=np.uint8),
                        **{name: getattr(self, name) for name, _ in _COLUMNS},
                    )
                # atomic: a crash mid-write never leaves a torn database
                os.replace(tmp_path, self.path)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            self.dirty = False
        if self.legacy_path is not None and os.path.exists(self.path):
            # migrated and safely on disk
            if os.path.exists(self.legacy_path):
                os.remove(self.legacy_path)
            self.legacy_path = None

    def keys(self) -> List[str]:
        if self.count == 0:
            return []
        return self.names.decode('utf-8', 'surrogatepass').split('\0')

    def _get_index(self) -> Dict[str, int]:
        if self._index is None:
            self._index = dict(zip(self.keys(), range(self.count)))
        return self._index

    def lookup(self, keys: List[str]) -> np.ndarray:
        # row of each key, -1 when it has none
        num_keys = len(keys)
        if self.count == 0 or num_keys == 0:
            return np.full(num_keys, -1, dtype=np.int64)
        if num_keys <= self.count:
            blob = _encode_keys(keys)
            # common case: the scan lists the stored rows in stored order (unlisted rows trail)
            if (self.names == blob) if num_keys == self.count else self.names.startswith(blob + b'\0'):
                return np.arange(num_keys, dtype=np.int64)
        index = self._get_index()
        return np.fromiter((index.get(key, -1) for key in keys), dtype=np.int64, count=num_keys)

    def set_rows(self, keys: List[str], rows: np.ndarray, **columns) -> np.ndarray:
        # writes one entry per key; rows of -1 are appended. Returns the row of every entry
        rows = np.array(rows, dtype=np.int64)
        new = np.flatnonzero(rows < 0)
        if len(new) > 0:
            new_blob = _encode_keys([keys[i] for i in new.tolist()])
            self.names = new_blob if self.count == 0 else self.names + b'\0' + new_blob
            rows[new] = self.count + np.arange(len(new), dtype=np.int64)
            for name, dtype in _COLUMNS:
                setattr(self, name, np.concatenate([getattr(self, name), np.zeros(len(new), dtype=dtype)]))
            self.count += len(new)
            self._index = None
        for name, dtype in _COLUMNS:
            getattr(self, name)[rows] = np.asarray(columns[name]).astype(dtype, copy=False)
        self.dirty = True
        return rows

    def move_to_front(self, rows: np.ndarray):
        # puts these rows first, in this order, so the next scan's lookup is the bytes comparison
        if np.array_equal(rows, np.arange(len(rows))):
            return
        rest = np.ones(self.count, dtype=bool)
        rest[rows] = False
        if int(rest.sum()) + len(rows) != self.count:
            # duplicate rows, keep the stored order
            return
        order = np.concatenate([rows, np.flatnonzero(rest)])
        keys = self.keys()
        self.names = _encode_keys([keys[i] for i in order.tolist()])
        for name, _ in _COLUMNS:
            setattr(self, name, getattr(self, name)[order])
        self._index = None
        self.dirty = True
