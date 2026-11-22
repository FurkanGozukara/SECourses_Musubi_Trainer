"""Streaming safetensors access: headers without tensors, one tensor at a time, and a writer that streams tensors
into the output file in a fixed order (the header is written first, from the planned shapes and dtypes).

Nothing here holds more than the tensor being read or written, so a merge of 40 GB models needs a few hundred MB of
RAM. Sharded checkpoints (``*.safetensors.index.json``, ``name-00001-of-00004.safetensors`` or a folder of shards) read
as one checkpoint.
"""

from __future__ import annotations

import json
import os
import re
import struct
import threading
from dataclasses import dataclass
from typing import Iterable, Optional

import torch

DTYPE_FROM_ST = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "I8": torch.int8,
    "U8": torch.uint8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "BOOL": torch.bool,
}
for _name, _attr in (("U16", "uint16"), ("U32", "uint32"), ("U64", "uint64")):
    if hasattr(torch, _attr):
        DTYPE_FROM_ST[_name] = getattr(torch, _attr)
ST_FROM_DTYPE = {dtype: name for name, dtype in DTYPE_FROM_ST.items()}
FLOAT_ST = {"BF16", "F16", "F32", "F64", "F8_E4M3", "F8_E5M2"}
ITEM_SIZE = {
    "BF16": 2, "F16": 2, "F32": 4, "F64": 8, "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "I16": 2, "I32": 4,
    "I64": 8, "BOOL": 1, "U16": 2, "U32": 4, "U64": 8,
}
SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})\.safetensors$")
HEADER_LIMIT = 100 * 1024 * 1024  # safetensors' own limit


class CheckpointError(ValueError):
    """A file that cannot be read as a safetensors checkpoint; the message says why in plain words."""


@dataclass(frozen=True)
class TensorInfo:
    key: str
    dtype: str  # safetensors dtype name (BF16, F32, F8_E4M3, ...)
    shape: tuple
    file: str
    offset: int = 0  # absolute byte offset of the data in ``file``

    @property
    def numel(self) -> int:
        count = 1
        for size in self.shape:
            count *= int(size)
        return count

    @property
    def nbytes(self) -> int:
        return self.numel * ITEM_SIZE.get(self.dtype, 1)

    @property
    def is_float(self) -> bool:
        return self.dtype in FLOAT_ST


def read_header(path: str) -> tuple[dict, dict]:
    """(tensors, metadata) of one .safetensors file: tensors maps key -> {"dtype", "shape", "data_offsets"} (the
    offsets made absolute in the file under "start")."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as handle:
            raw = handle.read(8)
            if len(raw) != 8:
                raise CheckpointError(f"{os.path.basename(path)} is empty or truncated (not a safetensors file).")
            length = struct.unpack("<Q", raw)[0]
            if length <= 1 or length > HEADER_LIMIT or 8 + length > size:
                raise CheckpointError(
                    f"{os.path.basename(path)} is not a safetensors file (or it is truncated: the download may not have finished)."
                )
            header = json.loads(handle.read(length).decode("utf-8"))
    except OSError as error:
        raise CheckpointError(f"{path} cannot be read: {error}") from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CheckpointError(f"{os.path.basename(path)} is not a safetensors file ({error}).") from error
    if not isinstance(header, dict):
        raise CheckpointError(f"{os.path.basename(path)} is not a safetensors file.")
    metadata = header.pop("__metadata__", None) or {}
    end = 0
    for key, info in header.items():
        if not isinstance(info, dict) or "dtype" not in info or "shape" not in info or "data_offsets" not in info:
            raise CheckpointError(f"{os.path.basename(path)}: tensor {key!r} has an invalid header entry.")
        end = max(end, int(info["data_offsets"][1]))
    if 8 + length + end > size:
        raise CheckpointError(
            f"{os.path.basename(path)} is truncated ({size:,} bytes, its header needs {8 + length + end:,}): download it again."
        )
    for info in header.values():
        info["start"] = 8 + length + int(info["data_offsets"][0])
    return header, {str(k): str(v) for k, v in metadata.items()}


def shard_files(path: str) -> list[str]:
    """Every file of the checkpoint ``path`` names (a file, one shard of a set, an index JSON or a folder)."""
    path = os.path.abspath(path)
    if os.path.isdir(path):
        indexes = sorted(name for name in os.listdir(path) if name.endswith(".safetensors.index.json"))
        if indexes:
            return shard_files(os.path.join(path, indexes[0]))
        files = sorted(os.path.join(path, name) for name in os.listdir(path) if name.endswith(".safetensors"))
        if not files:
            raise CheckpointError(f"{path} holds no .safetensors files.")
        return files
    if path.endswith(".json"):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                weight_map = json.load(handle)["weight_map"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise CheckpointError(f"{os.path.basename(path)} is not a safetensors index file ({error}).") from error
        folder = os.path.dirname(path)
        files = sorted({os.path.join(folder, name) for name in weight_map.values()})
        missing = [name for name in files if not os.path.isfile(name)]
        if missing:
            raise CheckpointError(f"Shard(s) missing next to {os.path.basename(path)}: {', '.join(map(os.path.basename, missing[:5]))}")
        return files
    if not os.path.isfile(path):
        raise CheckpointError(f"File not found: {path}")
    match = SHARD_RE.match(os.path.basename(path))
    if match:
        count = int(match.group("count"))
        folder = os.path.dirname(path)
        files = [os.path.join(folder, f"{match.group('stem')}-{i:05d}-of-{count:05d}.safetensors") for i in range(1, count + 1)]
        missing = [name for name in files if not os.path.isfile(name)]
        if missing:
            raise CheckpointError(f"Shard(s) of {os.path.basename(path)} missing: {', '.join(map(os.path.basename, missing[:5]))}")
        return files
    lower = path.lower()
    if lower.endswith(".gguf"):
        raise CheckpointError(f"{os.path.basename(path)} is a GGUF file: merging needs the .safetensors model (BF16, FP16, FP8 or INT8).")
    if not lower.endswith((".safetensors", ".sft")):
        raise CheckpointError(f"{os.path.basename(path)} is not a .safetensors file (.ckpt / .pt / .bin cannot be merged safely).")
    return [path]


class Checkpoint:
    """A (possibly sharded) safetensors checkpoint read one tensor at a time through memory maps."""

    def __init__(self, path: str):
        self.path = path
        self.files = shard_files(path)
        self.infos: dict[str, TensorInfo] = {}
        self.metadata: dict = {}
        for file in self.files:
            header, metadata = read_header(file)
            if not self.metadata:
                self.metadata = metadata
            for key, info in header.items():
                if key in self.infos:
                    raise CheckpointError(f"Tensor {key!r} appears in two shards of {os.path.basename(path)}.")
                self.infos[key] = TensorInfo(key, str(info["dtype"]), tuple(int(s) for s in info["shape"]), file, int(info["start"]))
        if not self.infos:
            raise CheckpointError(f"{os.path.basename(path)} holds no tensors.")
        self._local = threading.local()  # one plain file handle per thread and file (no memory maps)
        self._all_handles: list = []
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return os.path.basename(self.path.rstrip("\\/"))

    @property
    def nbytes(self) -> int:
        return sum(info.nbytes for info in self.infos.values())

    def keys(self) -> list[str]:
        return list(self.infos)

    def __contains__(self, key: str) -> bool:
        return key in self.infos

    def _file(self, file: str):
        handles = getattr(self._local, "handles", None)
        if handles is None:
            handles = self._local.handles = {}
        handle = handles.get(file)
        if handle is None:
            handle = handles[file] = open(file, "rb", buffering=0)
            with self._lock:
                self._all_handles.append(handle)
        return handle

    def _read_into(self, info: TensorInfo, buffer: memoryview, offset: int = 0) -> None:
        handle = self._file(info.file)
        handle.seek(info.offset + offset)
        view = buffer.cast("B") if buffer.format != "B" else buffer
        done = 0
        while done < len(view):
            count = handle.readinto(view[done:])
            if not count:
                raise CheckpointError(f"{self.name}: tensor {info.key} is cut short (the file is truncated).")
            done += count

    def get(self, key: str) -> torch.Tensor:
        """The tensor, read with plain file reads straight into its own buffer: no memory map keeps the file's pages
        in this process (a mapped 40 GB model shows up as 40 GB of process memory once read through)."""
        info = self.infos[key]
        tensor = torch.empty(info.shape, dtype=DTYPE_FROM_ST[info.dtype])
        if info.nbytes:
            self._read_into(info, memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
        return tensor

    def raw(self, key: str) -> bytearray:
        """The tensor's stored bytes, read straight from the file (no tensor is built)."""
        info = self.infos[key]
        data = bytearray(info.nbytes)
        if info.nbytes:
            self._read_into(info, memoryview(data))
        return data

    def get_rows(self, key: str, start: int, stop: int) -> torch.Tensor:
        info = self.infos[key]
        row = info.nbytes // max(1, info.shape[0]) if info.shape else info.nbytes
        tensor = torch.empty((stop - start, *info.shape[1:]), dtype=DTYPE_FROM_ST[info.dtype])
        if tensor.numel():
            self._read_into(info, memoryview(tensor.reshape(-1).view(torch.uint8).numpy()), start * row)
        return tensor

    def close(self) -> None:
        with self._lock:
            for handle in self._all_handles:
                try:
                    handle.close()
                except OSError:
                    pass
            self._all_handles.clear()
        self._local = threading.local()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def tensor_bytes(tensor: torch.Tensor) -> memoryview:
    """The raw little-endian bytes of a CPU tensor (any dtype, bfloat16 and float8 included)."""
    flat = tensor.detach().contiguous().reshape(-1)
    if flat.device.type != "cpu":
        flat = flat.cpu()
    return memoryview(flat.view(torch.uint8).numpy())


class StreamingWriter:
    """Writes a safetensors file whose tensors are known in advance (key, dtype, shape) but produced one by one.

    The data goes to ``<path>.partial`` and replaces ``path`` only after every tensor was written and flushed, so a
    failed or stopped merge never leaves a half-written model under the output name."""

    def __init__(self, path: str, entries: Iterable[tuple[str, str, tuple]], metadata: Optional[dict] = None):
        self.path = path
        self.partial = path + ".partial"
        self.entries = list(entries)
        self.order = [key for key, _, _ in self.entries]
        if len(set(self.order)) != len(self.order):
            raise ValueError("duplicate tensor names in the output plan")
        header = {}
        offset = 0
        self.expected = {}
        for key, dtype, shape in self.entries:
            count = 1
            for size in shape:
                count *= int(size)
            nbytes = count * ITEM_SIZE[dtype]
            header[key] = {"dtype": dtype, "shape": [int(s) for s in shape], "data_offsets": [offset, offset + nbytes]}
            self.expected[key] = (dtype, tuple(int(s) for s in shape), nbytes)
            offset += nbytes
        if metadata:
            header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
        raw = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        raw += b" " * ((8 - len(raw) % 8) % 8)
        self.header_bytes = struct.pack("<Q", len(raw)) + raw
        self.total_bytes = len(self.header_bytes) + offset
        self._next = 0
        self._handle = None

    def __enter__(self):
        folder = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(folder, exist_ok=True)
        self._handle = open(self.partial, "wb")
        self._handle.write(self.header_bytes)
        return self

    def write(self, key: str, tensor: torch.Tensor) -> None:
        if self._next >= len(self.order) or self.order[self._next] != key:
            expected = self.order[self._next] if self._next < len(self.order) else "(none)"
            raise RuntimeError(f"tensor {key!r} written out of order (expected {expected!r})")
        dtype, shape, nbytes = self.expected[key]
        if ST_FROM_DTYPE.get(tensor.dtype) != dtype or tuple(tensor.shape) != shape:
            raise RuntimeError(
                f"tensor {key!r} is {ST_FROM_DTYPE.get(tensor.dtype)} {tuple(tensor.shape)}, the plan says {dtype} {shape}"
            )
        data = tensor_bytes(tensor)
        if data.nbytes != nbytes:
            raise RuntimeError(f"tensor {key!r} has {data.nbytes} bytes, expected {nbytes}")
        self._handle.write(data)
        self._next += 1

    def write_raw(self, key: str, data) -> None:
        """Stored bytes of a tensor copied unchanged (dtype and shape as planned)."""
        if self._next >= len(self.order) or self.order[self._next] != key:
            expected = self.order[self._next] if self._next < len(self.order) else "(none)"
            raise RuntimeError(f"tensor {key!r} written out of order (expected {expected!r})")
        nbytes = self.expected[key][2]
        if len(data) != nbytes:
            raise RuntimeError(f"tensor {key!r} has {len(data)} bytes, expected {nbytes}")
        self._handle.write(data)
        self._next += 1

    def finish(self) -> None:
        if self._next != len(self.order):
            raise RuntimeError(f"only {self._next} of {len(self.order)} tensors were written")
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        self._handle = None
        os.replace(self.partial, self.path)

    def abort(self) -> None:
        if self._handle is not None:
            try:
                self._handle.close()
            except OSError:
                pass
            self._handle = None
        try:
            if os.path.exists(self.partial):
                os.remove(self.partial)
        except OSError:
            pass

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None or self._handle is not None:
            self.abort()
        return False
