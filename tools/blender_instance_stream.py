"""Write Blender placement records to geometry.bin in dependency-graph order."""

from __future__ import annotations

import json
import struct
from typing import Any, BinaryIO


class InstanceStream:
    """Intern equal object properties, never transforms or placement identities."""

    # Template, Cycles object index, random ID, particle index, full column-major
    # transform, generated coordinates, UV, persistent ID. All little-endian.
    record = struct.Struct("<4I16f3f2f8i")

    def __init__(self, stream: BinaryIO, chunk_records: int = 16384) -> None:
        if chunk_records <= 0:
            raise ValueError("instance chunk size must be positive")
        self._stream = stream
        self._chunk_size = self.record.size * chunk_records
        self._buffer = bytearray()
        self._chunks: list[dict[str, int]] = []
        self._templates: list[dict[str, Any]] = []
        self._indices: dict[str, int] = {}
        self._count = 0

    def __len__(self) -> int:
        return self._count

    def append(self, instance: dict[str, Any]) -> None:
        template = instance.copy()
        sync = template["cycles_sync"] = instance["cycles_sync"].copy()
        index = sync.pop("object_index")
        random_id = template.pop("random_id")
        particle = template.pop("particle_index")
        transform = template.pop("transform")
        generated = template.pop("dupli_generated")
        uv = template.pop("dupli_uv")
        persistent = template.pop("persistent_id")
        if (len(transform), len(generated), len(uv), len(persistent)) != (16, 3, 2, 8):
            raise ValueError("invalid Blender placement field length")
        key = json.dumps(template, allow_nan=False, separators=(",", ":"))
        ordinal = self._indices.get(key)
        if ordinal is None:
            ordinal = len(self._templates)
            self._templates.append(template)
            self._indices[key] = ordinal
        self._buffer.extend(self.record.pack(
            ordinal, index, random_id, particle, *transform, *generated, *uv, *persistent
        ))
        self._count += 1
        if len(self._buffer) >= self._chunk_size:
            self._flush()

    def _flush(self) -> None:
        if self._buffer:
            self._chunks.append({
                "offset": self._stream.tell(),
                "count": len(self._buffer) // self.record.size,
            })
            self._stream.write(self._buffer)
            self._buffer.clear()

    def finish(self) -> dict[str, Any]:
        self._flush()
        return {
            "record_bytes": self.record.size,
            "count": len(self),
            "templates": self._templates,
            "chunks": self._chunks,
        }
