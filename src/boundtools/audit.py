"""Tamper-evident, hash-chained audit log.

    hash_n = SHA-256( hash_{n-1} || canonical_json(record_n) )

This detects modification, deletion or re-ordering of a record by anyone who cannot also rewrite
every later record. It does NOT stop someone with full write access who recomputes the whole
chain: anchor ``head`` somewhere external (a ticket, WORM storage, a transparency log) for that.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64


def canonical_json(value: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, non-JSON types stringified."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def chain_hash(prev_hash: str, record: dict[str, Any]) -> str:
    return hashlib.sha256((prev_hash + canonical_json(record)).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AuditEntry:
    record: dict[str, Any]
    prev_hash: str
    hash: str


class AuditLog:
    """An append-only list of records, each chained to the one before it."""

    def __init__(self, entries: Iterable[AuditEntry] = ()) -> None:
        self._entries: list[AuditEntry] = list(entries)

    def append(self, record: dict[str, Any]) -> AuditEntry:
        # Round-trip through canonical JSON so the stored record is exactly what was hashed.
        frozen: dict[str, Any] = json.loads(canonical_json(record))
        prev = self.head
        entry = AuditEntry(record=frozen, prev_hash=prev, hash=chain_hash(prev, frozen))
        self._entries.append(entry)
        return entry

    @property
    def head(self) -> str:
        """Hash of the latest entry (or the genesis hash when empty)."""
        return self._entries[-1].hash if self._entries else GENESIS_HASH

    def verify(self) -> int | None:
        """Return the index of the first broken entry, or ``None`` if the chain is intact."""
        prev = GENESIS_HASH
        for i, entry in enumerate(self._entries):
            if entry.prev_hash != prev or chain_hash(prev, entry.record) != entry.hash:
                return i
            prev = entry.hash
        return None

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[AuditEntry]:
        return iter(self._entries)

    def __getitem__(self, index: int) -> AuditEntry:
        return self._entries[index]

    def to_jsonl(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8") as f:
            for e in self._entries:
                f.write(canonical_json({"record": e.record, "prev_hash": e.prev_hash, "hash": e.hash}) + "\n")

    @classmethod
    def from_jsonl(cls, path: str | Path) -> AuditLog:
        entries = []
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    entries.append(AuditEntry(record=d["record"], prev_hash=d["prev_hash"], hash=d["hash"]))
        return cls(entries)
