"""Local JSONL dataset provider (offline-first)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Optional

from rexp.datasets.base import DatasetProvider, register_dataset


@register_dataset("local_jsonl")
class LocalJsonlDataset(DatasetProvider):
    name = "local_jsonl"

    def __init__(self, path: str, max_samples: Optional[int] = None, **kwargs):
        self.path = Path(path)
        self.max_samples = max_samples
        self._rows: Optional[list[dict]] = None

    def load(self) -> "LocalJsonlDataset":
        if self._rows is None:
            if not self.path.exists():
                raise FileNotFoundError(f"dataset file not found: {self.path}")
            rows = []
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rows.append(json.loads(line))
                    if self.max_samples and len(rows) >= self.max_samples:
                        break
            self._rows = rows
        return self

    def length(self) -> int:
        self.load()
        return len(self._rows)

    def get_sample(self, index: int) -> dict:
        self.load()
        return self._rows[index]

    def iterate(self) -> Iterator[dict]:
        self.load()
        yield from self._rows

    def metadata(self) -> dict:
        self.load()
        return {"path": str(self.path), "rows": len(self._rows), "max_samples": self.max_samples}

