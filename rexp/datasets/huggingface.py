"""HuggingFace dataset provider — offline-first (local cache only)."""

from __future__ import annotations

import os
from typing import Iterator, Optional

from rexp.datasets.base import DatasetProvider, register_dataset


@register_dataset("huggingface")
class HuggingFaceDataset(DatasetProvider):
    name = "huggingface"

    def __init__(
        self,
        name: str,
        split: Optional[str] = None,
        max_samples: Optional[int] = None,
        cache_dir: Optional[str] = None,
        **kwargs,
    ):
        self.name = name
        self.split = split
        self.max_samples = max_samples
        self.cache_dir = cache_dir
        self._ds = None

    def load(self) -> "HuggingFaceDataset":
        if self._ds is None:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")  # offline-first
            try:
                from datasets import load_dataset
            except ImportError:
                raise RuntimeError("the `datasets` package is not installed in this environment")
            self._ds = load_dataset(self.name, split=self.split, cache_dir=self.cache_dir)
        return self

    def length(self) -> int:
        self.load()
        return len(self._ds)

    def get_sample(self, index: int) -> dict:
        self.load()
        return self._ds[index]

    def iterate(self) -> Iterator[dict]:
        self.load()
        n = self.max_samples or len(self._ds)
        for i in range(n):
            yield self._ds[i]

    def metadata(self) -> dict:
        self.load()
        return {"name": self.name, "split": self.split, "rows": len(self._ds)}

