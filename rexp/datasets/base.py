"""Dataset provider interface. Research code only sees this API."""

from __future__ import annotations

from typing import Any, Iterator


class DatasetProvider:
    name: str = "base"

    def load(self) -> "DatasetProvider":
        raise NotImplementedError

    def length(self) -> int:
        raise NotImplementedError

    def get_sample(self, index: int) -> Any:
        raise NotImplementedError

    def iterate(self) -> Iterator[Any]:
        for i in range(self.length()):
            yield self.get_sample(i)

    def metadata(self) -> dict:
        return {}


_DATASET_REGISTRY: dict[str, type[DatasetProvider]] = {}


def register_dataset(provider: str):
    def deco(cls):
        _DATASET_REGISTRY[provider] = cls
        return cls

    return deco


def get_dataset_provider(provider: str) -> type[DatasetProvider]:
    if provider not in _DATASET_REGISTRY:
        raise KeyError(
            f"dataset provider '{provider}' is not registered. Available: {sorted(_DATASET_REGISTRY) or 'none'}"
        )
    return _DATASET_REGISTRY[provider]

