"""Dataset provider registry (offline-first)."""

from rexp.datasets.base import DatasetProvider, get_dataset_provider, register_dataset

__all__ = ["DatasetProvider", "get_dataset_provider", "register_dataset"]

