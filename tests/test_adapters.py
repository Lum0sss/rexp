"""Model adapter registration (no GPU required)."""

from __future__ import annotations

import unittest

from rexp.models.base import get_model_adapter


class TestAdapters(unittest.TestCase):
    def test_llada_and_dream_registered(self):
        from rexp.models.dream import DreamAdapter
        from rexp.models.llada import LLaDAAdapter

        self.assertIs(get_model_adapter("llada"), LLaDAAdapter)
        self.assertIs(get_model_adapter("dream"), DreamAdapter)


if __name__ == "__main__":
    unittest.main()
