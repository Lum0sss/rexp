"""Correctness test for the experiment itself (pytest/unittest compatible)."""

import unittest

import yaml


class TestConfig(unittest.TestCase):
    def test_smoke_config_loads(self):
        with open("configs/smoke.yaml", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        self.assertEqual(data["experiment"]["name"], "toy")


if __name__ == "__main__":
    unittest.main()

