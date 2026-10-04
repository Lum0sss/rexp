"""Model/dataset asset registry: services CRUD and platform facts."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

from rexp.core.paths import Paths
from rexp.server import assets
from rexp.server.services import platform_facts
from tests.helpers import PlatformTestCase


class TestAssets(PlatformTestCase):
    def test_human_size_never_rounds_nonempty_assets_to_zero(self):
        from rexp.cli.main import _human_size

        self.assertEqual(_human_size(0), "0 B")
        self.assertEqual(_human_size(1), "1 B")
        self.assertEqual(_human_size(39887), "39.0 KiB")
        self.assertEqual(_human_size(1024), "1.0 KiB")
        self.assertEqual(_human_size(1024 ** 2), "1.0 MiB")
        self.assertEqual(_human_size(1024 ** 3), "1.0 GiB")

    def test_missing_download_sdk_does_not_reserve_asset_name(self):
        from unittest import mock

        with mock.patch.object(assets.importlib.util, "find_spec", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "platform Python"):
                assets.add_model(self._paths(), "can-reuse-name", repo_id="x/y")
        self.assertFalse((self.root / "models_store" / "can-reuse-name").exists())

    def test_failed_download_retries_same_name_and_keeps_error(self):
        from unittest import mock

        with mock.patch.object(assets, "_require_download_sdk"):
            with mock.patch.object(assets, "_download", side_effect=RuntimeError("first attempt failed")):
                first = assets.add_model(self._paths(), "retry-me", repo_id="x/y", background=False)
            self.assertEqual(first["status"], "failed")
            self.assertIn("failed", self.run_cli("model", "list").stdout)

            def success(repo_id, source, dest, kind=None):
                (dest / "weights.bin").write_bytes(b"ready")

            with mock.patch.object(assets, "_download", side_effect=success):
                second = assets.retry_model(self._paths(), "retry-me", background=False)
        self.assertEqual(second["status"], "ready")
        self.assertIn("first attempt failed", second["attempts"][0]["error"])
        self.assertEqual([item["name"] for item in assets.list_models(self._paths())], ["retry-me"])
        with self.assertRaisesRegex(ValueError, "only failed"):
            assets.retry_model(self._paths(), "retry-me", background=False)

    def test_huggingface_endpoint_selected_before_sdk_download(self):
        import os
        import urllib.request
        from unittest import mock

        calls = {}
        fake = ModuleType("huggingface_hub")
        fake.snapshot_download = lambda *args, **kwargs: calls.update(kwargs)
        with mock.patch.dict(os.environ, {"HF_ENDPOINT": ""}), mock.patch.object(
            urllib.request, "urlopen", side_effect=OSError("offline")
        ), mock.patch.dict(sys.modules, {"huggingface_hub": fake}):
            assets._download("x/y", "huggingface", Path("/tmp/unused"))
        self.assertEqual(calls["endpoint"], "https://hf-mirror.com")

    def _paths(self) -> Paths:
        return Paths(self.root)

    def _make_local_dir(self, name: str = "src") -> Path:
        d = Path(tempfile.mkdtemp(prefix="rexp_asset_")) / name
        d.mkdir(parents=True)
        (d / "weights.bin").write_bytes(b"x" * 100)
        (d / "config.json").write_text("{}", encoding="utf-8")
        return d

    def test_model_crud(self):
        src = self._make_local_dir()
        info = assets.add_model(self._paths(), "my-model", path=str(src), description="test model")
        self.assertEqual(info["name"], "my-model")
        self.assertTrue((self.root / "models_store" / "my-model" / "weights.bin").exists())

        self.assertEqual([m["name"] for m in assets.list_models(self._paths())], ["my-model"])

        got = assets.get_model(self._paths(), "my-model")
        self.assertEqual(got["source"], "local")
        self.assertEqual(got["description"], "test model")

        upd = assets.update_model(self._paths(), "my-model", description="updated", source="huggingface", repo_id="x/y")
        self.assertEqual(upd["description"], "updated")
        self.assertEqual(upd["repo_id"], "x/y")

        with self.assertRaises(ValueError):
            assets.add_model(self._paths(), "my-model", path=str(src))

        rem = assets.remove_model(self._paths(), "my-model")
        self.assertTrue(rem["removed"])
        self.assertFalse((self.root / "models_store" / "my-model").exists())

    def test_dataset_crud(self):
        src = self._make_local_dir()
        assets.add_dataset(self._paths(), "ds1", path=str(src))
        self.assertEqual([d["name"] for d in assets.list_datasets(self._paths())], ["ds1"])
        self.assertTrue((self.root / "datasets_store" / "ds1" / "weights.bin").exists())
        assets.remove_dataset(self._paths(), "ds1")

    def test_name_validation_and_traversal_guard(self):
        with self.assertRaises(ValueError):
            assets.add_model(self._paths(), "../evil", path=str(self._make_local_dir()))
        with self.assertRaises(ValueError):
            assets.add_model(self._paths(), "bad/name", path=str(self._make_local_dir()))
        with self.assertRaises(ValueError):
            assets.remove_model(self._paths(), "..")
        with self.assertRaises(FileNotFoundError):
            assets.remove_model(self._paths(), "missing")

    def test_facts_include_assets(self):
        assets.add_model(self._paths(), "m1", path=str(self._make_local_dir()))
        assets.add_dataset(self._paths(), "d1", path=str(self._make_local_dir()))
        facts = platform_facts(self._paths())
        self.assertEqual([m["name"] for m in facts["models"]], ["m1"])
        self.assertEqual([d["name"] for d in facts["datasets"]], ["d1"])
        self.assertTrue(str(self.root.resolve()) in facts["models"][0]["path"])

    def test_repo_download_is_async_with_status(self):
        import time
        from unittest import mock

        from rexp.server import assets as assets_mod

        def fake_download(repo_id, source, dest, kind=None):
            time.sleep(0.3)
            (dest / "model.safetensors").write_bytes(b"y" * 1000)

        with mock.patch.object(assets_mod, "_require_download_sdk"), mock.patch.object(
            assets_mod, "_hf_endpoint", return_value="https://example.test"
        ), mock.patch.object(assets_mod, "_download", side_effect=fake_download):
            info = assets_mod.add_model(self._paths(), "dl-model", source="huggingface", repo_id="x/y")
            self.assertEqual(info["status"], "downloading")
            deadline = time.time() + 10
            got = info
            while time.time() < deadline:
                got = assets_mod.get_model(self._paths(), "dl-model")
                if got.get("status") == "ready":
                    break
                time.sleep(0.2)
        self.assertEqual(got["status"], "ready")
        self.assertGreater(got["size_bytes"], 0)
        self.assertEqual(got["download"]["message"], "download complete")

    def test_download_failure_sets_status(self):
        import time
        from unittest import mock

        from rexp.server import assets as assets_mod

        def boom(repo_id, source, dest, kind=None):
            raise RuntimeError("network down")

        with mock.patch.object(assets_mod, "_require_download_sdk"), mock.patch.object(
            assets_mod, "_hf_endpoint", return_value="https://example.test"
        ), mock.patch.object(assets_mod, "_download", side_effect=boom):
            assets_mod.add_model(self._paths(), "bad-model", source="huggingface", repo_id="x/y")
            deadline = time.time() + 10
            got = {}
            while time.time() < deadline:
                got = assets_mod.get_model(self._paths(), "bad-model")
                if got.get("status") == "failed":
                    break
                time.sleep(0.2)
        self.assertEqual(got["status"], "failed")
        self.assertIn("network down", got["download"]["error"])

    def test_blocking_download_finishes_before_return(self):
        from unittest import mock

        def fake_download(repo_id, source, dest, kind=None):
            (dest / "weights.bin").write_bytes(b"done")

        with mock.patch.object(assets, "_require_download_sdk"), mock.patch.object(
            assets, "_download", side_effect=fake_download
        ):
            info = assets.add_model(self._paths(), "blocking", repo_id="x/y", background=False)
        self.assertEqual(info["status"], "ready")
        self.assertGreaterEqual(info["size_bytes"], 4)
        self.assertEqual((self.root / "models_store" / "blocking" / "weights.bin").read_bytes(), b"done")
        self.assertEqual(assets.get_model(self._paths(), "blocking")["status"], "ready")

    def test_finalize_ignores_asset_removed_during_write(self):
        import shutil
        from unittest import mock

        dest = self.root / "models_store" / "removed-while-finishing"
        dest.mkdir(parents=True)
        (dest / "asset.yaml").write_text("status: downloading\n", encoding="utf-8")

        def remove_then_fail(*args):
            shutil.rmtree(dest)
            raise FileNotFoundError(dest)

        with mock.patch.object(assets, "_write_manifest", side_effect=remove_then_fail):
            assets._finalize_download(dest, None)
        self.assertFalse(dest.exists())

    def test_dataset_download_uses_repo_type_dataset(self):
        from unittest import mock

        from rexp.server import assets as assets_mod
        calls = {}

        def fake_mscope(repo_id, local_dir=None, repo_type=None, **kw):
            calls["repo_type"] = repo_type
            return str(local_dir)

        fake_module = ModuleType("modelscope")
        fake_module.snapshot_download = fake_mscope
        with mock.patch.dict(sys.modules, {"modelscope": fake_module}):
            assets_mod._download("modelscope/gsm8k", "modelscope", Path("x"), kind="dataset")
        self.assertEqual(calls["repo_type"], "dataset")

        with mock.patch.dict(sys.modules, {"modelscope": fake_module}):
            assets_mod._download("some/model", "modelscope", Path("x"), kind="model")
        self.assertIsNone(calls["repo_type"])

    def test_mark_stale_downloads_on_startup(self):
        from rexp.server.assets import get_model, mark_stale_downloads

        d = self.root / "models_store" / "zombie"
        d.mkdir(parents=True)
        (d / "asset.yaml").write_text(
            "kind: model\nname: zombie\nstatus: downloading\n", encoding="utf-8"
        )
        marked = mark_stale_downloads(self._paths())
        self.assertEqual(marked, 1)
        got = get_model(self._paths(), "zombie")
        self.assertEqual(got["status"], "failed")
        self.assertIn("restart", got["download"]["error"])

    def test_default_source_is_modelscope_for_download_local_for_path(self):
        import time
        from unittest import mock

        from rexp.server import assets as assets_mod

        # repo-id without source -> modelscope
        with mock.patch.object(assets_mod, "_require_download_sdk"), mock.patch.object(
            assets_mod, "_download", side_effect=lambda *a: (_ for _ in ()).throw(RuntimeError("nope"))
        ):
            info = assets_mod.add_model(self._paths(), "dl-default", repo_id="x/y")
        self.assertEqual(info["source"], "modelscope")
        deadline = time.time() + 5
        while assets_mod.get_model(self._paths(), "dl-default")["status"] == "downloading" and time.time() < deadline:
            time.sleep(0.05)
        assets_mod.remove_model(self._paths(), "dl-default")

        # path without source -> local
        info2 = assets_mod.add_model(self._paths(), "path-default", path=str(self._make_local_dir()))
        self.assertEqual(info2["source"], "local")
        assets_mod.remove_model(self._paths(), "path-default")

    def test_download_stall_marks_failed(self):
        import time
        from unittest import mock

        from rexp.server import assets as assets_mod

        def never_progress(repo_id, source, dest, kind=None):
            time.sleep(5)  # never writes files; monitor should declare a stall

        with mock.patch.object(assets_mod, "_require_download_sdk"), mock.patch.object(
            assets_mod, "_hf_endpoint", return_value="https://example.test"
        ), mock.patch.object(assets_mod, "_PROGRESS_INTERVAL", 0.1), mock.patch.object(
            assets_mod, "_STALL_SECONDS", 0.5
        ), mock.patch.object(assets_mod, "_download", side_effect=never_progress):
            assets_mod.add_model(self._paths(), "stall-model", source="huggingface", repo_id="x/y")
            deadline = time.time() + 8
            got = {}
            while time.time() < deadline:
                got = assets_mod.get_model(self._paths(), "stall-model")
                if got.get("status") == "failed":
                    break
                time.sleep(0.1)
        self.assertEqual(got["status"], "failed")
        self.assertIn("stalled", got["download"]["error"])


if __name__ == "__main__":
    unittest.main()
