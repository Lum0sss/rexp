"""Model/dataset asset registry: services CRUD + HTTP API + facts."""

import json
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from types import ModuleType

from rexp.core.paths import Paths
from rexp.server import assets
from rexp.server.services import platform_facts
from tests.helpers import PlatformTestCase


class TestAssets(PlatformTestCase):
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

        with mock.patch.object(assets_mod, "_download", side_effect=fake_download):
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

        with mock.patch.object(assets_mod, "_download", side_effect=boom):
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
        with mock.patch.object(assets_mod, "_download", side_effect=lambda *a: (_ for _ in ()).throw(RuntimeError("nope"))):
            info = assets_mod.add_model(self._paths(), "dl-default", repo_id="x/y")
        self.assertEqual(info["source"], "modelscope")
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

        with mock.patch.object(assets_mod, "_PROGRESS_INTERVAL", 0.1), mock.patch.object(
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

    def test_http_api_surface(self):
        from rexp.core.state_store import StateStore
        from rexp.server.api import PlatformApiServer

        store = StateStore(self._paths())
        api = PlatformApiServer(self._paths(), store, scheduler=None)
        api.start(host="127.0.0.1", port=8891)
        try:
            src = self._make_local_dir()
            req = urllib.request.Request(
                "http://127.0.0.1:8891/api/v1/models",
                data=json.dumps({"name": "api-model", "path": str(src)}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                self.assertEqual(resp.status, 201)
            with urllib.request.urlopen("http://127.0.0.1:8891/api/v1/models", timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual([m["name"] for m in data["models"]], ["api-model"])
            with urllib.request.urlopen("http://127.0.0.1:8891/api/v1/models/api-model", timeout=30) as resp:
                got = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(got["name"], "api-model")
            req = urllib.request.Request(
                "http://127.0.0.1:8891/api/v1/models/api-model/remove",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                self.assertEqual(resp.status, 200)
        finally:
            api.stop()
            store.close()


if __name__ == "__main__":
    unittest.main()
