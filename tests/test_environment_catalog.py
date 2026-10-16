"""Environment introductions, measured versions and compatible cache upgrades."""

import json
import os
import sqlite3
import sys
from unittest import mock

from rexp.core.config import load_nodes_config
from rexp.core.paths import Paths
from rexp.core.state_store import StateStore
from rexp.server import services
from tests.helpers import PlatformTestCase


class TestEnvironmentCatalog(PlatformTestCase):
    def register(self, description="通用文本评测；兼容性以项目依赖检查为准。"):
        self.run_cli("node", "env", "add", "text", "--python", sys.executable,
                     "--description", description)

    def cache(self):
        with_store = self.store()
        with_store.set_env_cache(
            "text", python=sys.executable, python_version="3.12.1", torch="2.5.0",
            packages={"torch": "2.5.0", "Transformers": "4.48.0", "numpy": "2.1.0",
                      "huggingface_hub": "0.28.0", "custom-library": "1.2"},
        )
        with_store.close()

    def test_summary_and_detail_share_purpose_and_measured_versions(self):
        self.register()
        self.cache()
        summary = json.loads(self.run_cli("node", "env", "list", "--json").stdout)[0]
        detail = json.loads(self.run_cli("node", "env", "show", "text", "--json").stdout)
        self.assertEqual(summary["key_packages"]["transformers"], "4.48.0")
        self.assertEqual(summary["key_packages"]["huggingface-hub"], "0.28.0")
        self.assertNotIn("custom-library", summary["key_packages"])
        self.assertNotIn("packages", summary)
        self.assertEqual(detail["packages"]["custom-library"], "1.2")
        for key, value in summary.items():
            self.assertEqual(detail[key], value)
        facts = services.platform_facts(Paths(self.root))
        self.assertEqual(facts["environments"][0], summary)
        human = self.run_cli("node", "env", "list").stdout
        self.assertIn("通用文本评测", human)
        self.assertIn("transformers=4.48.0", human)

    def test_update_only_changes_description(self):
        self.register()
        self.cache()
        store = self.store()
        before_cache = store.get_env_cache("text")
        before = load_nodes_config(Paths(self.root)).environments["text"].model_dump()
        self.run_cli("node", "env", "update", "text", "--description", " 中文评测，可复用 ")
        after = load_nodes_config(Paths(self.root)).environments["text"].model_dump()
        self.assertEqual(after, {**before, "description": "中文评测，可复用"})
        self.assertEqual(store.get_env_cache("text"), before_cache)
        store.close()
        result = self.run_cli("node", "env", "update", "text", "--description", "  ", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(load_nodes_config(Paths(self.root)).environments["text"].description, "中文评测，可复用")

    def test_readding_same_binding_keeps_description(self):
        self.register()
        self.run_cli("node", "env", "add", "text", "--python", sys.executable)
        self.assertIn("通用文本评测", load_nodes_config(Paths(self.root)).environments["text"].description)

    def test_refresh_replaces_cached_inventory_and_exposes_errors(self):
        self.register()
        self.cache()
        with mock.patch("rexp.core.provenance.environment_snapshot", return_value={"python": "3.12.2"}), \
             mock.patch("rexp.core.provenance.installed_packages", return_value={"packages": {"numpy": "2.2"}}) as probe:
            info = services.env_show(Paths(self.root), "text", refresh=True)
        probe.assert_called_once_with(sys.executable)
        self.assertEqual(info["key_packages"], {"numpy": "2.2"})
        self.assertEqual(info["python_version"], "3.12.2")
        self.assertIsNone(info["cuda_available"])
        with mock.patch("rexp.core.provenance.environment_snapshot", return_value={"python": "3.12.2"}), \
             mock.patch("rexp.core.provenance.installed_packages", return_value={
                 "packages": {}, "package_inventory_error": "interpreter failed"}):
            info = services.env_show(Paths(self.root), "text", refresh=True)
        self.assertIsNone(info["packages"])
        self.assertIsNone(info["key_packages"])
        self.assertEqual(info["package_inventory_error"], "interpreter failed")

    def test_refresh_uses_target_interpreter_and_metadata(self):
        self.register()
        info = json.loads(self.run_cli("node", "env", "show", "text", "--refresh", "--json").stdout)
        self.assertEqual(info["python"], sys.executable)
        self.assertTrue(info["python_version"])
        self.assertIn("pydantic", {k.lower(): v for k, v in info["packages"].items()})
        self.assertIsNone(info["package_inventory_error"])

    def test_unknown_environment_and_missing_description(self):
        self.run_cli("node", "env", "add", "text", "--python", sys.executable)
        self.cache()
        self.assertIn("description: —", self.run_cli("node", "env", "list").stdout)
        for args in (("show", "missing", "--json"), ("update", "missing", "--description", "用途")):
            result = self.run_cli("node", "env", *args, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("not registered", result.stdout)

    def test_old_database_migrates_without_losing_cache(self):
        paths = Paths(self.root)
        conn = sqlite3.connect(str(paths.state_db()))
        conn.execute("DROP TABLE env_cache")
        conn.execute("CREATE TABLE env_cache (name TEXT PRIMARY KEY, python TEXT, python_version TEXT, "
                     "torch TEXT, cuda TEXT, cuda_available INTEGER, detected_at TEXT)")
        conn.execute("INSERT INTO env_cache (name, python_version) VALUES ('old', '3.12')")
        conn.commit()
        conn.close()
        store = StateStore(paths)
        self.assertEqual(store.get_env_cache("old")["python_version"], "3.12")
        self.assertIsNone(store.get_env_cache("old")["packages"])
        store.set_env_cache("old", packages={"numpy": "2.0"})
        self.assertEqual(json.loads(store.get_env_cache("old")["packages"]), {"numpy": "2.0"})
        store.close()

    def test_unresolved_interpreter_is_unknown_instead_of_empty_inventory(self):
        self.run_cli("node", "env", "add", "text", "--python", str(self.root / "missing-python"))
        info = services.env_show(Paths(self.root), "text", refresh=True)
        self.assertIsNone(info["packages"])
        self.assertIsNone(info["cuda_available"])
        self.assertIn("resolve", info["package_inventory_error"])
        human = self.run_cli("node", "env", "list").stdout
        self.assertIn("unknown", human)
        self.assertIn("probe error", human)

    def test_local_package_takes_priority_over_inherited_version(self):
        from rexp.core.provenance import installed_packages
        from rexp.server.dependencies import check_project_dependencies

        # Model a local environment inheriting another site-packages directory.
        # Case and punctuation variants are the same distribution identity.
        sites = [self.root / "local-site", self.root / "inherited-site"]
        for site, name, version in zip(sites, ("Demo_Lib", "demo-lib"), ("2.0", "1.0")):
            metadata = site / f"demo_lib-{version}.dist-info" / "METADATA"
            metadata.parent.mkdir(parents=True)
            metadata.write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")
        self.register()
        self.create_project()
        (self.root / "research/p1/v1/requirements.txt").write_text("demo-lib>=2\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"PYTHONPATH": os.pathsep.join(map(str, sites))}):
            inventory = installed_packages(sys.executable)["packages"]
            report = check_project_dependencies(Paths(self.root), "p1", "v1", "text")
        self.assertEqual(inventory["Demo_Lib"], "2.0")
        self.assertNotIn("demo-lib", inventory)
        self.assertTrue(report["ready"])
        self.assertEqual(report["requirements"][0]["installed"], "2.0")
