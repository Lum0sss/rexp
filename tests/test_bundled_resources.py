"""Packaged templates and skills remain available without a source checkout."""

from __future__ import annotations

from unittest import mock

from rexp.core.paths import Paths
from rexp.core import resources
from tests.helpers import PlatformTestCase


class TestBundledResources(PlatformTestCase):
    def test_installed_package_resources_are_available(self):
        paths = Paths(self.root)
        with mock.patch.object(resources, "_source_roots", return_value=iter(())):
            self.assertTrue((resources.template_root(paths) / "default" / "configs" / "smoke.yaml").is_file())
        self.assertTrue((resources.PACKAGE_ROOT / "skills" / "platform-operations" / "SKILL.md").is_file())
