"""Unit tests for zero-agent collectors and GPU HealthProbe (4080S P8 Gen1 fix & excludedGpus)."""
from __future__ import annotations

import unittest

from rexp.hub.kernel.store import TelemetryStore
from rexp.hub.plugins.collectors.health_probe import HealthProbeCollector, parse_gpu_health_output
from rexp.hub.plugins.collectors.linux_cpu import build_linux_cpu_script, parse_cpu_stat_line
from rexp.hub.plugins.collectors.nvidia_smi import (
    parse_combined_compute_apps_output,
    parse_compute_apps_output,
    parse_nvidia_smi_line,
)
from rexp.hub.plugins.collectors.win_cpu import build_win_cpu_command


class TestCollectorsAndHealth(unittest.TestCase):
    def test_nvidia_smi_and_cpu_parsers(self):
        line = "1, GPU-4080S-UUID, NVIDIA GeForce RTX 4080 SUPER, 82, 24100, 32760, 285.4, 320.0, 68, 62, 2550, P2"
        parsed = parse_nvidia_smi_line(line)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["index"], 1)
        self.assertEqual(parsed["name"], "RTX 4080 SUPER")
        self.assertEqual(parsed["util"], 82)
        self.assertEqual(parsed["memTotalMiB"], 32760)
        self.assertEqual(parsed["pstate"], "P2")

        nvml_err = parse_nvidia_smi_line("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.")
        self.assertIn("nvmlError", nvml_err)

        # Excluded faulty GPU printing `Unknown Error` MUST be skipped BEFORE _NVML_ERROR_RE!
        faulty_excluded_line = (
            "0, GPU-BAD, Tesla V100-SXM2-16GB, [Unknown Error], [N/A], [N/A], "
            "[Unknown Error], [N/A], [Unknown Error], [N/A], [N/A], [Unknown Error]"
        )
        self.assertIsNone(parse_nvidia_smi_line(faulty_excluded_line, excluded_gpus=[0]))
        # Same line on a NON-excluded GPU still triggers nvmlError
        self.assertIn("nvmlError", parse_nvidia_smi_line(faulty_excluded_line, excluded_gpus=[1]))

        procs = parse_compute_apps_output(
            "GPU-4080S-UUID, 13138, /usr/bin/python3, 24100\n"
            "No running processes found\n",
            pid_users={13138: "alice"},
        )
        self.assertEqual(len(procs), 1)
        self.assertEqual(procs[0]["pid"], 13138)
        self.assertEqual(procs[0]["name"], "python3")
        self.assertEqual(procs[0]["user"], "alice")

        cpu = parse_cpu_stat_line("CPUSTAT 4.25 32 17179869184 68719476736 3.12 0")
        self.assertIsNotNone(cpu)
        self.assertEqual(cpu["usedCores"], 4.25)
        self.assertEqual(cpu["cores"], 32.0)
        self.assertFalse(cpu["isContainer"])

        self.assertIn("CPUSTAT", build_linux_cpu_script(2))
        self.assertIn("-EncodedCommand", build_win_cpu_command(2000))

    def test_health_probe_4080s_idle_p8_gen1_not_false_positive(self):
        """Real 4080S idle power-saving (P8, PCIe Gen1 < Gen4, util 0%, 16.5W) MUST be healthy."""
        csv_idle_p8 = (
            "1, GPU-4080S-UUID, NVIDIA GeForce RTX 4080 SUPER, 00000000:86:00.0, "
            "1, 4, 16, 16, 36, 16.5, 0, 0x0000000000000001, P8"
        )
        report = parse_gpu_health_output(csv_idle_p8, "")
        self.assertEqual(report["status"], "healthy")
        self.assertEqual(report["findings"], [])
        self.assertEqual(len(report["gpus"]), 1)
        g = report["gpus"][0]
        self.assertEqual(g["pstate"], "P8")
        self.assertEqual(g["pcieGenCur"], 1)
        self.assertEqual(g["pcieGenMax"], 4)
        self.assertTrue(g["pciePowerSaving"])
        self.assertEqual(g["pcieStatus"], "idle_power_saving")

    def test_health_probe_legacy_12_col_idle_low_power_fallback(self):
        """Even without pstate column, util<=5 & power<=25W idle Gen1 is recognized as power-saving."""
        csv_legacy_idle = (
            "0, GPU-4080S-UUID, NVIDIA GeForce RTX 4080 SUPER, 00000000:86:00.0, "
            "1, 4, 16, 16, 35, 18.0, 2, 0x0000000000000001"
        )
        report = parse_gpu_health_output(csv_legacy_idle, "")
        self.assertEqual(report["status"], "healthy")
        self.assertTrue(report["gpus"][0]["pciePowerSaving"])

    def test_health_probe_active_load_p2_gen1_triggers_real_pcie_warning(self):
        """Under active load (P2, util 88%, 285W), PCIe Gen1 < Gen4 MUST trigger a warn finding."""
        csv_loaded_degraded = (
            "1, GPU-4080S-UUID, NVIDIA GeForce RTX 4080 SUPER, 00000000:86:00.0, "
            "1, 4, 16, 16, 71, 285.0, 88, 0x0000000000000000, P2"
        )
        report = parse_gpu_health_output(csv_loaded_degraded, "")
        self.assertEqual(report["status"], "warn")
        self.assertFalse(report["gpus"][0]["pciePowerSaving"])
        self.assertEqual(report["gpus"][0]["pcieStatus"], "degraded")
        self.assertEqual(len(report["findings"]), 1)
        self.assertEqual(report["findings"][0]["severity"], "warn")
        self.assertIn("Gen1", report["findings"][0]["message"])
        self.assertIn("Gen4", report["findings"][0]["message"])

    def test_health_probe_excluded_faulty_gpu_and_ecc_critical_on_active_gpu(self):
        csv_two_gpus = "\n".join(
            [
                # GPU 0: broken V100 excluded by config (even with degraded x8 & P2, must only record info)
                "0, GPU-V100-BAD, Tesla V100-SXM2-16GB, 00000000:83:00.0, 1, 3, 8, 16, 44, 40.0, 0, 0x0000000000000060, P2",
                # GPU 1: healthy 4080S at P8 Gen1 idle power-saving
                "1, GPU-4080S-OK, NVIDIA GeForce RTX 4080 SUPER, 00000000:86:00.0, 1, 4, 16, 16, 36, 16.2, 0, 0x0000000000000001, P8",
            ]
        )
        detail_for_bad_gpu = (
            "GPU 00000000:83:00.0\n"
            "  Remapping Failure Occurred : Yes\n"
            "  Current : Enabled\n"
            "GPU 00000000:86:00.0\n"
            "  Current : Disabled\n"
        )
        report = parse_gpu_health_output(
            csv_two_gpus,
            detail_for_bad_gpu,
            excluded_gpus=[0],
            excluded_gpu_reasons={"0": "hardware_fault"},
        )
        # Overall status stays healthy because GPU 0 is statically excluded and GPU 1 is healthy!
        self.assertEqual(report["status"], "healthy")
        self.assertTrue(report["gpus"][0]["excluded"])
        self.assertEqual(report["gpus"][0]["excludedReason"], "hardware_fault")
        self.assertFalse(report["gpus"][1]["excluded"])
        self.assertEqual(report["gpus"][1]["eccMode"], "Disabled")
        self.assertEqual([f["severity"] for f in report["findings"]], ["info"])

        # And on an active (non-excluded) GPU, uncorrectable ECC / remapping failure MUST be critical
        report_unexcluded = parse_gpu_health_output(csv_two_gpus, detail_for_bad_gpu)
        self.assertEqual(report_unexcluded["status"], "critical")

    def test_store_summary_excludes_excluded_gpus_from_totals(self):
        store = TelemetryStore(sqlite_path=":memory:")
        self.addCleanup(store.close)
        store.upsert_node(
            {
                "id": "kss-like",
                "provider": "static-ssh",
                "excludedGpus": [0],
                "excludedGpuReasons": {"0": "hardware_fault"},
            }
        )
        store.update_gpus(
            "kss-like",
            [
                {"index": 0, "uuid": "G0", "name": "V100", "util": 0, "memUsedMiB": 0, "memTotalMiB": 16384, "powerW": 30, "powerLimitW": 300, "tempC": 40},
                {"index": 1, "uuid": "G1", "name": "RTX 4080 SUPER", "util": 0, "memUsedMiB": 12, "memTotalMiB": 32760, "powerW": 17, "powerLimitW": 320, "tempC": 35},
            ],
        )
        snap = store.build_snapshot()
        self.assertEqual(snap["summary"]["totalGpus"], 1)
        self.assertEqual(snap["summary"]["idleGpus"], 1)
        self.assertEqual(snap["summary"]["excludedGpus"], 1)
        self.assertEqual(snap["summary"]["totalVramMiB"], 32760)
        g0, g1 = snap["nodes"][0]["gpus"]
        self.assertTrue(g0["excluded"])
        self.assertEqual(g0["excludedReason"], "hardware_fault")
        self.assertFalse(g1["excluded"])

    def test_health_probe_command_failure_empty_output_and_case_insensitive_bus_id(self):
        probe = HealthProbeCollector()

        class _FakeRunner:
            def __init__(self, responses):
                self._res = list(responses)

            def exec(self, _ssh, _cmd, timeout_s=20.0):
                return self._res.pop(0)

        # Failed SSH / nvidia-smi command MUST return critical, NEVER healthy!
        rep_fail = probe.probe_node(
            {"id": "n1", "ssh": {"alias": "n1"}, "noGpu": False},
            _FakeRunner([{"ok": False, "returncode": 255, "stdout": "", "stderr": "ssh: connection refused"}]),
        )
        self.assertEqual(rep_fail["status"], "critical")
        self.assertIn("connection refused", rep_fail["findings"][0]["message"])

        # Empty GPU output on a GPU node MUST return critical!
        rep_empty = probe.probe_node(
            {"id": "n1", "ssh": {"alias": "n1"}, "noGpu": False},
            _FakeRunner([
                {"ok": True, "returncode": 0, "stdout": "", "stderr": ""},
                {"ok": True, "returncode": 0, "stdout": "", "stderr": ""},
            ]),
        )
        self.assertEqual(rep_empty["status"], "critical")

        # Case-insensitive PCI Bus ID matching (lowercase hex in CSV vs uppercase in -q output)
        csv_low = "0, GPU-A, RTX 4080 SUPER, 00000000:86:00.a, 4, 4, 16, 16, 40, 20.0, 0, 0x0, P8"
        det_up = "GPU 00000000:86:00.A\n  Current : Enabled\n"
        rep_case = parse_gpu_health_output(csv_low, det_up)
        self.assertEqual(rep_case["gpus"][0]["eccMode"], "Enabled")

    def test_combined_compute_apps_with_ps_users_and_linux_cpu_inactive_fallback(self):
        combined = (
            "GPU-4080S-UUID, 13138, /usr/bin/python3, 24100\n"
            "---REXP-PS---\n"
            "  13138 researcher\n"
            "      1 root\n"
        )
        procs = parse_combined_compute_apps_output(combined)
        self.assertEqual(len(procs), 1)
        self.assertEqual(procs[0]["user"], "researcher")
        self.assertIn("i=${i:-0}", build_linux_cpu_script(2))


if __name__ == "__main__":
    unittest.main()
