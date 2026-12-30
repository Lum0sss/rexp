"""100% Real White-Box Pure-Function & Repo Hygiene Tests (ZERO mocks)."""
from __future__ import annotations

from email.message import Message
import errno
import json
import os
from pathlib import Path
import re
import tempfile
import unittest

from rexp.hub.kernel.contracts import (
    SubmitJobSpec,
    _is_secret_key_name,
    build_allowed_log_roots,
    build_safe_remote_log_tail_cmd,
    compute_physical_to_slurm_index,
    is_safe_local_log_path,
    is_safe_remote_log_path,
    map_slurm_state,
    normalize_node,
    read_local_log_tail,
    sanitize_node_for_client,
    validate_log_path,
    validate_time_limit,
    validate_workdir,
)
from rexp.hub.kernel.ssh_runner import (
    validate_ssh_host,
    validate_ssh_jump_host,
    validate_ssh_token,
    validate_ssh_user,
)
from rexp.hub.plugins.auth.forward_auth import ForwardAuthPlugin
from rexp.hub.plugins.collectors.health_probe import normalize_pcie_bus_id, parse_gpu_health_output
from rexp.hub.plugins.collectors.linux_cpu import build_linux_cpu_script, parse_cpu_stat_line
from rexp.hub.plugins.collectors.nvidia_smi import (
    _PMON_MARKER,
    build_compute_apps_probe_cmd,
    parse_combined_compute_apps_and_pmon,
    parse_combined_compute_apps_with_rc,
    parse_nvidia_smi_line,
    parse_pmon_output,
)
from rexp.hub.plugins.collectors.win_cpu import build_win_cpu_command
from rexp.hub.plugins.schedulers.slurm import (
    SLURM_NO_VAL,
    _gpu_type_for_index,
    _time_limit_to_sleep_seconds,
    build_sbatch_argv,
    expand_slurm_hostlist,
    parse_gres_spec,
    parse_sacct_json,
    parse_scontrol_nodes_json,
    parse_squeue_json,
)
from tools import run_test_shard

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestWhiteboxSlurmParsers(unittest.TestCase):
    def test_parse_gres_spec_anchored_rejects_vgpu_and_supports_colon_syntax(self) -> None:
        self.assertEqual(parse_gres_spec("vgpu:2,mig_gpu:1")["total"], 0)
        self.assertEqual(parse_gres_spec("gres:gpu:2")["total"], 2)
        parsed = parse_gres_spec("gpu:v100_faulty:1(S:0),gpu:rtx4080s:1(S:0)")
        self.assertEqual(parsed["total"], 2)
        self.assertEqual(parsed["byType"], {"v100_faulty": 1, "rtx4080s": 1})
        used = parse_gres_spec("gres/gpu:rtx4090:2(IDX:0,2-3)")
        self.assertEqual(used["indices"], [0, 2, 3])
        self.assertEqual(_gpu_type_for_index({"rtx4090": 2}, 5), "generic")
        self.assertEqual(_gpu_type_for_index({"rtx4090": 2}, -1), "generic")

    def test_parse_scontrol_nodes_integer_zero_drain_and_cpu_load_and_errors(self) -> None:
        payload = {
            "nodes": [
                {
                    "name": "node-mixed-a",
                    "hostname": "node-mixed-a",
                    "state": ["IDLE", "DEGRADED"],
                    "partitions": ["zone-a"],
                    "features": ["bf16", "fp8"],
                    "cpus": 32,
                    "real_memory": 128000,
                    "cpu_load": {"set": True, "infinite": False, "number": 125},
                    "boot_time": {"set": True, "infinite": False, "number": 1700000000},
                    "slurmd_start_time": {"set": True, "infinite": False, "number": 1700000010},
                    "gres": "gpu:v100_faulty:1(S:0),gpu:rtx4080s:1(S:0)",
                    "gres_used": "gpu:v100_faulty:0(IDX:N/A),gpu:rtx4080s:0(IDX:N/A)",
                    "drained_tres": [
                        {
                            "tres_name": "gres/gpu:v100_faulty",
                            "index": 0,  # integer 0 MUST NOT be dropped!
                            "reason": "hardware_fault:dead_v100",
                            "uuid": "GPU-FAULT-0",
                        }
                    ],
                },
                {
                    "name": "offline-node",
                    "state": ["POWERED_DOWN"],
                    "partitions": ["zone-a"],
                    "gres": "gpu:rtx3090:2(S:0)",
                    "gres_used": "gpu:rtx3090:0(IDX:N/A)",
                },
            ],
            "errors": [],
        }
        nodes = parse_scontrol_nodes_json(payload)
        self.assertEqual(len(nodes), 2)
        mixed_node = nodes[0]
        self.assertEqual(mixed_node["cpuLoad"], 125)
        self.assertEqual(len(mixed_node["drainedGpus"]), 1)
        self.assertEqual(mixed_node["drainedGpus"][0]["index"], 0)
        self.assertEqual(mixed_node["availableGpuTypes"]["rtx4080s"], 1)
        self.assertEqual(mixed_node["availableGpuTypes"]["v100_faulty"], 0)
        self.assertEqual(mixed_node["slurmdStartTime"], 1700000010)
        # POWERED_DOWN node must have 0 available GPUs
        self.assertEqual(nodes[1]["availableGpus"], 0)
        self.assertEqual(nodes[1]["availableGpuTypes"], {"rtx3090": 0})

        with self.assertRaises(RuntimeError):
            parse_scontrol_nodes_json({"nodes": [], "errors": [{"error": "slurmctld unreachable"}]})

    def test_parse_squeue_and_sacct_features_mem_fallback_and_comment_normalization(self) -> None:
        sq = parse_squeue_json(
            {
                "jobs": [
                    {
                        "job_id": 42,
                        "name": "train",
                        "user_name": "alice",
                        "job_state": ["RUNNING", "COMPLETING"],
                        "state_reason": "None",
                        "nodes": "node-[01-02]",
                        "gres_detail": ["gpu:rtx4090:1(IDX:0)"],  # len mismatch vs 2 nodes!
                        "features": "bf16&fp8&!v100&!rtx2080ti",
                        "cpus": {"set": True, "number": 4},
                        "memory_per_node": {"set": True, "number": 0},
                        "memory_per_cpu": {"set": True, "number": 2048},
                        "comment": {"job": "rexp:interactive"},
                        "standard_output": "/scratch/rexp-slurm-%j-%x-%u-%N.out",
                        "standard_error": "/scratch/rexp-slurm-%J.err",
                    }
                ]
            }
        )
        self.assertEqual(len(sq), 1)
        j = sq[0]
        self.assertEqual(j["state"], "verifying")
        self.assertEqual(j["stateReason"], "")
        self.assertEqual(j["requiredFeatures"], ["bf16", "fp8"])
        self.assertEqual(j["excludedFeatures"], ["v100", "rtx2080ti"])
        self.assertEqual(j["memoryMb"], 8192)
        self.assertEqual(j["comment"], "rexp:interactive")
        self.assertEqual(j["allocatedGpuIndicesByNode"], {})  # length mismatch did not zip falsely
        self.assertEqual(j["stdout"], "/scratch/rexp-slurm-42-train-alice-node-01.out")
        self.assertEqual(j["stderr"], "/scratch/rexp-slurm-42.err")

        sa = parse_sacct_json(
            {
                "jobs": [
                    {
                        "job_id": 43,
                        "name": "eval",
                        "user": "bob",
                        "state": {"current": ["FAILED+"], "reason": "None"},
                        "nodes": "node-mixed-a",
                        "constraints": "bf16&!v100",
                        "required": {"CPUs": 2, "memory_per_node": {"set": True, "number": 0}, "memory_per_cpu": {"set": True, "number": 1024}},
                        "time": {"submission": 1700000100, "start": SLURM_NO_VAL, "end": 1700000200, "elapsed": 10},
                        "tres": {
                            "allocated": [
                                {"type": "gres", "name": "gpu:rtx4090", "count": 1},
                                {"type": "gres", "name": "gpu:rtx5090", "count": 2},
                            ],
                            "requested": [{"type": "gres", "name": "gpu", "count": 8}],
                        },
                        "comment": {"job": "rexp:command"},
                        "stdout": "/scratch/rexp-slurm-%j-%N.out",
                        "stderr": "/scratch/rexp-slurm-%J.err",
                    }
                ]
            }
        )
        self.assertEqual(sa[0]["state"], "failed")
        self.assertEqual(sa[0]["comment"], "rexp:command")
        self.assertEqual(sa[0]["gpuCount"], 3)  # summed heterogeneous allocated TRES, ignored requested=8
        self.assertEqual(sa[0]["memoryMb"], 2048)
        self.assertIsNone(sa[0]["startTime"])
        self.assertEqual(sa[0]["stdout"], "/scratch/rexp-slurm-43-node-mixed-a.out")
        self.assertEqual(sa[0]["stderr"], "/scratch/rexp-slurm-43.err")

    def test_hostlist_and_time_limits_and_sbatch_argv(self) -> None:
        self.assertEqual(expand_slurm_hostlist("node-[01-03,05],node-mixed-a"), ["node-01", "node-02", "node-03", "node-05", "node-mixed-a"])
        self.assertEqual(_time_limit_to_sleep_seconds("1-12"), 36 * 3600)
        self.assertEqual(_time_limit_to_sleep_seconds("1-12:30"), 36 * 3600 + 30 * 60)
        self.assertEqual(_time_limit_to_sleep_seconds("05:30"), 5 * 60 + 30)
        self.assertEqual(_time_limit_to_sleep_seconds("45"), 45 * 60)
        self.assertEqual(validate_time_limit("1-12"), "1-12")
        self.assertEqual(validate_time_limit("1-12:30"), "1-12:30")
        with self.assertRaises(ValueError):
            validate_time_limit("1-12:75")

        spec = SubmitJobSpec.from_dict({
            "name": "t1",
            "command": "echo hi",
            "gpuCount": 1,
            "gpuType": "rtx4080s",
            "extraEnv": {"HF_TOKEN": "hf_super_secret_42", "WANDB_MODE": "offline"},
        })
        argv = build_sbatch_argv(spec, default_log_dir="/scratch")
        self.assertIn("--output=/scratch/rexp-slurm-%j.out", argv)
        self.assertIn("--export=ALL,HF_TOKEN,WANDB_MODE", argv)
        self.assertNotIn("hf_super_secret_42", " ".join(argv))


class TestWhiteboxCollectorsAndContracts(unittest.TestCase):
    def test_nvidia_smi_excluded_shielded_and_ps_rc(self) -> None:
        line_fault = '0, [Unknown Error], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A]'
        parsed = parse_nvidia_smi_line(line_fault, excluded_gpus=[0], excluded_gpu_reasons={"0": "hardware_fault"})
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertTrue(parsed["excluded"])
        self.assertEqual(parsed["index"], 0)
        self.assertEqual(parsed["uuid"], "excluded-gpu-0")
        self.assertEqual(parsed["name"], "Excluded GPU")

        # Non-excluded Unknown Error triggers nvmlError
        err = parse_nvidia_smi_line(line_fault, excluded_gpus=[])
        self.assertIn("nvmlError", err or {})

        # Bad pstate ignored
        ok_line = "1, GPU-4080S, NVIDIA GeForce RTX 4080 SUPER, 12, 1024, 32760, 45.2, 320.0, 40, 30, 2100, [N/A]"
        ok = parse_nvidia_smi_line(ok_line, excluded_gpus=[0])
        self.assertIsNotNone(ok)
        assert ok is not None
        self.assertIsNone(ok["pstate"])

        combined = (
            "GPU-4080S, 12345, /usr/bin/python3, 8192\n"
            "---REXP-PS---:0\n"
            "12345 verylongusername_researcher\n"
        )
        procs, rc, _ = parse_combined_compute_apps_with_rc(combined)
        self.assertEqual(rc, 0)
        self.assertEqual(len(procs), 1)
        self.assertEqual(procs[0]["user"], "verylongusername_researcher")

    def test_nvidia_smi_na_preserves_none_and_pmon_parsers(self) -> None:
        # P1 fix: [N/A] / [Not Supported] on util and memUsedMiB MUST preserve None (NOT coerce to 0)
        na_line = "0, GPU-NA, NVIDIA RTX PRO 6000, [N/A], [Not Supported], 97887, [N/A], 600.0, [N/A], [N/A], [N/A], [N/A]"
        parsed_na = parse_nvidia_smi_line(na_line)
        self.assertIsNotNone(parsed_na)
        assert parsed_na is not None
        self.assertIsNone(parsed_na["util"])
        self.assertIsNone(parsed_na["memUsedMiB"])
        self.assertEqual(parsed_na["memTotalMiB"], 97887)

        # 1. Real Linux 10-column pmon output with `#` headers, `-` sentinels, C/G/C+G, and idle GPU row
        pmon_linux_10 = (
            "# gpu         pid   type     sm    mem    enc    dec    jpg    ofa  command\n"
            "# Idx           #    C/G      %      %      %      %      %      %  name\n"
            "    0       18204      C     85     67      0      0      0      0  python3\n"
            "    0       18299      C      -      -      -      -      -      -  jupyter\n"
            "    1           -      -      -      -      -      -      -      -  -\n"
            "    2       22001    C+G     14      9      0      0      0      0  blender\n"
            "    2       22002      G      5      2      0      0      0      0  Xorg\n"
        )
        pm_map, pm_avail = parse_pmon_output(pmon_linux_10)
        self.assertTrue(pm_avail)
        self.assertEqual(pm_map[(0, 18204)]["smPct"], 85.0)
        self.assertEqual(pm_map[(0, 18204)]["memPct"], 67.0)
        self.assertEqual(pm_map[(0, 18204)]["type"], "C")
        self.assertIsNone(pm_map[(0, 18299)]["smPct"])
        self.assertIsNone(pm_map[(0, 18299)]["memPct"])
        self.assertEqual(pm_map[(0, 18299)]["type"], "C")
        self.assertEqual(pm_map[(2, 22001)]["type"], "C+G")
        self.assertEqual(pm_map[(2, 22001)]["smPct"], 14.0)
        self.assertEqual(pm_map[(2, 22002)]["type"], "G")

        # 2. Older 8-column pmon output (no jpg/ofa) and Windows multi-word command names
        pmon_win_8 = (
            "# gpu        pid  type    sm   mem   enc   dec   command\r\n"
            "# Idx          #   C/G     %     %     %     %   name\r\n"
            "    0       4120     G     1     0     0     0   Twinkle Tray.exe\r\n"
            "    0       9876   C+G    62    40     0     0   python.exe\r\n"
        )
        pm_win, pm_win_avail = parse_pmon_output(pmon_win_8)
        self.assertTrue(pm_win_avail)
        self.assertEqual(pm_win[(0, 4120)]["command"], "Twinkle Tray.exe")
        self.assertEqual(pm_win[(0, 9876)]["smPct"], 62.0)
        self.assertEqual(pm_win[(0, 9876)]["memPct"], 40.0)

        # 3. Empty / unsupported / NVML error outputs degrade cleanly to ({}, False)
        for bad_pmon in (
            "",
            "   \n",
            "Failed to initialize NVML: Unknown Error\n",
            "pmon is not supported on this device\n",
        ):
            bad_map, bad_avail = parse_pmon_output(bad_pmon)
            self.assertEqual(bad_map, {})
            self.assertFalse(bad_avail)

        # Header-only / all-idle output still reports pmon_available=True
        idle_only = (
            "# gpu         pid   type     sm    mem    enc    dec    jpg    ofa  command\n"
            "# Idx           #    C/G      %      %      %      %      %      %  name\n"
            "    0           -      -      -      -      -      -      -      -  -\n"
        )
        idle_map, idle_avail = parse_pmon_output(idle_only)
        self.assertEqual(idle_map, {})
        self.assertTrue(idle_avail)

        # 4. Combined Linux compute-apps + ps + pmon: attaches smPct/memPct AND keeps active pmon-only C procs
        combined_linux = (
            "GPU-0, 18204, /usr/bin/python3, 4096\n"
            "GPU-0, 18299, /usr/bin/jupyter, 2048\n"
            "---REXP-PS---:0\n"
            "18204 alice\n"
            "18299 carol\n"
            "55001 bob\n"
            f"{_PMON_MARKER}\n"
            "# gpu         pid   type     sm    mem    enc    dec    jpg    ofa  command\n"
            "# Idx           #    C/G      %      %      %      %      %      %  name\n"
            "    0       18204      C     85     67      0      0      0      0  python3\n"
            "    0       18299      C      -      -      -      -      -      -  jupyter\n"
            "    1       55001      C     42     18      0      0      0      0  cuda_worker\n"
            "    1       55002      G     20     10      0      0      0      0  Xorg\n"
        )
        procs, rc, _, _, avail = parse_combined_compute_apps_and_pmon(
            combined_linux,
            uuid_to_index={"GPU-0": 0, "GPU-1": 1},
            index_to_uuid={0: "GPU-0", 1: "GPU-1"},
        )
        self.assertEqual(rc, 0)
        self.assertTrue(avail)
        by_pid = {p["pid"]: p for p in procs}
        self.assertEqual(set(by_pid.keys()), {18204, 18299, 55001})  # Xorg (pure G) excluded!
        self.assertEqual(by_pid[18204]["smPct"], 85.0)
        self.assertEqual(by_pid[18204]["memPct"], 67.0)
        self.assertEqual(by_pid[18204]["user"], "alice")
        self.assertIsNone(by_pid[18299]["smPct"])
        self.assertEqual(by_pid[18299]["user"], "carol")
        self.assertEqual(by_pid[55001]["gpuUuid"], "GPU-1")
        self.assertEqual(by_pid[55001]["smPct"], 42.0)
        self.assertEqual(by_pid[55001]["memPct"], 18.0)
        self.assertEqual(by_pid[55001]["user"], "bob")
        self.assertTrue(by_pid[55001]["pmonOnly"])

        # Backward-compatible 3-tuple wrapper also attaches pmon and keeps ps parsing clean
        procs_legacy, rc_legacy, _ = parse_combined_compute_apps_with_rc(combined_linux)
        self.assertEqual(rc_legacy, 0)
        legacy_by_pid = {p["pid"]: p for p in procs_legacy}
        self.assertEqual(legacy_by_pid[18204]["smPct"], 85.0)
        self.assertEqual(legacy_by_pid[18204]["user"], "alice")

        # 5. Combined Windows output with CRLF and trailing space on marker line
        combined_win = (
            "GPU-WIN-0, 9876, C:\\venv\\python.exe, [N/A]\r\n"
            f"{_PMON_MARKER} \r\n"
            f"{pmon_win_8}"
        )
        win_procs, win_rc, _, _, win_avail = parse_combined_compute_apps_and_pmon(
            combined_win,
            uuid_to_index={"GPU-WIN-0": 0},
        )
        self.assertIsNone(win_rc)
        self.assertTrue(win_avail)
        self.assertEqual(len(win_procs), 1)
        self.assertEqual(win_procs[0]["smPct"], 62.0)
        self.assertEqual(win_procs[0]["memPct"], 40.0)

        # 6. Probe command builders for Linux & Windows: `-i` MUST come AFTER `pmon` (never `nvidia-smi -i ... pmon`)!
        cmd_lin = build_compute_apps_probe_cmd([1, 2], is_windows=False)
        self.assertIn("nvidia-smi -i 1,2 --query-compute-apps=", cmd_lin)
        self.assertIn("nvidia-smi pmon -i 1,2 -c 1 -s u", cmd_lin)
        self.assertNotIn("nvidia-smi -i 1,2 pmon", cmd_lin)
        self.assertIn(f"'{_PMON_MARKER}':$pmon_rc", cmd_lin)
        # Legacy string form also normalizes `-i` after `pmon`
        cmd_lin_str = build_compute_apps_probe_cmd(" -i 1,2", is_windows=False)
        self.assertIn("nvidia-smi pmon -i 1,2 -c 1 -s u", cmd_lin_str)
        self.assertNotIn("nvidia-smi -i 1,2 pmon", cmd_lin_str)

        cmd_win = build_compute_apps_probe_cmd([1], is_windows=True)
        self.assertIn("nvidia-smi -i 1 --query-compute-apps=", cmd_win)
        self.assertIn("nvidia-smi pmon -i 1 -c 1 -s u", cmd_win)
        self.assertNotIn("nvidia-smi -i 1 pmon", cmd_win)
        self.assertIn("REXP_PMON_FAILED", cmd_win)
        self.assertIn(_PMON_MARKER, cmd_win)

        # 7. Explicit pmon exit code marker (`---REXP-PMON---:0` vs `---REXP-PMON---:255` & `REXP_PMON_FAILED`)
        combined_rc0 = (
            "GPU-1, 18204, /usr/bin/python3, 4096\n"
            "---REXP-PS---:0\n"
            "18204 alice\n"
            f"{_PMON_MARKER}:0\n"
            "# gpu         pid   type     sm    mem    enc    dec    jpg    ofa  command\n"
            "# Idx           #    C/G      %      %      %      %      %      %  name\n"
            "    1       18204      C     85     67      0      0      0      0  python3\n"
        )
        p_rc0, apps_rc0, _, pm_rc0, avail_rc0 = parse_combined_compute_apps_and_pmon(
            combined_rc0, uuid_to_index={"GPU-1": 1}
        )
        self.assertEqual(apps_rc0, 0)
        self.assertTrue(avail_rc0)
        self.assertEqual(pm_rc0[(1, 18204)]["smPct"], 85.0)
        self.assertEqual(p_rc0[0]["smPct"], 85.0)

        combined_rc255 = (
            "GPU-1, 18204, /usr/bin/python3, 4096\n"
            "---REXP-PS---:0\n"
            "18204 alice\n"
            f"{_PMON_MARKER}:255\n"
            "# gpu         pid   type     sm    mem    enc    dec    jpg    ofa  command\n"
        )
        p_rc255, apps_rc255, _, pm_rc255, avail_rc255 = parse_combined_compute_apps_and_pmon(
            combined_rc255, uuid_to_index={"GPU-1": 1}
        )
        self.assertEqual(apps_rc255, 0)
        self.assertFalse(avail_rc255)
        self.assertEqual(pm_rc255, {})
        self.assertNotIn("smPct", p_rc255[0])

        combined_win_fail = (
            "GPU-WIN-0, 9876, C:\\venv\\python.exe, [N/A]\r\n"
            f"{_PMON_MARKER} \r\n"
            "REXP_PMON_FAILED\r\n"
        )
        _, _, _, pm_wf, avail_wf = parse_combined_compute_apps_and_pmon(
            combined_win_fail, uuid_to_index={"GPU-WIN-0": 0}
        )
        self.assertFalse(avail_wf)
        self.assertEqual(pm_wf, {})

        # 8. Real Windows WDDM raw output: Taskmgr.exe / WUDFHost.exe / dwm.exe (C+G) vs python.exe (C+G)
        from rexp.hub.plugins.schedulers.drain_guard import _is_windows_wddm_gui_proc

        raw_win_wddm = (
            "GPU-WIN-0, 1200, C:\\Windows\\System32\\Taskmgr.exe, [N/A]\r\n"
            "GPU-WIN-0, 1400, C:\\Windows\\System32\\WUDFHost.exe, [N/A]\r\n"
            "GPU-WIN-0, 2080, C:\\Windows\\System32\\dwm.exe, [N/A]\r\n"
            "GPU-WIN-0, 8836, C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe, [N/A]\r\n"
            "GPU-WIN-0, 9876, C:\\venv\\python.exe, [N/A]\r\n"
            "GPU-WIN-0, 4444, [Insufficient Permissions], [N/A]\r\n"
            f"{_PMON_MARKER} \r\n"
            "# gpu         pid   type     sm    mem    enc    dec    jpg    ofa  command\r\n"
            "# Idx           #    C/G      %      %      %      %      %      %  name\r\n"
            "    0        1200    C+G      8      3      0      0      0      0  Taskmgr.exe\r\n"
            "    0        1400    C+G      0      0      0      0      0      0  WUDFHost.exe\r\n"
            "    0        2080    C+G     12      5      0      0      0      0  dwm.exe\r\n"
            "    0        8836    C+G     14      6      0      0      0      0  chrome.exe\r\n"
            "    0        9876    C+G     65     38      0      0      0      0  python.exe\r\n"
            "    0        4444    C+G     58     30      0      0      0      0  [Insufficient Permissions]\r\n"
        )
        wddm_procs, _, _, _, wddm_avail = parse_combined_compute_apps_and_pmon(
            raw_win_wddm, uuid_to_index={"GPU-WIN-0": 0}
        )
        self.assertTrue(wddm_avail)
        w_by_pid = {p["pid"]: p for p in wddm_procs}
        self.assertEqual(w_by_pid[1200]["fullName"], r"C:\Windows\System32\Taskmgr.exe")
        self.assertTrue(_is_windows_wddm_gui_proc(w_by_pid[1200]))
        self.assertTrue(_is_windows_wddm_gui_proc(w_by_pid[1400]))
        self.assertTrue(_is_windows_wddm_gui_proc(w_by_pid[2080]))
        self.assertTrue(_is_windows_wddm_gui_proc(w_by_pid[8836]))
        self.assertFalse(_is_windows_wddm_gui_proc(w_by_pid[9876]))
        self.assertFalse(_is_windows_wddm_gui_proc(w_by_pid[4444]))

    def test_health_probe_excluded_before_nvml_pcie_norm_v100_and_throttle_0xe8(self) -> None:
        self.assertEqual(normalize_pcie_bus_id("0000:86:00.0"), "00000000:86:00.0")
        csv_out = "\n".join(
            [
                "0, [Unknown Error], Tesla V100, 0000:83:00.0, [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A]",
                "1, GPU-4080S, RTX 4080 SUPER, 0000:86:00.0, 1, 4, 16, 16, 36, 16.0, 0, 0x0000000000000004, P8",
            ]
        )
        detail_out = (
            "GPU 00000000:83:00.0\n"
            "    Pending Page Blacklist : Yes\n"
            "GPU 00000000:86:00.0\n"
            "    Current : Disabled\n"
        )
        report = parse_gpu_health_output(csv_out, detail_out, excluded_gpus=[0], excluded_gpu_reasons={"0": "hardware_fault"})
        self.assertEqual(report["status"], "healthy")  # sw_power_cap 0x04 & P8 Gen1 & excluded GPU 0 do NOT warn!
        self.assertEqual(report["gpus"][1]["eccMode"], "Disabled")

        # Now verify V100 Pending Page Blacklist, SRAM Uncorrectable, and 0x08 hw_slowdown DO trigger findings
        csv_bad = "0, GPU-V100, Tesla V100, 0000:83:00.0, 3, 3, 16, 16, 82, 260.0, 95, 0x0000000000000008, P0"
        detail_bad = (
            "GPU 00000000:83:00.0\n"
            "    Pending Page Blacklist : Yes\n"
            "    SRAM Uncorrectable : 2\n"
        )
        rep_bad = parse_gpu_health_output(csv_bad, detail_bad)
        self.assertEqual(rep_bad["status"], "critical")
        msgs = " ".join(f["message"] for f in rep_bad["findings"])
        self.assertIn("降频", msgs)
        self.assertIn("退役页", msgs)
        self.assertIn("SRAM", msgs)

    def test_linux_and_win_cpu_scripts(self) -> None:
        script = build_linux_cpu_script(2.0)
        self.assertTrue(script.startswith("env LC_ALL=C sh -c '"))
        self.assertIn("sleep 2;", script)
        self.assertIn("/proc/uptime", script)
        self.assertIsNotNone(parse_cpu_stat_line("CPUSTAT 4.50 16 8589934592 34359738368 1.25 0"))
        win_cmd = build_win_cpu_command(2000)
        self.assertTrue(win_cmd.startswith("powershell -NoProfile -NonInteractive -EncodedCommand "))
        self.assertLess(len(win_cmd), 7500)
        import base64
        decoded = base64.b64decode(win_cmd.split()[-1]).decode("utf-16-le")
        self.assertNotIn("Get-CimInstance", decoded)
        self.assertNotIn("Win32_Processor", decoded)
        self.assertIn("GetSystemTimes", decoded)
        self.assertIn("NtQueryInformationProcess", decoded)
        self.assertIn("WriteFile", decoded)
        # P1-3: Anc() probes HasExited BEFORE ls.Add(p), recognizes sshd-session, and checks GlobalMemoryStatusEx return
        self.assertIn("try{bool _=p.HasExited;ls.Add(p);}catch{p.Dispose();break;}", decoded)
        self.assertIn('nm=="sshd-session"', decoded)
        self.assertIn("if(!GlobalMemoryStatusEx(m))return new[]{0UL,0UL};", decoded)

    def test_slurm_zone_regex_and_sanitize_zone_labels_bidi_c1(self) -> None:
        from rexp.hub.kernel.store import TelemetryStore, sanitize_zone_labels
        from rexp.hub.plugins.providers.slurm_nodes import _resolve_slurm_zone

        # P2-6: reject bare "zone-" and invalid chars; accept valid zone-* ids
        self.assertIsNone(_resolve_slurm_zone(["zone-"], ["zone-"]))
        self.assertIsNone(_resolve_slurm_zone(["zone-!bad"], []))
        self.assertEqual(_resolve_slurm_zone(["zone-c*"], ["zone-a"]), "zone-c")
        self.assertEqual(_resolve_slurm_zone(["gpu"], ["zone-b"]), "zone-b")

        store = TelemetryStore(sqlite_path=":memory:")
        try:
            store.upsert_node({"id": "n1", "provider": "static-ssh", "name": "N1", "zone": "zone-a", "features": ["zone-a"], "os": "linux"})
            store.update_slurm_node_state("n1", slurm_zone="zone-")
            self.assertEqual(store.get_node("n1")["zone"], "zone-a")
            store.update_slurm_node_state("n1", slurm_zone="zone-c")
            self.assertEqual(store.get_node("n1")["zone"], "zone-c")
        finally:
            store.close()

        # P2-6: sanitize_zone_labels rejects C0, C1 (0x80..0x9F), and Unicode bidi controls
        cleaned = sanitize_zone_labels({
            "zone-a": "Zone A Main",
            "zone-c1": "Bad\x85C1",
            "zone-bidi": "Bad\u202eBidi",
            "zone-lri": "Bad\u2066Isolate",
            "zone\x90bad": "Good Value",
            "zone-b": "Zone B Lab",
        })
        self.assertEqual(cleaned, {"zone-a": "Zone A Main", "zone-b": "Zone B Lab"})

    def test_contracts_strict_parsing_secrets_and_mapping(self) -> None:
        self.assertEqual(map_slurm_state(["RUNNING", "COMPLETING"]), "verifying")
        self.assertEqual(map_slurm_state(["FAILED+", "COMPLETING"]), "failed")
        self.assertEqual(validate_workdir("/data/exp..v2/run"), "/data/exp..v2/run")
        with self.assertRaises(ValueError):
            validate_workdir("/data/../etc")

        with self.assertRaises(ValueError):
            SubmitJobSpec.from_dict({"name": "x", "command": "echo 1", "gpuCount": True})
        with self.assertRaises(ValueError):
            SubmitJobSpec.from_dict({"name": "x", "command": "echo 1", "extraEnv": {"SLURM_JOB_ID": "1"}})
        with self.assertRaises(ValueError):
            SubmitJobSpec.from_dict({"name": "x", "command": "echo 1", "extraEnv": {"PYTHONPATH": "/tmp"}})

        spec_f = SubmitJobSpec.from_dict({"name": "x", "command": "echo 1", "enforceNvlink": "false"})
        self.assertFalse(spec_f.enforce_nvlink)

        spec_exp = SubmitJobSpec.from_dict({
            "jobKind": "experiment",
            "name": "demo-v1",
            "project": "demo",
            "version": "v1",
            "config": "configs/base.yaml",
        })
        self.assertIn("rexp exec demo v1 --config=configs/base.yaml", spec_exp.command)
        with self.assertRaises(ValueError):
            SubmitJobSpec.from_dict({
                "jobKind": "experiment",
                "name": "demo-v1",
                "project": "demo",
                "version": "v1",
                "config": "--evil",
            })

        # Physical to Slurm index: identity when faulty GPU is still in gres.conf (slurm_total_gpus=2)
        self.assertEqual(compute_physical_to_slurm_index([0, 1], [0], slurm_total_gpus=2), {1: 1})
        self.assertEqual(compute_physical_to_slurm_index([0, 1], [0], slurm_total_gpus=1), {1: 0})

        # Recursive secret sanitization catches camelCase, ALL-CAPS, compound & hyphenated secret keys
        node = normalize_node({
            "id": "n1",
            "provider": "static-ssh",
            "excludedGpus": [True, 0],  # bool must be ignored!
            "meta": {"nested": {"apiKey": "secret1", "privateKey": "secret2", "safe": "ok"}},
        })
        self.assertEqual(node["excludedGpus"], [0])
        sanitized = sanitize_node_for_client(node)
        self.assertEqual(sanitized["meta"]["nested"], {"safe": "ok"})

        for secret_key in (
            "TOKEN_VALUE",
            "SECRET_ID",
            "PASSWORD_HASH",
            "SCNET_SK_V2",
            "AUTH_TOKEN_1",
            "my_api_key_v2",
            "nodePrivateKeyPem",
            "aws_access_key_id",
            "x-api-key",
        ):
            self.assertTrue(_is_secret_key_name(secret_key), f"Expected secret key {secret_key!r} to be flagged")
        for benign_key in (
            "gpu_count",
            "node_id",
            "max_tokens",
            "workdir",
            "gpu_type",
            "features",
            "job_id",
            "hostname",
            "allocatedGpuIndices",
            "extraEnvKeys",
        ):
            self.assertFalse(_is_secret_key_name(benign_key), f"Expected benign key {benign_key!r} NOT to be flagged")

        # P2-2: Commas in extra_env values are allowed (e.g. NCCL_IB_HCA), control chars still rejected
        spec_comma = SubmitJobSpec.from_dict({
            "name": "nccl-job",
            "command": "echo 1",
            "extraEnv": {"NCCL_IB_HCA": "mlx5_0,mlx5_1"},
        })
        self.assertEqual(spec_comma.extra_env["NCCL_IB_HCA"], "mlx5_0,mlx5_1")
        with self.assertRaises(ValueError):
            SubmitJobSpec.from_dict({"name": "bad-nl", "command": "echo 1", "extraEnv": {"FOO": "a\nb"}})

        # P1-1: Double-slash, /./, root-equality, and relative extra_log_roots hardening
        for bad_log in ("//etc/passwd", "/./etc/passwd", "/var//lib/slurm", "/scratch/./foo.out"):
            with self.assertRaises(ValueError, msg=f"validate_log_path should reject {bad_log!r}"):
                validate_log_path(bad_log)
            self.assertFalse(is_safe_remote_log_path(bad_log, allowed_roots=["/scratch", "/tmp", "/etc", "/var"]))
            self.assertFalse(is_safe_local_log_path(bad_log, allowed_roots=["/scratch", "/tmp", "/etc", "/var"]))

        # Root directory itself MUST be rejected (strictly inside root required)
        self.assertFalse(is_safe_remote_log_path("/tmp", allowed_roots=["/tmp"]))
        self.assertFalse(is_safe_remote_log_path("/tmp/", allowed_roots=["/tmp"]))
        self.assertTrue(is_safe_remote_log_path("/tmp/rexp-slurm-1.out", allowed_roots=["/tmp"]))
        self.assertFalse(is_safe_local_log_path("/tmp", allowed_roots=["/tmp"]))

        roots = build_allowed_log_roots(
            log_dir="/scratch",
            extra_log_roots=["relative/logs", "./local", "../escape", "/", "/data/slurm-logs"],
        )
        self.assertIn("/data/slurm-logs", roots)
        self.assertNotIn("relative/logs", roots)
        self.assertNotIn("./local", roots)
        self.assertNotIn("../escape", roots)
        self.assertNotIn("/", roots)
        banned_mnt = "/".join(("", "mnt", "nvme-" + "disk"))
        self.assertFalse(any(banned_mnt in r for r in roots), f"Hardcoded host path leaked into roots: {roots}")

        # P2-1: read_local_log_tail keeps single-line >max_bytes file tail & maps ELOOP -> PermissionError
        with tempfile.TemporaryDirectory() as td:
            single_line = Path(td) / "progress.log"
            single_line.write_text("X" * 500 + "TAIL_END", encoding="utf-8")
            content, count, truncated = read_local_log_tail(str(single_line), lines=5, max_bytes=64)
            self.assertTrue(truncated)
            self.assertEqual(count, 1)
            self.assertTrue(content.endswith("TAIL_END"))
            self.assertFalse(is_safe_local_log_path(td, allowed_roots=[td]))
            # Real symlink test (ZERO unittest.mock!) proving read_local_log_tail rejects symlinks with PermissionError
            link_path = Path(td) / "leaf_link.out"
            try:
                os.symlink(single_line, link_path)
            except OSError as exc:
                if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
                    pass
                else:
                    raise
            else:
                with self.assertRaises(PermissionError):
                    read_local_log_tail(str(link_path), lines=5)
            # Trailing newline / control chars must be rejected BEFORE strip
            self.assertFalse(is_safe_local_log_path(f"{single_line}\n", allowed_roots=[td]))
            self.assertFalse(is_safe_remote_log_path("/tmp/a.out\n", allowed_roots=["/tmp"]))

        # Remote cmd with empty valid roots must fail closed with exit 44
        empty_cmd = build_safe_remote_log_tail_cmd("/tmp/a.out", 10, allowed_roots=["/", "relative/bad"])
        self.assertIn("exit 44", empty_cmd)

    def test_forward_auth_cidr_secrets_and_headers(self) -> None:
        plugin = ForwardAuthPlugin(
            trust_proxy_headers=True,
            trusted_proxies=("127.0.0.1", "::1", "198.51.100.0/24"),
            shared_secret_header="x-proxy-secret",
            shared_secret="s3cr3t-token",
            admin_groups=(),
        )
        hdrs = {"X-Auth-Request-User": "alice", "X-Auth-Request-Groups": "admin", "X-Proxy-Secret": "s3cr3t-token"}
        # Untrusted peer -> None
        self.assertIsNone(plugin.authenticate(hdrs, remote_addr="203.0.113.9"))
        self.assertIsNone(plugin.authenticate(hdrs, remote_addr=None))
        # Trusted IPv4-mapped IPv6 peer -> authenticated, and empty admin_groups means viewer (not admin!)
        ctx = plugin.authenticate(hdrs, remote_addr="::ffff:127.0.0.1")
        self.assertIsNotNone(ctx)
        assert ctx is not None
        self.assertEqual(ctx.user_id, "alice")
        self.assertEqual(ctx.role, "viewer")
        # Duplicate header fails closed
        msg = Message()
        msg["X-Auth-Request-User"] = "alice"
        msg["X-Auth-Request-User"] = "root"
        msg["X-Proxy-Secret"] = "s3cr3t-token"
        self.assertIsNone(plugin.authenticate(msg, remote_addr="127.0.0.1"))
        # Hardcoded remote-user is NOT accepted
        self.assertIsNone(plugin.authenticate({"Remote-User": "alice", "X-Proxy-Secret": "s3cr3t-token"}, remote_addr="127.0.0.1"))

    def test_ssh_validators_ipv6_and_jumphost(self) -> None:
        self.assertEqual(validate_ssh_host("::1"), "::1")
        self.assertEqual(validate_ssh_host("fe80::1"), "fe80::1")
        with self.assertRaises(ValueError):
            validate_ssh_user("alice@evil")
        with self.assertRaises(ValueError):
            validate_ssh_host("user@host")
        with self.assertRaises(ValueError):
            validate_ssh_token("-oProxyCommand=id", "alias")
        self.assertEqual(validate_ssh_jump_host("bastion1,alice@bastion2:2222"), "bastion1,alice@bastion2:2222")
        with self.assertRaises(ValueError):
            validate_ssh_jump_host("bastion1,-oEvil")
        # CVE-2023-51385: IPv6 zone-ids carrying shell metacharacters MUST be rejected
        for evil_v6 in ("fe80::1%'$(id)'", "fe80::1%`id`", "fe80::1%;touch${IFS}x", "fe80::1%eth0"):
            with self.assertRaises(ValueError, msg=f"Should reject IPv6 zone-id: {evil_v6}"):
                validate_ssh_host(evil_v6)
        with self.assertRaises(ValueError):
            validate_ssh_jump_host("[fe80::1%'$(id)']:22")

    def test_shard_runner_completeness_and_zero_test_failure(self) -> None:
        all_files = run_test_shard.discover_test_files(REPO_ROOT / "tests")
        parts = run_test_shard.partition_shards(all_files, 8, base_dir=REPO_ROOT / "tests")
        flattened = sorted(p for bucket in parts for p in bucket)
        self.assertEqual(flattened, sorted(all_files))
        # Empty test file assigned -> run_test_shard.main MUST fail non-zero (exit 1)
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            (tdir / "test_empty_zero.py").write_text("# intentionally empty\n", encoding="utf-8")
            rc = run_test_shard.main(["--shard", "1", "--total", "1", "--tests-dir", str(tdir), "-v", "0"])
            self.assertEqual(rc, 1)

    def test_hub_mcp_exposes_13_unified_and_legacy_tools(self) -> None:
        import asyncio
        from rexp.hub.mcp import build_hub_mcp
        from rexp.hub.plugins.modules.ai_mcp import MCP_TOOL_SPECS

        unified_30 = {spec["name"] for spec in MCP_TOOL_SPECS}
        self.assertEqual(len(unified_30), 32)
        mcp_default = build_hub_mcp(base_url="http://127.0.0.1:8800")
        self.assertEqual(mcp_default.name, "rexp-lab-hub")
        default_names = {t.name for t in asyncio.run(mcp_default.list_tools())}
        self.assertTrue(unified_30.issubset(default_names), f"Missing unified tools: {unified_30 - default_names}")
        for legacy_req in ("cluster_overview", "submit_experiment", "admin_expedite", "admin_join_token", "manage_run"):
            self.assertIn(legacy_req, default_names)

        mcp_unified_only = build_hub_mcp(base_url="http://127.0.0.1:8800", include_legacy=False)
        only_names = {t.name for t in asyncio.run(mcp_unified_only.list_tools())}
        self.assertEqual(only_names, unified_30)

        # P2-4 / M4-R2: slurm_cancel_job rejects non-boolean confirm values locally (e.g. "false", "true", 1)
        # while confirm=False delegates own-PENDING vs confirmation check to the Hub's single-source-of-truth
        # `POST /api/plugins/jobs/:id/cancel` (`onlyIfOwnPending=True`). Always-confirm tools like
        # `preemption_cancel_borrow` and `cloud_slurm_detach` still reject False + non-bools locally.
        cancel_tool = mcp_default._tool_manager.get_tool("slurm_cancel_job")
        self.assertIsNotNone(cancel_tool)
        for bad_confirm in ("false", "true", 1):
            with self.assertRaises(ValueError):
                cancel_tool.fn(job_id="123", confirm=bad_confirm)
        detach_tool = mcp_default._tool_manager.get_tool("cloud_slurm_detach")
        self.assertIsNotNone(detach_tool)
        for bad_confirm in (False, "false", "true", 1):
            with self.assertRaises(ValueError):
                detach_tool.fn(provider="autodl", instance_id="inst-1", confirm=bad_confirm)

    def test_audit_p2_guards_record_event_collectors_providers_and_modules(self) -> None:
        from rexp.hub.kernel.contracts import AuthContext
        from rexp.hub.kernel.host import RouteError, Router
        from rexp.hub.kernel.store import TelemetryStore
        from rexp.hub.plugins.collectors.health_probe import HealthProbeCollector
        from rexp.hub.plugins.modules.cloud import CloudModulePlugin
        from rexp.hub.plugins.modules.health import HealthModulePlugin
        from rexp.hub.plugins.modules.nodes_admin import NodesAdminModulePlugin
        from rexp.hub.plugins.providers.autodl import AutoDLProvider
        from rexp.hub.plugins.providers.scnet import SCNetProvider
        from rexp.hub.plugins.schedulers.drain_guard import SingleGpuDrainGuard

        # 1. record_event sanitizes secret keys in meta AND redacts Bearer tokens in message/meta
        store = TelemetryStore(sqlite_path=":memory:")
        try:
            ev = store.record_event(
                message="Auth failed with Bearer eyJhbGci.secret.tok here",
                meta={"token": "raw-tok", "nested": {"password": "pw", "note": "Bearer topsecret123", "ok": 1}},
            )
            self.assertNotIn("eyJhbGci.secret.tok", ev["message"])
            self.assertIn("Bearer [REDACTED]", ev["message"])
            self.assertNotIn("token", ev["meta"])
            self.assertNotIn("password", ev["meta"]["nested"])
            self.assertEqual(ev["meta"]["nested"]["note"], "Bearer [REDACTED]")
            self.assertEqual(ev["meta"]["nested"]["ok"], 1)
            stored = store.recent_events(limit=1)[0]
            self.assertNotIn("eyJhbGci.secret.tok", stored["message"])
            self.assertNotIn("raw-tok", str(stored))
            self.assertNotIn("topsecret123", str(stored))
        finally:
            store.close()

        # 2. All-excluded-GPU `-i` guard on HealthProbeCollector & SingleGpuDrainGuard
        seen_cmds: list[str] = []

        class _FakeSsh:
            def exec(self, target, cmd, timeout_s=10.0):
                seen_cmds.append(cmd)
                if "--query-gpu=" in cmd:
                    return {
                        "ok": True,
                        "returncode": 0,
                        "stdout": "0, [Unknown Error], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A]\n",
                        "stderr": "",
                    }
                raise AssertionError(f"Should NOT execute bare query when all GPUs are excluded: {cmd}")

        probe = HealthProbeCollector()
        rep = probe.probe_node(
            {"id": "n-all-excl", "ssh": {"local": True}, "excludedGpus": [0], "excludedGpuReasons": {"0": "hardware_fault"}},
            _FakeSsh(),
        )
        self.assertEqual(len(seen_cmds), 1)
        self.assertEqual(rep["status"], "healthy")

        seen_cmds.clear()

        class _DummySched:
            def is_available(self):
                return True
            def drain_gpu(self, *a, **kw):
                return {"ok": True}
            def resume_gpu(self, *a, **kw):
                return {"ok": True}

        dg_store = TelemetryStore(sqlite_path=":memory:")
        try:
            dg_store.upsert_node({"id": "n-all-excl", "provider": "static-ssh", "excludedGpus": [0], "accelerator": "nvidia"})
            guard = SingleGpuDrainGuard(_DummySched(), ssh_runner=_FakeSsh())
            res_gpus = guard._standby_probe_node(
                {"id": "n-all-excl", "ssh": {"local": True}, "os": "linux", "accelerator": "nvidia", "excludedGpus": [0]},
                dg_store,
                now_ms=1000,
            )
            self.assertIsNotNone(res_gpus)
            self.assertEqual(len(seen_cmds), 1)

            # 3. int(None) guard in DrainGuard.reconcile_node when drainedGpus has index=None
            r_none = guard.reconcile_node(
                "node-mixed-a",
                gpus=[{"index": 0, "uuid": "GPU-4080S", "excluded": False, "util": 0, "memUsedMiB": 0, "processes": []}],
                slurm_nodes=[{
                    "name": "node-mixed-a",
                    "gpusTotal": 1,
                    "allocatedGpuIndices": [],
                    "drainedGpus": [{"index": None, "uuid": "GPU-4080S", "reason": "manual_exclude:test"}],
                }],
                slurm_jobs=[],
            )
            self.assertTrue(any("protected_drain" in s.get("reason", "") for s in r_none["skipped"]))
        finally:
            dg_store.close()

        # 4. SCNetProvider non-list token response does not iterate dict keys
        scnet = SCNetProvider(
            user="u",
            access_key="ak",
            secret_key="sk",
            http_client=lambda *a, **kw: {"code": "0", "data": {"unexpected": "dict"}},
        )
        self.assertEqual(scnet._get_tokens(), [])

        # 5. AutoDLProvider rejects bool amount and caps _tier_by_id under lock
        autodl = AutoDLProvider(
            web_token="wt",
            http_client=lambda *a, **kw: {"code": "Success", "data": {"list": [{"amount": True}, {"amount": 2500}]}},
        )
        bills = autodl.list_bills()["bills"]
        self.assertNotIn("amountCny", bills[0])
        self.assertEqual(bills[1]["amountCny"], 2.5)
        for i in range(4100):
            autodl._set_tier(f"inst-{i}", "standard")
        self.assertLessEqual(len(autodl._tier_by_id), 4096)

        # 6. CloudModulePlugin: unconfigured provider raising exception does NOT mark configured=True
        class _BrokenUnconfiguredProv:
            def is_configured(self):
                return False
            def list_instances(self):
                raise RuntimeError("boom")

        class _FakeMockProv:
            def get_mock_cloud_instances(self):
                return [{"id": "mock-cloud-1"}]

        class _FakeCloudCtx:
            def get_plugin_config(self):
                return {}

            def get_provider(self, pid):
                if pid == "autodl":
                    return _BrokenUnconfiguredProv()
                if pid == "mock":
                    return _FakeMockProv()
                return None

        from rexp.hub.kernel.contracts import AuthContext as _AuthContext

        cloud_router = Router()
        CloudModulePlugin().register_routes(cloud_router, _FakeCloudCtx())
        matched, cloud_res = cloud_router.dispatch(
            "GET",
            "/api/plugins/cloud/instances",
            user=_AuthContext(user_id="tester", name="Tester", role="viewer", strategy="none"),
        )
        self.assertTrue(matched)
        self.assertFalse(cloud_res["providers"]["autodl"]["configured"])
        self.assertEqual([i["id"] for i in cloud_res["instances"]], ["mock-cloud-1"])

        # 7. NodesAdminModulePlugin: explicit "" clears commandHint; omitted preserves previous
        class _MemReg:
            def __init__(self):
                self.cfg = {"hosts": [{"id": "n1", "name": "n1", "alias": "a1", "commandHint": "ssh a1"}]}
            def get_plugin_config(self, kind, pid):
                return self.cfg
            def set_plugin_config(self, kind, pid, data, *, persist: bool = True):
                self.cfg = dict(data)
            def save(self):
                return True

        class _FakeAdminCtx:
            def __init__(self, st):
                self.registry = _MemReg()
                self.host = type("_Host", (), {"providers": {}})()
                self.store = st
            def reload_provider(self, pid):
                return None

        admin_store = TelemetryStore(sqlite_path=":memory:")
        try:
            admin_ctx = _FakeAdminCtx(admin_store)
            admin_router = Router()
            NodesAdminModulePlugin().register_routes(admin_router, admin_ctx)
            admin_user = AuthContext(user_id="admin", name="Admin", role="admin")
            # Omitted commandHint -> preserved
            m1, _ = admin_router.dispatch(
                "POST",
                "/api/plugins/nodes-admin/hosts",
                body={"id": "n1", "alias": "a1"},
                user=admin_user,
            )
            self.assertTrue(m1)
            self.assertEqual(admin_ctx.registry.cfg["hosts"][0].get("commandHint"), "ssh a1")
            # Explicit "" -> cleared
            m2, _ = admin_router.dispatch(
                "POST",
                "/api/plugins/nodes-admin/hosts",
                body={"id": "n1", "alias": "a1", "commandHint": ""},
                user=admin_user,
            )
            self.assertTrue(m2)
            self.assertNotIn("commandHint", admin_ctx.registry.cfg["hosts"][0])

            # P2-3: Non-list features/tags rejected with 400; save_host response sanitizes nested/camelCase secrets
            for bad_body in (
                {"id": "n1", "alias": "a1", "features": "bf16"},
                {"id": "n1", "alias": "a1", "tags": "prod"},
            ):
                with self.assertRaises(RouteError) as cm_ft:
                    admin_router.dispatch("POST", "/api/plugins/nodes-admin/hosts", body=bad_body, user=admin_user)
                self.assertEqual(cm_ft.exception.status, 400)

            admin_ctx.registry.cfg["hosts"][0]["apiKey"] = "top-secret-key"
            admin_ctx.registry.cfg["hosts"][0]["nestedAuth"] = {"sshPassword": "pw", "safe": "ok"}
            admin_ctx.registry.cfg["hosts"][0]["ssh"] = {
                "host": "198.51.100.10",
                "keyFile": "/home/tester/.ssh/id_ed25519",
                "configFile": "/home/tester/.ssh/config",
                "key_file": "/home/tester/.ssh/id_rsa",
                "config_file": "/home/tester/.ssh/alt_config",
            }
            m3, saved_resp = admin_router.dispatch(
                "POST",
                "/api/plugins/nodes-admin/hosts",
                body={"id": "n1", "alias": "a1", "features": ["bf16"], "tags": ["gpu"]},
                user=admin_user,
            )
            self.assertTrue(m3)
            self.assertNotIn("apiKey", saved_resp["host"])
            self.assertEqual(saved_resp["host"].get("nestedAuth"), {"safe": "ok"})
            # Nested ssh.keyFile / ssh.configFile MUST be redacted in HTTP response while preserved in registry
            self.assertEqual(saved_resp["host"].get("ssh"), {"host": "198.51.100.10"})
            self.assertEqual(
                admin_ctx.registry.cfg["hosts"][0]["ssh"]["keyFile"],
                "/home/tester/.ssh/id_ed25519",
            )
            self.assertEqual(
                admin_ctx.registry.cfg["hosts"][0]["ssh"]["configFile"],
                "/home/tester/.ssh/config",
            )

            # GET /api/plugins/nodes-admin/hosts MUST require admin (401 unauth, 403 viewer/writer, 200 admin)
            viewer_user = AuthContext(user_id="bob", name="Bob", role="viewer")
            writer_user = AuthContext(user_id="alice", name="Alice", role="writer")
            with self.assertRaises(RouteError) as cm_unauth_hosts:
                admin_router.dispatch("GET", "/api/plugins/nodes-admin/hosts", user=None)
            self.assertEqual(cm_unauth_hosts.exception.status, 401)
            for non_admin in (viewer_user, writer_user):
                with self.assertRaises(RouteError) as cm_forb_hosts:
                    admin_router.dispatch("GET", "/api/plugins/nodes-admin/hosts", user=non_admin)
                self.assertEqual(cm_forb_hosts.exception.status, 403)
            m_adm_list, adm_hosts = admin_router.dispatch("GET", "/api/plugins/nodes-admin/hosts", user=admin_user)
            self.assertTrue(m_adm_list)
            self.assertEqual(len(adm_hosts["hosts"]), 1)
            self.assertNotIn("keyFile", json.dumps(adm_hosts))
            self.assertNotIn("configFile", json.dumps(adm_hosts))
        finally:
            admin_store.close()

        # AutoDL cold-start power_action populates tier cache via list_instances() when both tokens are set
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading as _threading

        autodl_hits: list[tuple[str, str, str]] = []

        class _ColdAutoDLHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                auth_tok = str(self.headers.get("Authorization") or "")
                autodl_hits.append((self.path, auth_tok, str(body.get("instance_uuid") or "")))
                if self.path == "/api/v1/instance":
                    resp = {
                        "code": "Success",
                        "data": {
                            "list": [{"uuid": "std-cold-1", "machine_alias": "std-1", "status": "shutdown"}],
                            "max_page": 1,
                        },
                    }
                elif self.path == "/api/v1/dev/instance/pro/list":
                    resp = {
                        "code": "Success",
                        "data": {
                            "list": [{"instance_uuid": "pro-cold-1", "name": "pro-1", "status": "shutdown"}],
                            "max_page": 1,
                        },
                    }
                elif self.path in ("/api/v1/dev/instance/pro/power_on", "/api/v1/instance/power_off"):
                    resp = {"code": "Success", "data": {"ok": True}}
                else:
                    resp = {"code": "NotFound", "msg": self.path}
                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        cold_srv = ThreadingHTTPServer(("127.0.0.1", 0), _ColdAutoDLHandler)
        cold_base = f"http://127.0.0.1:{cold_srv.server_address[1]}"
        cold_thread = _threading.Thread(target=cold_srv.serve_forever, daemon=True)
        cold_thread.start()
        try:
            cold_prov = AutoDLProvider(
                web_token="cold-web-tok",
                dev_token="cold-dev-tok",
                www_base=cold_base,
                dev_base=cold_base,
            )
            # Cold start: _tier_by_id is empty, NEVER called list_instances() beforehand!
            pro_res = cold_prov.power_action("pro-cold-1", "on")
            self.assertTrue(pro_res["ok"])
            self.assertEqual(pro_res["tier"], "pro")
            self.assertIn(("/api/v1/dev/instance/pro/power_on", "cold-dev-tok", "pro-cold-1"), autodl_hits)

            # Warm cache hit for standard instance does NOT re-call list_instances()
            list_calls_before = sum(1 for p, _, _ in autodl_hits if p.endswith("/list") or p == "/api/v1/instance")
            std_res = cold_prov.power_action("std-cold-1", "off")
            self.assertTrue(std_res["ok"])
            self.assertEqual(std_res["tier"], "standard")
            list_calls_after = sum(1 for p, _, _ in autodl_hits if p.endswith("/list") or p == "/api/v1/instance")
            self.assertEqual(list_calls_after, list_calls_before)
            self.assertIn(("/api/v1/instance/power_off", "cold-web-tok", "std-cold-1"), autodl_hits)
        finally:
            cold_srv.shutdown()
            cold_srv.server_close()
            cold_thread.join(timeout=3.0)

        # P2-4 & P2-5 & P2-6 & P1-4: strict confirm, _find_store_node_for_slurm ssh preference, HubClient ca_cert, _gpu_ids_display
        from rexp.hub.plugins.modules.jobs import _find_store_node_for_slurm
        from rexp.hub.client import HubClient, HubClientError
        from rexp.cli.main import _gpu_ids_display

        j_store = TelemetryStore(sqlite_path=":memory:")
        try:
            j_store.upsert_node({"id": "gpu-node-1", "provider": "slurm", "slurmNode": "gpu-node-1"})
            j_store.upsert_node({
                "id": "gpu-node-1-ssh",
                "provider": "static-ssh",
                "slurmNode": "gpu-node-1",
                "ssh": {"host": "198.51.100.30", "user": "tester", "port": 22},
            })
            picked = _find_store_node_for_slurm(j_store, "gpu-node-1")
            self.assertIsNotNone(picked)
            assert picked is not None
            self.assertEqual(picked["id"], "gpu-node-1-ssh")
            self.assertTrue(bool(picked.get("ssh")))
        finally:
            j_store.close()

        c_tilde = HubClient(base_url="HTTPS://127.0.0.1:1", token="", ca_cert="~/nonexistent-rexp-ca.pem")
        self.assertFalse((c_tilde.ca_cert or "").startswith("~"))
        with self.assertRaises(HubClientError) as cm_ca:
            c_tilde.health()
        self.assertEqual(cm_ca.exception.status, 0)

        self.assertEqual(_gpu_ids_display({"allocated_gpu_ids": "[3]", "allocated_device_uuids": '["GPU-0"]'}), "[3]")
        self.assertEqual(_gpu_ids_display({"allocated_gpu_ids": None, "allocated_device_uuids": '["GPU-test-0"]'}), '["GPU-test-0"]')
        self.assertEqual(_gpu_ids_display({"allocated_gpu_ids": None, "allocated_device_uuids": None}), "—")

        # 8. HealthModulePlugin._node_lock prunes stale entries when > 256
        h_mod = HealthModulePlugin()
        h_store = TelemetryStore(sqlite_path=":memory:")
        try:
            h_store.upsert_node({"id": "live-1", "provider": "static-ssh"})
            for i in range(270):
                h_mod._node_lock(f"stale-{i}", store=h_store)
            h_mod._node_lock("live-1", store=h_store)
            self.assertEqual(len(h_mod._node_locks) <= 20, True)
            self.assertNotIn("stale-0", h_mod._node_locks)
            self.assertIn("live-1", h_mod._node_locks)
        finally:
            h_store.close()

        # 6. Windows WDDM desktop noise (dwm.exe/chrome.exe with [N/A] mem & 2.1 GiB baseline) MUST NOT false-drain,
        # while a real >4 GiB Windows CUDA workload or python.exe DOES trigger Drain Guard!
        drained_calls: list[tuple[str, int, str]] = []
        resumed_calls: list[tuple[str, int]] = []

        class _RecSched:
            def drain_gpu(self, node: str, idx: int, reason: str) -> dict:
                drained_calls.append((node, idx, reason))
                return {"ok": True}

            def resume_gpu(self, node: str, idx: int) -> dict:
                resumed_calls.append((node, idx))
                return {"ok": True}

        w_guard = SingleGpuDrainGuard(_RecSched())
        win_snode = [{"name": "win-ws", "gpusTotal": 1, "drainedGpus": [], "allocatedGpuIndices": []}]
        win_idle_gpu = [{
            "index": 0, "uuid": "GPU-WIN-0", "util": 0, "memUsedMiB": 2166, "memTotalMiB": 24576,
            "pmonAvailable": True,
            "processes": [
                {"pid": 2080, "name": r"C:\Windows\System32\dwm.exe", "memMiB": None},
                {"pid": 8836, "name": r"C:\Program Files\Google\Chrome\Application\chrome.exe", "memMiB": None},
                {"pid": 4, "name": "[Insufficient Permissions]", "usedMiB": 0, "smPct": 0.0, "memPct": 0.0},
            ],
        }]
        res_idle = w_guard.reconcile_node("win-ws", gpus=win_idle_gpu, slurm_nodes=win_snode, slurm_jobs=[], node_os="windows")
        self.assertEqual(drained_calls, [], f"Windows desktop GUI noise should not drain: {res_idle}")

        # Light-occupied Windows compute (6200 MiB used / 24576 MiB total => 18376 MiB >= 16384 MiB free)
        # with healthy pmon confirming 0% compute is tolerated under the default availability threshold.
        win_light_gpu = [{
            "index": 0, "uuid": "GPU-WIN-0", "util": 0, "memUsedMiB": 6200, "memTotalMiB": 24576,
            "pmonAvailable": True,
            "processes": [{"pid": 9999, "name": r"C:\venv\python.exe", "memMiB": None, "smPct": 0.0, "memPct": 0.0}],
        }]
        res_light = w_guard.reconcile_node("win-ws", gpus=win_light_gpu, slurm_nodes=win_snode, slurm_jobs=[], node_os="windows")
        self.assertEqual(drained_calls, [], f"Light-occupied Windows GPU should not drain under default threshold: {res_light}")
        self.assertEqual(res_light["gpuOwners"]["0"]["source"], "external_light")
        self.assertEqual(res_light["gpuOwners"]["0"]["memUsedMiB"], 6200)
        self.assertEqual(res_light["gpuOwners"]["0"]["memFreeMiB"], 18376)

        # Heavy external Windows compute (10000 MiB used => 14576 MiB < 16384 MiB free) MUST drain!
        win_heavy_gpu = [{
            "index": 0, "uuid": "GPU-WIN-0", "util": 0, "memUsedMiB": 10000, "memTotalMiB": 24576,
            "pmonAvailable": True,
            "processes": [{"pid": 9999, "name": r"C:\venv\python.exe", "memMiB": None, "smPct": 0.0, "memPct": 0.0}],
        }]
        w_guard.reconcile_node("win-ws", gpus=win_heavy_gpu, slurm_nodes=win_snode, slurm_jobs=[], node_os="windows")
        self.assertEqual(len(drained_calls), 1)
        self.assertEqual(drained_calls[0][:2], ("win-ws", 0))

        # Auto-resumes cleanly when back to idle Windows desktop!
        win_snode_drained = [{"name": "win-ws", "gpusTotal": 1, "drainedGpus": [{"index": 0, "reason": drained_calls[0][2], "uuid": "GPU-WIN-0"}], "allocatedGpuIndices": []}]
        w_guard.reconcile_node("win-ws", gpus=win_idle_gpu, slurm_nodes=win_snode_drained, slurm_jobs=[], node_os="windows")
        self.assertEqual(resumed_calls, [("win-ws", 0)])

        # Strict mode (free_mem_mib=0, free_mem_pct=0) drains the 6200 MiB process immediately.
        from rexp.hub.kernel.contracts import ExternalThresholdPolicy

        strict_drained: list[tuple[str, int, str]] = []

        class _StrictSched(_RecSched):
            def drain_gpu(self, node: str, idx: int, reason: str) -> dict:
                strict_drained.append((node, idx, reason))
                return {"ok": True}

        strict_guard = SingleGpuDrainGuard(
            _StrictSched(),
            external_threshold=ExternalThresholdPolicy(free_mem_mib=0, free_mem_pct=0),
        )
        strict_guard.reconcile_node("win-ws", gpus=win_light_gpu, slurm_nodes=win_snode, slurm_jobs=[], node_os="windows")
        self.assertEqual(len(strict_drained), 1)
        self.assertEqual(strict_drained[0][:2], ("win-ws", 0))

    def test_repo_hygiene_no_private_ips(self) -> None:
        private_re = re.compile(
            r"(?<![0-9.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})(?![0-9.])"
        )
        banned_hosts = (
            "-".join(("node", "k" + "ss")),
            "-".join(("wsh", "2080ti")),
            "3090" + "x8",
            "/".join(("", "mnt", "nvme-" + "disk", "")),
        )
        banned_re = re.compile("|".join(re.escape(h) for h in banned_hosts), re.IGNORECASE)
        ip_offenders: list[str] = []
        host_offenders: list[str] = []
        for folder in ("rexp", "web/src", "tests", "tools", "docs", ".github"):
            root = REPO_ROOT / folder
            if not root.exists():
                continue
            for p in root.rglob("*"):
                if not p.is_file() or p.suffix.lower() in (".pyc", ".png", ".jpg", ".woff2", ".db"):
                    continue
                if "__pycache__" in p.parts:
                    continue
                try:
                    text = p.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                rel = str(p.relative_to(REPO_ROOT))
                if private_re.search(text):
                    ip_offenders.append(rel)
                if banned_re.search(text):
                    host_offenders.append(rel)
        self.assertEqual(ip_offenders, [], f"Private RFC1918 IP leaked into repo files: {ip_offenders}")
        self.assertEqual(host_offenders, [], f"Banned internal hostnames leaked into repo files: {host_offenders}")


if __name__ == "__main__":
    unittest.main()
