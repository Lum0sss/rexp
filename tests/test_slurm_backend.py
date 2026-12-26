"""Unit tests for Slurm 26.11.1 (`data_parser/v0.0.46`) backend and command builder.

All JSON fixtures mirror real Slurm 26.11.1 `data_parser/v0.0.46` structures captured
in Stage 1b (fully sanitized: zero private IPs or real server topology).
"""
from __future__ import annotations

import json
import subprocess
import unittest
from unittest import mock

from rexp.hub.kernel.contracts import SubmitJobSpec
from rexp.hub.plugins.schedulers.slurm import (
    MockSlurmSchedulerPlugin,
    SLURM_NO_VAL,
    SlurmSchedulerPlugin,
    build_constraint_expr,
    build_drain_gpu_argv,
    build_resume_gpu_argv,
    build_sbatch_argv,
    expand_slurm_hostlist,
    parse_gres_spec,
    parse_idx_spec,
    parse_sacct_json,
    parse_scontrol_nodes_json,
    parse_squeue_json,
    unwrap_slurm_number,
)

# Sanitized Slurm 26.11.1 data_parser/v0.0.46 sample payloads
SAMPLE_SCONTROL_NODES = {
    "nodes": [
        {
            "name": "node-alpha",
            "hostname": "alpha-host",
            "address": "198.51.100.2",
            "state": ["IDLE", "DEGRADED"],
            "partitions": ["zone-a"],
            "cpus": 32,
            "alloc_cpus": 0,
            "alloc_idle_cpus": 32,
            "real_memory": 480000,
            "alloc_memory": 0,
            "free_mem": {"set": True, "infinite": False, "number": 201084},
            "boot_time": {"set": True, "infinite": False, "number": 1797614771},
            "last_busy": {"set": True, "infinite": False, "number": 1798278618},
            "suspend_time": {"set": False, "infinite": True, "number": 0},
            "cpu_load": 138,
            "features": ["fp16", "bf16", "fp8", "vram32g", "rtx4080s", "zone-a"],
            "active_features": ["fp16", "bf16", "fp8", "vram32g", "rtx4080s", "zone-a"],
            "gres": "gpu:rtx4080s:1(S:0)",
            "gres_used": "gpu:rtx4080s:0(IDX:N/A)",
            "drained_tres": [
                {
                    "count": {"set": False, "infinite": False, "number": 0},
                    "index": "0",
                    "reason": "external_process:researcher_live_job",
                    "tres_name": "gres/gpu:rtx4080s",
                    "uuid": "",
                }
            ],
            "tres": "cpu=32,mem=480000M,billing=32,gres/gpu=1,gres/gpu:rtx4080s=1",
            "version": "26.11.1",
        }
    ],
    "meta": {
        "plugin": {"data_parser": "data_parser/v0.0.46"},
        "slurm": {"release": "26.11.1", "cluster": "rexp-lab"},
    },
}

SAMPLE_SQUEUE = {
    "jobs": [
        {
            "job_id": 3,
            "name": "gpu-bench",
            "user_name": "alice",
            "account": "lab",
            "partition": "zone-a",
            "qos": "normal",
            "job_state": ["PENDING"],
            "state_reason": "Resources",
            "state_description": "",
            "nodes": "",
            "required_nodes": "node-alpha",
            "excluded_nodes": "node-beta",
            "batch_host": "",
            "features": "bf16&fp8",
            "cpus": {"set": True, "infinite": False, "number": 2},
            "cpus_per_task": {"set": True, "infinite": False, "number": 2},
            "memory_per_node": {"set": True, "infinite": False, "number": 512},
            "time_limit": {"set": True, "infinite": False, "number": 60},
            "submit_time": {"set": True, "infinite": False, "number": 1798278642},
            "eligible_time": {"set": True, "infinite": False, "number": 1798278642},
            "start_time": {"set": True, "infinite": False, "number": 0},
            "end_time": {"set": True, "infinite": False, "number": 0},
            "tres_per_node": "gres/gpu:rtx4080s:1",
            "tres_req_str": "cpu=2,mem=512M,node=1,billing=2,gres/gpu=1,gres/gpu:rtx4080s=1",
            "tres_alloc_str": "",
            "gres_detail": [],
            "submit_line": "sbatch --partition=zone-a --constraint=bf16&fp8 --gres=gpu:rtx4080s:1",
            "current_working_directory": "/home/alice",
            "stdout_expanded": "/tmp/test-gpu-3.out",
            "exit_code": {"status": ["SUCCESS"], "return_code": {"set": True, "infinite": False, "number": 0}},
        },
        {
            "job_id": 4,
            "name": "sft-run",
            "user_name": "bob",
            "account": "lab",
            "partition": "zone-a",
            "qos": "normal",
            "job_state": ["RUNNING"],
            "state_reason": "None",
            "nodes": "node-main",
            "features": "bf16&nvlink",
            "cpus": {"set": True, "infinite": False, "number": 8},
            "memory_per_node": {"set": True, "infinite": False, "number": 32768},
            "time_limit": {"set": False, "infinite": True, "number": 0},
            "submit_time": {"set": True, "infinite": False, "number": 1798278500},
            "start_time": {"set": True, "infinite": False, "number": 1798278505},
            "end_time": {"set": True, "infinite": False, "number": 0},
            "tres_alloc_str": "cpu=8,mem=32768M,gres/gpu=2,gres/gpu:rtx3090=2",
            "gres_detail": ["gpu:rtx3090:2(IDX:0,2)"],
            "current_working_directory": "/home/bob",
        },
    ]
}

SAMPLE_SACCT = {
    "jobs": [
        {
            "job_id": 1,
            "name": "cancelled-before-start",
            "user": "alice",
            "account": "lab",
            "partition": "zone-a",
            "qos": "normal",
            "constraints": "bf16",
            "nodes": "None assigned",
            "working_directory": "/home/alice",
            "state": {"current": ["CANCELLED"], "reason": "None"},
            "time": {
                "elapsed": 0,
                "eligible": 1798278579,
                "end": 1798278599,
                "start": SLURM_NO_VAL,  # Real Slurm 26.11 NO_VAL=4294967294!
                "submission": 1798278579,
                "limit": {"set": True, "infinite": False, "number": 2},
            },
            "required": {
                "CPUs": 2,
                "memory_per_node": {"set": True, "infinite": False, "number": 512},
            },
            "tres": {
                "allocated": [],
                "requested": [
                    {"type": "cpu", "name": "", "count": 2},
                    {"type": "gres", "name": "gpu:rtx4080s", "count": 1},
                ],
            },
            "exit_code": {"status": ["SUCCESS"], "return_code": {"set": True, "infinite": False, "number": 0}},
        },
        {
            "job_id": 2,
            "name": "cpu-smoke",
            "user": "alice",
            "account": "lab",
            "partition": "zone-a",
            "qos": "normal",
            "constraints": "bf16",
            "nodes": "node-alpha",
            "working_directory": "/home/alice",
            "state": {"current": ["COMPLETED"], "reason": "None"},
            "time": {
                "elapsed": 12,
                "eligible": 1798278618,
                "end": 1798278630,
                "start": 1798278618,
                "submission": 1798278618,
                "limit": {"set": True, "infinite": False, "number": 2},
            },
            "required": {
                "CPUs": 2,
                "memory_per_node": {"set": True, "infinite": False, "number": 512},
            },
            "tres": {"allocated": [{"type": "cpu", "name": "", "count": 2}], "requested": []},
            "exit_code": {"status": ["SUCCESS"], "return_code": {"set": True, "infinite": False, "number": 0}},
        },
    ]
}


class TestSlurmBackend(unittest.TestCase):
    def test_unwrap_slurm_number_and_index_parsers(self):
        self.assertEqual(unwrap_slurm_number({"set": True, "infinite": False, "number": 201084}), 201084)
        self.assertIsNone(unwrap_slurm_number({"set": False, "infinite": False, "number": 0}))
        self.assertIsNone(unwrap_slurm_number({"set": False, "infinite": True, "number": 0}))
        self.assertIsNone(unwrap_slurm_number(SLURM_NO_VAL))
        self.assertIsNone(unwrap_slurm_number(SLURM_NO_VAL + 1))
        self.assertIsNone(unwrap_slurm_number({"set": True, "infinite": False, "number": 0}, zero_is_none=True))

        self.assertEqual(parse_idx_spec("IDX:N/A"), [])
        self.assertEqual(parse_idx_spec("IDX:0,2-3,5"), [0, 2, 3, 5])
        self.assertEqual(parse_gres_spec("gpu:rtx4080s:1(S:0)"), {"total": 1, "byType": {"rtx4080s": 1}, "indices": []})
        self.assertEqual(
            parse_gres_spec("gpu:rtx3090:3(IDX:0,2-3)"),
            {"total": 3, "byType": {"rtx3090": 3}, "indices": [0, 2, 3]},
        )

    def test_parse_scontrol_nodes_squeue_and_sacct_v0046(self):
        nodes = parse_scontrol_nodes_json(SAMPLE_SCONTROL_NODES)
        self.assertEqual(len(nodes), 1)
        n = nodes[0]
        self.assertEqual(n["name"], "node-alpha")
        self.assertEqual(n["state"], ["IDLE", "DEGRADED"])
        self.assertEqual(n["freeMemoryMb"], 201084)
        self.assertEqual(n["gpusTotal"], 1)
        self.assertEqual(n["availableGpus"], 0)  # 1 total - 1 drained = 0 available
        self.assertEqual(n["gpuTypes"], {"rtx4080s": 1})
        self.assertEqual(len(n["drainedGpus"]), 1)
        self.assertEqual(n["drainedGpus"][0]["index"], 0)
        self.assertEqual(n["drainedGpus"][0]["reason"], "external_process:researcher_live_job")
        self.assertIn("bf16", n["features"])
        # Private address must not be leaked onto normalized node object
        self.assertNotIn("address", n)

        jobs = parse_squeue_json(SAMPLE_SQUEUE)
        self.assertEqual(len(jobs), 2)
        j3, j4 = jobs
        self.assertEqual(j3["state"], "queued")
        self.assertEqual(j3["gpuCount"], 1)
        self.assertEqual(j3["gpuType"], "rtx4080s")
        self.assertIsNone(j3["startTime"])
        self.assertEqual(j4["state"], "running")
        self.assertEqual(j4["allocatedGpuIndices"], [0, 2])
        self.assertIsNone(j4["timeLimitMin"])  # infinite=True -> None

        hist = parse_sacct_json(SAMPLE_SACCT)
        self.assertEqual(len(hist), 2)
        h1, h2 = hist
        self.assertEqual(h1["state"], "cancelled")
        self.assertEqual(h1["nodes"], "")           # "None assigned" normalized
        self.assertIsNone(h1["startTime"])          # NO_VAL=4294967294 decoded to None!
        self.assertEqual(h1["gpuCount"], 1)
        self.assertEqual(h1["gpuType"], "rtx4080s")
        self.assertEqual(h2["state"], "completed")
        self.assertEqual(h2["startTime"], 1798278618)

    def test_sbatch_and_scontrol_argv_generation_and_injection_rejection(self):
        expr = build_constraint_expr(["bf16", "fp8"], ["v100", "rtx2080ti"], enforce_nvlink=True)
        self.assertEqual(expr, "bf16&fp8&nvlink&!v100&!rtx2080ti")

        spec = SubmitJobSpec(
            job_kind="command",
            name="eval-4080s",
            command="python eval.py --fp8",
            partition="zone-a",
            nodelist=["node-alpha"],
            exclude_nodes=["node-bad"],
            gpu_type="rtx4080s",
            gpu_count=1,
            features=["bf16", "fp8"],
            exclude_features=["v100"],
            cpus=4,
            mem_mb=8192,
            time_limit="01:30:00",
            workdir="/srv/work",
            signal_before_end="B:USR1@120",
        )
        argv = build_sbatch_argv(spec)
        self.assertEqual(argv[:2], ["sbatch", "--parsable"])
        self.assertIn("--partition=zone-a", argv)
        self.assertIn("--nodelist=node-alpha", argv)
        self.assertIn("--exclude=node-bad", argv)
        self.assertIn("--gres=gpu:rtx4080s:1", argv)
        self.assertIn("--constraint=bf16&fp8&!v100", argv)
        self.assertIn("--cpus-per-task=4", argv)
        self.assertIn("--mem=8192M", argv)
        self.assertIn("--time=01:30:00", argv)
        self.assertIn("--chdir=/srv/work", argv)
        self.assertIn("--signal=B:USR1@120", argv)
        self.assertIn("--wrap=python eval.py --fp8", argv)

        drain_argv = build_drain_gpu_argv("node-alpha", 0, "manual_exclude:maintenance")
        self.assertEqual(
            drain_argv,
            [
                "scontrol", "update", "TresName=gres/gpu",
                "NodeName=node-alpha", "Index=0", "Action=Drain",
                "Reason=manual_exclude:maintenance",
            ],
        )
        resume_argv = build_resume_gpu_argv("node-alpha", 0)
        self.assertEqual(
            resume_argv,
            ["scontrol", "update", "TresName=gres/gpu", "NodeName=node-alpha", "Index=0", "Action=Resume"],
        )

        # Injection attempts MUST be rejected
        bad_payloads = [
            {"name": "ok", "command": "echo hi", "nodelist": ["node-a;rm -rf /"]},
            {"name": "ok", "command": "echo hi", "partition": "--evil"},
            {"name": "ok", "command": "echo hi", "gpu_type": "4080s$(id)", "gpu_count": 1},
            {"name": "ok", "command": "echo hi", "features": ["bf16|id"]},
            {"name": "ok", "command": "echo hi", "features": ["bf16"], "exclude_features": ["bf16"]},
            {"name": "ok", "command": "echo hi", "nodelist": ["a"], "exclude_nodes": ["a"]},
            {"name": "ok", "command": "echo hi", "workdir": "/srv/../etc"},
            {"name": "ok", "command": "echo hi", "time_limit": "1;id"},
        ]
        for bad in bad_payloads:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    SubmitJobSpec.from_dict(bad)

        for bad_reason in ("ok=Action=Resume", "bad;cmd", "line1\nline2", ""):
            with self.subTest(bad_reason=bad_reason):
                with self.assertRaises(ValueError):
                    build_drain_gpu_argv("node-alpha", 0, bad_reason)

    def test_slurm_plugin_unavailable_and_mocked_cli_execution(self):
        with mock.patch("rexp.hub.plugins.schedulers.slurm.shutil.which", return_value=None):
            sched = SlurmSchedulerPlugin()
            self.assertFalse(sched.is_available())
            st = sched.status()
            self.assertFalse(st["available"])
            self.assertEqual(sched.list_nodes(), [])

        calls: list[list[str]] = []

        def _fake_runner(argv: list[str]) -> subprocess.CompletedProcess[str]:
            calls.append(argv)
            if argv[:3] == ["scontrol", "show", "node"]:
                return subprocess.CompletedProcess(argv, 0, json.dumps(SAMPLE_SCONTROL_NODES), "")
            if argv[0] == "squeue":
                return subprocess.CompletedProcess(argv, 0, json.dumps(SAMPLE_SQUEUE), "")
            if argv[0] == "sacct":
                return subprocess.CompletedProcess(argv, 0, json.dumps(SAMPLE_SACCT), "")
            if argv[0] == "sbatch":
                return subprocess.CompletedProcess(argv, 0, "77;rexp-lab\n", "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        sched = SlurmSchedulerPlugin(runner=_fake_runner)
        self.assertTrue(sched.is_available())
        self.assertEqual(sched.status()["release"], "26.11.1")
        self.assertEqual(len(sched.list_nodes()), 1)
        self.assertEqual(len(sched.list_jobs()), 2)
        self.assertEqual(len(sched.job_history()), 2)

        sub = sched.create_interactive(
            SubmitJobSpec(job_kind="interactive", name="dev-box", nodelist=["node-alpha"], gpu_count=1, gpu_type="rtx4080s", workdir="/srv/proj", user="alice")
        )
        self.assertTrue(sub["ok"])
        self.assertEqual(sub["jobId"], "77")
        self.assertIn("vscode://vscode-remote/ssh-remote+alice@node-alpha/srv/proj", sub["details"]["interactive"]["vscodeUri"])

    def test_mock_slurm_scheduler_lifecycle(self):
        ms = MockSlurmSchedulerPlugin()
        self.assertTrue(ms.is_available())
        res = ms.submit_job(
            SubmitJobSpec(
                job_kind="command",
                name="test-bf16",
                command="python run.py",
                gpu_count=1,
                features=["bf16", "fp8"],
                exclude_nodes=["node-win-b"],
            )
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["details"]["assignedNode"], "node-flagship")
        cancel = ms.cancel_job(res["jobId"])
        self.assertEqual(cancel["state"], "cancelled")

        # Out-of-bounds GPU index raises ValueError (converted to HTTP 400 by jobs module)
        with self.assertRaises(ValueError):
            ms.drain_gpu("node-win-b", 5, "manual_exclude:oob")
        with self.assertRaises(ValueError):
            ms.resume_gpu("node-win-b", 5)

        # Job 102 (fp8-eval-5090) binds actual RTX 5090 index [2]; Job 104 (sft-eval-4090) binds RTX 4090 index [0]
        jobs_by_id = {j["jobId"]: j for j in ms.list_jobs()}
        self.assertEqual(jobs_by_id["102"]["gpuType"], "rtx5090")
        self.assertEqual(jobs_by_id["102"]["allocatedGpuIndices"], [2])
        self.assertEqual(jobs_by_id["104"]["gpuType"], "rtx4090")
        self.assertEqual(jobs_by_id["104"]["allocatedGpuIndices"], [0])

    def test_heterogeneous_generic_gres_used_unindexed_drain_whole_node_down_and_sacct_degradation(self):
        # 1. Typeless job `gpu:1(IDX:2)` on heterogeneous 2x4090 + 2x5090 maps IDX:2 -> rtx5090!
        nodes_generic_idx = parse_scontrol_nodes_json(
            {
                "nodes": [
                    {
                        "name": "node-het-a",
                        "state": ["MIXED"],
                        "partitions": ["zone-a"],
                        "gres": "gpu:rtx4090:2(S:0),gpu:rtx5090:2(S:1)",
                        "gres_used": "gpu:1(IDX:2)",
                        "drained_tres": [],
                    }
                ]
            }
        )
        self.assertEqual(nodes_generic_idx[0]["availableGpus"], 3)
        self.assertEqual(nodes_generic_idx[0]["availableGpuTypes"], {"rtx4090": 2, "rtx5090": 1})

        # 2. Unindexed generic `gres_used` + drained_tres: MUST NOT drop `gres_used["total"]`,
        #    and `sum(availableGpuTypes.values()) <= availableGpus`!
        nodes_unindexed = parse_scontrol_nodes_json(
            {
                "nodes": [
                    {
                        "name": "node-het-b",
                        "state": ["MIXED", "DEGRADED"],
                        "partitions": ["zone-a"],
                        "gres": "gpu:rtx4090:2(S:0),gpu:rtx5090:2(S:1)",
                        "gres_used": "gpu:2",
                        "drained_tres": [{"index": "0", "reason": "manual_exclude:m", "tres_name": "gres/gpu:rtx4090", "uuid": ""}],
                    }
                ]
            }
        )
        # 4 total - (1 drained + 2 unindexed alloc) = 1 available
        self.assertEqual(nodes_unindexed[0]["availableGpus"], 1)
        self.assertLessEqual(sum(nodes_unindexed[0]["availableGpuTypes"].values()), 1)

        # 3. Whole-node DOWN/DRAIN/DRAINING/DRAINED/FAIL/FAILING/NOT_RESPONDING -> 0 available GPUs & types
        for bad_state in ("DOWN", "DRAIN", "DRAINING", "DRAINED", "FAIL", "FAILING", "NOT_RESPONDING"):
            with self.subTest(bad_state=bad_state):
                parsed = parse_scontrol_nodes_json(
                    {
                        "nodes": [
                            {
                                "name": "node-down",
                                "state": ["IDLE", bad_state],
                                "partitions": ["zone-a"],
                                "gres": "gpu:rtx4090:2(S:0),gpu:rtx5090:2(S:1)",
                                "gres_used": "gpu:0",
                                "drained_tres": [],
                            }
                        ]
                    }
                )
                self.assertEqual(parsed[0]["availableGpus"], 0)
                self.assertEqual(parsed[0]["availableGpuTypes"], {"rtx4090": 0, "rtx5090": 0})

        # 4. sacct non-zero exit or timeout degrades gracefully to [] + warning (no crash)
        def _sacct_fail(argv: list[str]) -> subprocess.CompletedProcess[str]:
            if argv[0] == "sacct":
                return subprocess.CompletedProcess(argv, 1, "", "Slurm accounting storage is disabled")
            return subprocess.CompletedProcess(argv, 0, "{}", "")

        sched_fail = SlurmSchedulerPlugin(runner=_sacct_fail)
        self.assertEqual(sched_fail.job_history(), [])
        self.assertIn("accounting storage is disabled", sched_fail.last_history_warning or "")

        def _sacct_timeout(argv: list[str]) -> subprocess.CompletedProcess[str]:
            if argv[0] == "sacct":
                raise subprocess.TimeoutExpired(argv, 15.0)
            return subprocess.CompletedProcess(argv, 0, "{}", "")

        sched_to = SlurmSchedulerPlugin(runner=_sacct_timeout)
        self.assertEqual(sched_to.job_history(), [])
        self.assertIsNotNone(sched_to.last_history_warning)

    def test_expand_slurm_hostlist_multinode_gres_detail_and_json_report(self):
        self.assertEqual(
            expand_slurm_hostlist("node-[01-02,04],node-a,node-b"),
            ["node-01", "node-02", "node-04", "node-a", "node-b"],
        )
        self.assertEqual(expand_slurm_hostlist("gpu[1-3]"), ["gpu1", "gpu2", "gpu3"])
        self.assertEqual(expand_slurm_hostlist("None assigned"), [])

        multi_squeue = {
            "jobs": [
                {
                    "job_id": 99,
                    "name": "ddp-2node",
                    "user_name": "alice",
                    "job_state": ["RUNNING"],
                    "nodes": "node-[01-02]",
                    "gres_detail": ["gpu:rtx3090:2(IDX:0,1)", "gpu:rtx3090:2(IDX:4,5)"],
                    "extra": '{"progress": 62.5, "stage": "epoch-3", "metrics": {"loss": 0.41}}',
                    "comment": "rexp:experiment",
                }
            ]
        }
        parsed = parse_squeue_json(multi_squeue)
        self.assertEqual(parsed[0]["nodeList"], ["node-01", "node-02"])
        self.assertEqual(
            parsed[0]["allocatedGpuIndicesByNode"],
            {"node-01": [0, 1], "node-02": [4, 5]},
        )
        self.assertEqual(parsed[0]["report"]["progress"], 62.5)
        self.assertEqual(parsed[0]["report"]["stage"], "epoch-3")
        self.assertEqual(parsed[0]["report"]["metrics"]["loss"], 0.41)

        sacct_with_report = {
            "jobs": [
                {
                    "job_id": 98,
                    "name": "eval-done",
                    "user": "bob",
                    "nodes": "node-[01-02]",
                    "state": {"current": ["COMPLETED"], "reason": "None"},
                    "time": {"elapsed": 30, "start": 1798278600, "end": 1798278630, "submission": 1798278590},
                    "comment": {"job": '{"progress": 100, "stage": "done", "metrics": {"acc": 0.94}}'},
                    "required": {"CPUs": 4},
                    "tres": {"allocated": [], "requested": []},
                }
            ]
        }
        hist = parse_sacct_json(sacct_with_report)
        self.assertEqual(hist[0]["nodeList"], ["node-01", "node-02"])
        self.assertEqual(hist[0]["report"]["progress"], 100)
        self.assertEqual(hist[0]["report"]["metrics"]["acc"], 0.94)


if __name__ == "__main__":
    unittest.main()
