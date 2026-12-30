"""Comprehensive stdlib unittest suite for Cloud-to-Slurm 26.11 provisioning, HTTP API, RBAC, and MCP."""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import yaml

from rexp.hub.kernel.app import create_hub_kernel
from rexp.hub.kernel.contracts import AuthContext
from rexp.hub.kernel.host import RouteError
from rexp.hub.plugins.modules.ai_mcp import MCP_TOOL_SPECS, execute_mcp_tool
from rexp.hub.slurm_cloud import (
    CloudSlurmConflictError,
    CloudSlurmError,
    CloudSlurmManager,
    CommandResult,
    SshTunnelHandle,
    _PRIVILEGED_ATOMIC_WRITE_PY,
    _pid_is_alive,
    _verify_linux_tunnel_pid,
    build_preempt_container_bundle,
    build_slurm_to_local_gpu_map,
    build_ssh_tunnel_argv,
    infer_slurm_gpu_type,
    parse_slurm_cluster_name,
    parse_slurmd_c_topology,
    remove_gres_conf_node,
    remove_managed_block,
    remove_slurm_conf_node,
    render_container_cgroup_conf,
    render_container_gres_conf,
    render_container_preempt_yaml,
    render_container_slurm_conf,
    render_remote_bootstrap_script,
    render_remote_preempt_bootstrap_script,
    render_ssh_config_block,
    sanitize_cloud_node_name,
    upsert_gres_conf_node,
    upsert_managed_block,
    upsert_slurm_conf_node,
    validate_container_root_users,
    validate_slurm_gpu_type,
    validate_sync_users,
)
from rexp.hub.store import HubStore


class _FakeTunnelHandle:
    def __init__(self, argv: list[str], pid: int) -> None:
        self.argv = list(argv)
        self.pid = pid
        self.start_error = None
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


class _IdleTestScheduler:
    """Minimal available scheduler double reporting zero active jobs for non-Slurm test hosts."""

    id = "slurm"

    def is_available(self) -> bool:
        return True

    def list_jobs(self) -> list[dict]:
        return []

    def list_nodes(self) -> list[dict]:
        return []


class TestCloudSlurmPureHelpers(unittest.TestCase):
    def test_parse_slurmd_c_topology_variants_and_memory_scaling(self) -> None:
        out_spb = (
            "NodeName=autodl-pro6000 CPUs=32 Boards=1 SocketsPerBoard=2 "
            "CoresPerSocket=8 ThreadsPerCore=2 RealMemory=128725\n"
            "UpTime=0-01:23:45\n"
        )
        topo = parse_slurmd_c_topology(out_spb)
        self.assertEqual(topo["cpus"], 32)
        self.assertEqual(topo["boards"], 1)
        self.assertEqual(topo["sockets"], 2)
        self.assertEqual(topo["sockets_per_board"], 2)
        self.assertEqual(topo["cores_per_socket"], 8)
        self.assertEqual(topo["threads_per_core"], 2)
        self.assertEqual(topo["raw_real_memory"], 128725)
        self.assertEqual(topo["real_memory"], int(128725 * 0.92))

        out_sock = "NodeName=n1 CPUs=16 Sockets=1 CoresPerSocket=8 ThreadsPerCore=2 RealMemory=64000"
        topo2 = parse_slurmd_c_topology(out_sock)
        self.assertEqual(topo2["sockets"], 1)
        self.assertEqual(topo2["real_memory"], int(64000 * 0.92))

        # Multi-board SocketsPerBoard multiplies by Boards
        out_multi = "CPUs=64 Boards=2 SocketsPerBoard=2 CoresPerSocket=8 ThreadsPerCore=2 RealMemory=256000"
        self.assertEqual(parse_slurmd_c_topology(out_multi)["sockets"], 4)

        # RealMemory floor of 1024 MiB
        out_small = "CPUs=4 Sockets=1 CoresPerSocket=4 ThreadsPerCore=1 RealMemory=1024"
        self.assertEqual(parse_slurmd_c_topology(out_small)["real_memory"], 1024)

        # Missing required fields raise ValueError
        with self.assertRaises(ValueError):
            parse_slurmd_c_topology("CPUs=8 CoresPerSocket=4 ThreadsPerCore=2 RealMemory=16000")
        with self.assertRaises(ValueError):
            parse_slurmd_c_topology("CPUs=abc Sockets=1 CoresPerSocket=4 ThreadsPerCore=1 RealMemory=16000")

    def test_gpu_type_inference_and_strict_injection_validation(self) -> None:
        cases = [
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "rtx_pro_6000"),
            ("RTX PRO 6000", "rtx_pro_6000"),
            ("NVIDIA GeForce RTX 4090D", "rtx4090d"),
            ("RTX 4090", "rtx4090"),
            ("NVIDIA GeForce RTX 5090", "rtx5090"),
            ("NVIDIA A100-SXM4-80GB", "a100"),
            ("NVIDIA H100 80GB HBM3", "h100"),
            ("BW-1 DCU", "bw1000"),
            ("Hygon BW1000", "bw1000"),
        ]
        for raw, expected in cases:
            inferred = infer_slurm_gpu_type(raw)
            self.assertEqual(inferred, expected, f"{raw} -> {inferred}")
            self.assertRegex(inferred, r"^[a-z0-9_]{1,32}$")

        # Strict custom node name & gpu_type validation rejects command injection
        self.assertEqual(sanitize_cloud_node_name("autodl", "inst-1234"), "cloud-autodl-inst-1234")
        self.assertEqual(sanitize_cloud_node_name("autodl", "autodl-mock-4090d"), "cloud-autodl-mock-4090d")
        self.assertEqual(sanitize_cloud_node_name("autodl", "id1", custom_name="autodl-pro6000-01"), "autodl-pro6000-01")

        # Long instance IDs stay <= 48 chars and remain strictly valid
        long_name = sanitize_cloud_node_name("autodl", "very-long-instance-uuid-" + "a" * 80)
        self.assertLessEqual(len(long_name), 48)
        self.assertRegex(long_name, r"^[a-z0-9][a-z0-9-]{1,47}$")

        for bad_node in ("-bad", "bad;rm -rf /", "$(id)", "bad_underscore", "UPPER", "a", "a" * 49, "../etc", "a\nb"):
            with self.assertRaises(ValueError, msg=f"Should reject node_name={bad_node!r}"):
                sanitize_cloud_node_name("autodl", "ok1", custom_name=bad_node)

        for bad_gpu in ("rtx4090;id", "$(whoami)", "rtx-4090", "", "a" * 33, "gpu\nLine"):
            with self.assertRaises(ValueError, msg=f"Should reject gpu_type={bad_gpu!r}"):
                validate_slurm_gpu_type(bad_gpu)

    def test_container_configs_and_bootstrap_invariants(self) -> None:
        topo = parse_slurmd_c_topology(
            "NodeName=x CPUs=32 Boards=1 SocketsPerBoard=2 CoresPerSocket=8 ThreadsPerCore=2 RealMemory=128725"
        )
        cgroup_conf = render_container_cgroup_conf()
        self.assertIn("CgroupPlugin=disabled", cgroup_conf)

        slurm_conf = render_container_slurm_conf(
            node_name="cloud-autodl-p6000",
            controller_host="hub-ctrl",
            topology=topo,
            partition="zone-cloud",
            gpu_type="rtx_pro_6000",
            gpu_count=1,
            features=["zone-cloud", "cloud", "autodl"],
        )
        self.assertIn("AuthType=auth/slurm", slurm_conf)
        self.assertIn("CredType=cred/slurm", slurm_conf)
        self.assertIn("ProctrackType=proctrack/linuxproc", slurm_conf)
        self.assertIn("TaskPlugin=task/none", slurm_conf)
        self.assertIn("JobAcctGatherType=jobacct_gather/none", slurm_conf)
        self.assertIn("SlurmctldHost=hub-ctrl(127.0.0.1)", slurm_conf)
        self.assertIn("CPUs=32 Sockets=2 CoresPerSocket=8 ThreadsPerCore=2 RealMemory=118427", slurm_conf)
        self.assertIn("Gres=gpu:rtx_pro_6000:1", slurm_conf)
        self.assertIn("Prolog=/usr/local/lib/rexp/prolog.sh", slurm_conf)
        self.assertIn("Epilog=/usr/local/lib/rexp/epilog.sh", slurm_conf)
        self.assertIn("TaskProlog=/usr/local/lib/rexp/task_prolog.sh", slurm_conf)

        gres_1 = render_container_gres_conf("cloud-autodl-p6000", "rtx_pro_6000", 1)
        self.assertEqual(gres_1.strip(), "NodeName=cloud-autodl-p6000 Name=gpu Type=rtx_pro_6000 File=/dev/nvidia0")
        gres_4 = render_container_gres_conf("cloud-autodl-4x", "rtx4090", 4)
        self.assertEqual(gres_4.strip(), "NodeName=cloud-autodl-4x Name=gpu Type=rtx4090 File=/dev/nvidia[0-3]")

        script = render_remote_bootstrap_script(
            container_cgroup_conf=cgroup_conf,
            container_slurm_conf=slurm_conf,
            container_gres_conf=gres_1,
            sync_users=[("alice", 2101), ("root", 0), ("bob", 2102)],
            slurm_key_b64=base64.b64encode(b"secret-key-bytes").decode("ascii"),
        )
        self.assertIn("chown root:root /run/slurm /var/spool/slurmd", script)
        self.assertIn("chmod 0755 /run/slurm /var/spool/slurmd", script)
        self.assertIn("chown slurm:slurm /etc/slurm/slurm.key", script)
        self.assertIn("chmod 0600 /etc/slurm/slurm.key", script)
        self.assertIn("for hook in prolog epilog task_prolog", script)
        self.assertIn("exit 0", script)
        self.assertIn("useradd -m -u 2101 -s /bin/bash alice", script)
        self.assertIn("useradd -m -u 2102 -s /bin/bash bob", script)
        # System user `root` MUST be filtered out!
        self.assertNotIn("useradd -m -u 0", script)
        # Base64-encoded cgroup.conf decodes cleanly to CgroupPlugin=disabled
        m_cg = re.search(r"printf '%s' '?([A-Za-z0-9+/=]+)'? \| base64 -d > /etc/slurm/cgroup\.conf", script)
        self.assertIsNotNone(m_cg)
        self.assertIn("CgroupPlugin=disabled", base64.b64decode(m_cg.group(1)).decode("utf-8"))

    def test_managed_blocks_slurm_conf_and_gres_conf_multi_node_lifecycle(self) -> None:
        topo = parse_slurmd_c_topology(
            "CPUs=16 Sockets=1 CoresPerSocket=8 ThreadsPerCore=2 RealMemory=64000"
        )
        base_slurm = (
            "ClusterName=rexp\n"
            "NodeName=node-local CPUs=32 State=UNKNOWN\n"
            "PartitionName=zone-a Nodes=node-local Default=YES State=UP\n"
        )
        s1 = upsert_slurm_conf_node(
            base_slurm,
            node_name="cloud-autodl-a",
            controller_ip="198.51.100.10",
            local_port=16818,
            topology=topo,
            partition="zone-cloud",
            gpu_type="rtx4090d",
            gpu_count=1,
            features=["zone-cloud", "cloud"],
        )
        self.assertIn("# BEGIN REXP_CLOUD cloud-autodl-a", s1)
        self.assertIn("NodeName=cloud-autodl-a NodeAddr=198.51.100.10 Port=16818", s1)
        self.assertIn("PartitionName=zone-cloud Nodes=cloud-autodl-a", s1)

        s2 = upsert_slurm_conf_node(
            s1,
            node_name="cloud-autodl-b",
            controller_ip="198.51.100.10",
            local_port=16819,
            topology=topo,
            partition="zone-cloud",
            gpu_type="rtx_pro_6000",
            gpu_count=1,
        )
        self.assertIn("PartitionName=zone-cloud Nodes=cloud-autodl-a,cloud-autodl-b", s2)

        # Removing node-a leaves node-b intact in partition
        s3 = remove_slurm_conf_node(s2, node_name="cloud-autodl-a", partition="zone-cloud")
        self.assertNotIn("cloud-autodl-a", s3)
        self.assertIn("NodeName=cloud-autodl-b", s3)
        self.assertIn("PartitionName=zone-cloud Nodes=cloud-autodl-b", s3)
        self.assertIn("PartitionName=zone-a Nodes=node-local", s3)

        # Removing last node cleanly deletes empty managed zone-cloud partition block
        s4 = remove_slurm_conf_node(s3, node_name="cloud-autodl-b", partition="zone-cloud")
        self.assertNotIn("cloud-autodl-b", s4)
        self.assertNotIn("PartitionName=zone-cloud", s4)
        self.assertIn("NodeName=node-local", s4)

        # GRES conf upsert & clean removal
        g0 = "NodeName=node-local Name=gpu Type=rtx4090 File=/dev/nvidia[0-1]\n"
        g1 = upsert_gres_conf_node(g0, node_name="cloud-autodl-a", gpu_type="rtx4090d", gpu_count=1)
        self.assertIn("NodeName=cloud-autodl-a Name=gpu Type=rtx4090d File=/dev/nvidia0", g1)
        g2 = remove_gres_conf_node(g1, node_name="cloud-autodl-a")
        self.assertNotIn("cloud-autodl-a", g2)
        self.assertIn("NodeName=node-local", g2)

        # SSH block idempotency
        blk = render_ssh_config_block(
            node_name="cloud-autodl-a",
            ssh_host="connect.example.invalid",
            ssh_port=28123,
            ssh_user="root",
            jump_host="bastion-edge",
        )
        self.assertIn("ProxyJump bastion-edge", blk)
        cfg1 = upsert_managed_block("Host existing\n    HostName 198.51.100.5\n", "cloud-autodl-a", blk)
        cfg2 = upsert_managed_block(cfg1, "cloud-autodl-a", blk)
        self.assertEqual(cfg1, cfg2)
        cfg3 = remove_managed_block(cfg2, "cloud-autodl-a")
        self.assertNotIn("cloud-autodl-a", cfg3)
        self.assertIn("Host existing", cfg3)

    def test_ssh_tunnel_argv(self) -> None:
        argv = build_ssh_tunnel_argv(
            ssh_config_path="/tmp/config.hub",
            controller_ip="198.51.100.10",
            local_port=16818,
            node_name="cloud-autodl-p6000",
        )
        self.assertEqual(argv[0], "ssh")
        self.assertIn("-F", argv)
        self.assertIn("-N", argv)
        self.assertIn("ExitOnForwardFailure=yes", argv)
        self.assertIn("198.51.100.10:16818:127.0.0.1:6818", argv)
        self.assertIn("127.0.0.1:6817:198.51.100.10:6817", argv)
        self.assertEqual(argv[-1], "cloud-autodl-p6000")


class TestCloudSlurmManagerLifecycle(unittest.TestCase):
    def _build_env(self, tmp_path: Path, *, auto_attach_providers: tuple[str, ...] = (), tcp_reachable: bool = False):
        hub_dir = tmp_path / "hub"
        hub_dir.mkdir(parents=True, exist_ok=True)
        hub_store = HubStore(hub_dir)
        # Seed wildcard `*` user_node_bindings (simulating forward-auth lab users with unified 2100+ UIDs)
        hub_store._conn.execute(
            """
            INSERT INTO user_node_bindings(
                username, node_id, node_instance_id, uid, verified_at,
                server_username, auth_provider, linked_legacy_user, updated_at
            ) VALUES (?, '*', '', ?, '2026-01-01T00:00:00Z', ?, 'forward-auth', NULL, '2026-01-01T00:00:00Z')
            """,
            ("alice", 2101, "alice"),
        )
        hub_store._conn.execute(
            """
            INSERT INTO user_node_bindings(
                username, node_id, node_instance_id, uid, verified_at,
                server_username, auth_provider, linked_legacy_user, updated_at
            ) VALUES (?, '*', '', ?, '2026-01-01T00:00:00Z', ?, 'forward-auth', NULL, '2026-01-01T00:00:00Z')
            """,
            ("bob", 2102, "bob"),
        )
        hub_store._conn.commit()

        plugins_yaml = tmp_path / "plugins.yaml"
        hub_config_json = tmp_path / "config.json"
        hub_config_json.write_text(json.dumps({"plugins": {"providers": {"static-ssh": {"hosts": []}}}}), encoding="utf-8")

        kernel = create_hub_kernel(
            mock_mode=False,
            monitoring_mode="standby",
            sqlite_path=":memory:",
            plugins_config_path=plugins_yaml,
            hub_store=hub_store,
            config_dict={
                "plugins": {
                    "providers": {
                        "static-ssh": {"enabled": True, "hosts": []},
                        "slurm-nodes": {"enabled": False},
                    }
                }
            },
        )

        slurm_conf = tmp_path / "slurm.conf"
        slurm_conf.write_text(
            "ClusterName=rexp\nNodeName=node-lan CPUs=16 State=UNKNOWN\nPartitionName=zone-a Nodes=node-lan Default=YES State=UP\n",
            encoding="utf-8",
        )
        gres_conf = tmp_path / "gres.conf"
        gres_conf.write_text("NodeName=node-lan Name=gpu Type=rtx4090 File=/dev/nvidia0\n", encoding="utf-8")
        ssh_cfg = tmp_path / "config.hub"
        slurm_key = tmp_path / "slurm.key"
        slurm_key.write_bytes(b"0123456789abcdef0123456789abcdef")

        commands: list[tuple[list[str], str | None]] = []
        tunnels: list[_FakeTunnelHandle] = []

        def fake_cmd_runner(argv, *, input_text=None, input_bytes=None, timeout_s=60.0):
            argv_list = list(argv)
            commands.append((argv_list, input_text))
            joined = " ".join(argv_list)
            if "test -x /usr/sbin/slurmd" in joined:
                return CommandResult(0, stdout="INSTALLED\n")
            if "/usr/sbin/slurmd -C" in joined:
                return CommandResult(
                    0,
                    stdout="NodeName=remote CPUs=32 Boards=1 SocketsPerBoard=2 CoresPerSocket=8 ThreadsPerCore=2 RealMemory=128725\n",
                )
            if argv_list[-2:] == ["sh", "-s"]:
                return CommandResult(0, stdout="4321\n")
            if "scontrol" in joined and "reconfigure" in joined:
                return CommandResult(0, stdout="")
            return CommandResult(0, stdout="")

        def fake_tunnel_starter(argv):
            h = _FakeTunnelHandle(list(argv), pid=50000 + len(tunnels))
            tunnels.append(h)
            return h

        mgr = CloudSlurmManager(
            enabled=True,
            db_path=tmp_path / "cloud_slurm.db",
            partition="zone-cloud",
            controller_host="hub-ctrl",
            controller_ip="198.51.100.10",
            port_range=(16818, 16830),
            ssh_config_path=ssh_cfg,
            ssh_key="/tmp/fake_id_ed25519",
            jump_host="campus-jump",
            slurm_conf_path=slurm_conf,
            gres_conf_path=gres_conf,
            slurm_key_path=slurm_key,
            sync_users=[{"username": "carol", "uid": 2103}],
            auto_attach_providers=auto_attach_providers,
            reconcile_interval_s=0.0,
            use_sudo=False,
            hub_config_path=hub_config_json,
            hub_store=hub_store,
            registry=kernel.registry,
            telemetry_store=kernel.store,
            plugin_host=kernel.plugin_host,
            scheduler=_IdleTestScheduler(),
            cmd_runner=fake_cmd_runner,
            tcp_prober=lambda _h, _p, _t: tcp_reachable,
            port_prober=lambda _ip, _port: True,
            tunnel_starter=fake_tunnel_starter,
        )
        return {
            "mgr": mgr,
            "kernel": kernel,
            "hub_store": hub_store,
            "slurm_conf": slurm_conf,
            "gres_conf": gres_conf,
            "ssh_cfg": ssh_cfg,
            "hub_config_json": hub_config_json,
            "commands": commands,
            "tunnels": tunnels,
        }

    def test_full_attach_list_reconcile_auto_detach_and_auto_attach(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = self._build_env(Path(tmp), auto_attach_providers=("autodl",), tcp_reachable=False)
            mgr: CloudSlurmManager = env["mgr"]
            kernel = env["kernel"]
            hub_store: HubStore = env["hub_store"]
            try:
                # 1. Attach instance (direct TCP unreachable -> falls back to ProxyJump campus-jump)
                res = mgr.attach(
                    provider="autodl",
                    instance_id="inst-4090d-1",
                    ssh_host="connect.example.invalid",
                    ssh_port=28123,
                    ssh_user="root",
                    gpu_name="RTX 4090D",
                    gpu_count=1,
                    region="westDC3",
                    created_by="admin",
                )
                self.assertTrue(res["ok"])
                att = res["attachment"]
                node_name = att["nodeName"]
                self.assertEqual(node_name, "cloud-autodl-inst-4090d-1")
                self.assertEqual(att["status"], "attached")
                self.assertEqual(att["localPort"], 16818)
                self.assertEqual(att["jumpHost"], "campus-jump")
                self.assertEqual(att["gpuType"], "rtx4090d")
                self.assertEqual(res["bindingsCopied"], 2)

                # Verify SSH config has ProxyJump and managed markers
                ssh_txt = env["ssh_cfg"].read_text(encoding="utf-8")
                self.assertIn(f"# BEGIN REXP_CLOUD {node_name}", ssh_txt)
                self.assertIn("ProxyJump campus-jump", ssh_txt)
                self.assertIn("Port 28123", ssh_txt)

                # Verify remote bootstrap script invariants (CgroupPlugin=disabled, root:root /run/slurm, 2100+ users)
                boot_calls = [stdin for argv, stdin in env["commands"] if argv[-2:] == ["sh", "-s"]]
                self.assertEqual(len(boot_calls), 1)
                self.assertIn("chown root:root /run/slurm /var/spool/slurmd", boot_calls[0])
                self.assertIn("useradd -m -u 2101 -s /bin/bash alice", boot_calls[0])
                self.assertIn("useradd -m -u 2102 -s /bin/bash bob", boot_calls[0])
                self.assertIn("useradd -m -u 2103 -s /bin/bash carol", boot_calls[0])

                # Verify bidirectional tunnel argv
                self.assertEqual(len(env["tunnels"]), 1)
                t_argv = env["tunnels"][0].argv
                self.assertIn("-L", t_argv)
                self.assertIn("198.51.100.10:16818:127.0.0.1:6818", t_argv)
                self.assertIn("-R", t_argv)
                self.assertIn("127.0.0.1:6817:198.51.100.10:6817", t_argv)

                # Verify Hub slurm.conf, gres.conf, static-ssh host, user_node_bindings, and scontrol reconfigure
                self.assertIn(f"NodeName={node_name}", env["slurm_conf"].read_text(encoding="utf-8"))
                self.assertIn(f"PartitionName=zone-cloud Nodes={node_name}", env["slurm_conf"].read_text(encoding="utf-8"))
                self.assertIn(f"NodeName={node_name} Name=gpu Type=rtx4090d File=/dev/nvidia0", env["gres_conf"].read_text(encoding="utf-8"))
                self.assertEqual(len(hub_store.list_user_node_bindings(node_id=node_name)), 2)
                self.assertIsNotNone(kernel.store.get_node(node_name))
                scontrol_calls = [argv for argv, _ in env["commands"] if "scontrol" in argv]
                self.assertEqual(len(scontrol_calls), 1)

                # 2. Reconcile while running -> stays attached; skips nonGpuMode=True; auto-attaches new full-GPU running instance
                rec1 = mgr.reconcile_once(
                    [
                        {
                            "id": "inst-4090d-1",
                            "provider": "autodl",
                            "status": "running",
                            "gpuName": "RTX 4090D",
                            "gpuCount": 1,
                            "nonGpuMode": False,
                            "ssh": {"host": "connect.example.invalid", "port": 28123, "user": "root"},
                        },
                        {
                            "id": "inst-nogpu-skip",
                            "provider": "autodl",
                            "status": "running",
                            "gpuName": "RTX 4090",
                            "gpuCount": 4,
                            "nonGpuMode": True,
                            "ssh": {"host": "connect.example.invalid", "port": 28124, "user": "root"},
                        },
                        {
                            "id": "inst-auto-2",
                            "provider": "autodl",
                            "status": "running",
                            "gpuName": "RTX 5090",
                            "gpuCount": 2,
                            "nonGpuMode": False,
                            "ssh": {"host": "connect.example.invalid", "port": 28125, "user": "root"},
                        },
                    ],
                    provider_states={"autodl": {"configured": True}},
                )
                self.assertTrue(rec1["ok"])
                self.assertEqual(len(rec1["detached"]), 0)
                self.assertEqual(len(rec1["attached"]), 1)
                self.assertEqual(rec1["attached"][0]["attachment"]["instanceId"], "inst-auto-2")
                self.assertEqual(len(mgr.list_attachments()), 2)

                # 3. Reconcile when provider errored -> MUST NOT falsely detach missing instances
                rec_err = mgr.reconcile_once(
                    [],
                    provider_states={"autodl": {"configured": True, "error": "upstream timeout"}},
                )
                self.assertEqual(len(rec_err["detached"]), 0)
                self.assertEqual(len(mgr.list_attachments()), 2)

                # 4. Reconcile when inst-4090d-1 is shutdown and inst-auto-2 is missing from healthy provider -> BOTH auto-detached!
                rec2 = mgr.reconcile_once(
                    [
                        {
                            "id": "inst-4090d-1",
                            "provider": "autodl",
                            "status": "shutdown",
                            "gpuName": "RTX 4090D",
                            "gpuCount": 1,
                            "ssh": {"host": "connect.example.invalid", "port": 28123, "user": "root"},
                        }
                    ],
                    provider_states={"autodl": {"configured": True}},
                )
                self.assertTrue(rec2["ok"])
                self.assertEqual(len(rec2["detached"]), 2)
                self.assertEqual(mgr.list_attachments(), [])
                self.assertEqual(len(mgr.list_attachments(include_detached=True)), 2)

                # Verify ALL tunnels stopped and ALL files/stores/bindings cleaned so zero NOT_RESPONDING ghosts linger
                self.assertTrue(all(t.stopped for t in env["tunnels"]))
                self.assertNotIn(node_name, env["slurm_conf"].read_text(encoding="utf-8"))
                self.assertNotIn("PartitionName=zone-cloud", env["slurm_conf"].read_text(encoding="utf-8"))
                self.assertNotIn(node_name, env["gres_conf"].read_text(encoding="utf-8"))
                self.assertNotIn(node_name, env["ssh_cfg"].read_text(encoding="utf-8"))
                self.assertEqual(hub_store.list_user_node_bindings(node_id=node_name), [])
                # Wildcard `*` bindings MUST remain untouched!
                self.assertEqual(len(hub_store.list_user_node_bindings(node_id="*")), 2)
                self.assertIsNone(kernel.store.get_node(node_name))
                static_hosts = (kernel.registry.get_plugin_config("providers", "static-ssh") or {}).get("hosts") or []
                self.assertEqual(static_hosts, [])
            finally:
                mgr.stop()
                kernel.stop()
                hub_store.close()

    def test_direct_tcp_probe_skips_jump_host_when_reachable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = self._build_env(Path(tmp), tcp_reachable=True)
            mgr: CloudSlurmManager = env["mgr"]
            try:
                res = mgr.attach(
                    provider="autodl",
                    instance_id="direct-1",
                    ssh_host="direct.example.invalid",
                    ssh_port=22022,
                    gpu_name="RTX 4090",
                    gpu_count=1,
                )
                self.assertEqual(res["attachment"]["jumpHost"], "")
                self.assertNotIn("ProxyJump", env["ssh_cfg"].read_text(encoding="utf-8"))
            finally:
                mgr.stop()
                env["kernel"].stop()
                env["hub_store"].close()

    def test_missing_slurmd_installs_deb_bundle_when_configured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env = self._build_env(tmp_path, tcp_reachable=True)
            mgr: CloudSlurmManager = env["mgr"]
            deb_dir = tmp_path / "debs"
            deb_dir.mkdir()
            (deb_dir / "slurm-26.11.deb").write_bytes(b"fake-deb")
            mgr.deb_bundle_path = deb_dir
            base_runner = mgr._cmd_runner

            def _missing_runner(argv, *, input_text=None, input_bytes=None, timeout_s=60.0):
                joined = " ".join(argv)
                if "test -x /usr/sbin/slurmd" in joined:
                    env["commands"].append((list(argv), input_text))
                    return CommandResult(0, stdout="MISSING\n")
                if "mktemp -d -t rexp-slurm-debs.XXXXXX" in joined:
                    env["commands"].append((list(argv), input_text))
                    return CommandResult(0, stdout="/tmp/rexp-slurm-debs.Ab12Cd\n")
                return base_runner(argv, input_text=input_text, input_bytes=input_bytes, timeout_s=timeout_s)

            mgr._cmd_runner = _missing_runner
            try:
                res = mgr.attach(
                    provider="autodl",
                    instance_id="fresh-node-1",
                    ssh_host="fresh.example.invalid",
                    ssh_port=22222,
                    gpu_name="RTX 4090",
                    gpu_count=1,
                )
                self.assertTrue(res["ok"])
                cmd_strings = [" ".join(a) for a, _ in env["commands"]]
                mk_cmds = [c for c in cmd_strings if "mktemp -d -t rexp-slurm-debs.XXXXXX" in c]
                self.assertEqual(len(mk_cmds), 1)
                self.assertIn("chmod 0700", mk_cmds[0])
                scp_cmds = [a for a, _ in env["commands"] if a and a[0] == "scp"]
                self.assertEqual(len(scp_cmds), 1)
                self.assertIn("BatchMode=yes", scp_cmds[0])
                self.assertIn("ConnectTimeout=15", scp_cmds[0])
                self.assertIn("--", scp_cmds[0])
                self.assertIn("cloud-autodl-fresh-node-1:/tmp/rexp-slurm-debs.Ab12Cd/", scp_cmds[0])
                self.assertTrue(any("slurm-26.11.deb" in c for c in cmd_strings))
                install_cmds = [c for c in cmd_strings if "dpkg -i /tmp/rexp-slurm-debs.Ab12Cd/*.deb" in c]
                self.assertEqual(len(install_cmds), 1)
                self.assertIn("DEBIAN_FRONTEND=noninteractive", install_cmds[0])
                self.assertIn("rm -rf /tmp/rexp-slurm-debs.Ab12Cd", install_cmds[0])
                self.assertIn("test -x /usr/sbin/slurmd", install_cmds[0])
                self.assertFalse(any("/tmp/rexp-slurm-debs/" in c for c in cmd_strings))
            finally:
                mgr.stop()
                env["kernel"].stop()
                env["hub_store"].close()


class TestCloudSlurmHttpMockRbacAndMcp(unittest.TestCase):
    def test_http_routes_rbac_confirm_guard_audit_and_mcp_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hub_store = HubStore(Path(tmp) / "hub")
            kernel = create_hub_kernel(
                mock_mode=True,
                monitoring_mode="always",
                sqlite_path=":memory:",
                hub_store=hub_store,
            )
            try:
                router = kernel.router
                viewer = AuthContext(user_id="bob", name="Bob", role="viewer", strategy="forward-auth")
                writer = AuthContext(user_id="alice", name="Alice", role="writer", strategy="forward-auth")
                admin = AuthContext(user_id="admin", name="Admin", role="admin", strategy="forward-auth")

                # 1. GET /api/plugins/cloud/slurm-attachments -> unauthenticated 401, viewer+ 200
                with self.assertRaises(RouteError) as cm_unauth:
                    router.dispatch("GET", "/api/plugins/cloud/slurm-attachments", user=None)
                self.assertEqual(cm_unauth.exception.status, 401)

                _, listed0 = router.dispatch("GET", "/api/plugins/cloud/slurm-attachments", user=viewer)
                self.assertTrue(listed0["enabled"])
                self.assertTrue(listed0["mock"])
                self.assertEqual(listed0["partition"], "zone-cloud")
                self.assertEqual(listed0["attachments"], [])

                # 2. RBAC on slurm-attach: viewer & writer -> 403 FORBIDDEN
                for non_admin in (viewer, writer):
                    with self.assertRaises(RouteError) as cm_forb:
                        router.dispatch(
                            "POST",
                            "/api/plugins/cloud/autodl/instances/autodl-mock-4090d/slurm-attach",
                            body={},
                            user=non_admin,
                        )
                    self.assertEqual(cm_forb.exception.status, 403)

                # 3. Invalid nodeName (shell injection) -> 400 INVALID_PARAMETER
                with self.assertRaises(RouteError) as cm_bad:
                    router.dispatch(
                        "POST",
                        "/api/plugins/cloud/autodl/instances/autodl-mock-4090d/slurm-attach",
                        body={"nodeName": "bad;id"},
                        user=admin,
                    )
                self.assertEqual(cm_bad.exception.status, 400)

                # 4. Admin mock slurm-attach -> 200, visible in attachments + TelemetryStore + audit log
                _, att_res = router.dispatch(
                    "POST",
                    "/api/plugins/cloud/autodl/instances/autodl-mock-4090d/slurm-attach",
                    body={"nodeName": "cloud-autodl-demo", "partition": "zone-cloud"},
                    user=admin,
                )
                self.assertTrue(att_res["ok"])
                self.assertEqual(att_res["attachment"]["nodeName"], "cloud-autodl-demo")
                self.assertEqual(att_res["attachment"]["gpuType"], "rtx4090d")

                _, listed1 = router.dispatch("GET", "/api/plugins/cloud/slurm-attachments", user=viewer)
                self.assertEqual(len(listed1["attachments"]), 1)
                self.assertEqual(listed1["attachments"][0]["nodeName"], "cloud-autodl-demo")
                self.assertIsNotNone(kernel.store.get_node("cloud-autodl-demo"))
                self.assertEqual(kernel.store.get_node("cloud-autodl-demo")["zone"], "zone-cloud")

                # Verify audit recorded in both HubStore and TelemetryStore
                audits = hub_store.list_audit(limit=10)
                self.assertTrue(any(a["action"] == "cloud.slurm.attach" and a["target_node"] == "cloud-autodl-demo" for a in audits))

                # 5. RBAC & strict confirm=true guard on slurm-detach
                for non_admin in (viewer, writer):
                    with self.assertRaises(RouteError) as cm_forb_det:
                        router.dispatch(
                            "POST",
                            "/api/plugins/cloud/autodl/instances/autodl-mock-4090d/slurm-detach",
                            body={"confirm": True},
                            user=non_admin,
                        )
                    self.assertEqual(cm_forb_det.exception.status, 403)

                for bad_confirm in ({}, {"confirm": False}, {"confirm": "true"}, {"confirm": 1}):
                    with self.assertRaises(RouteError) as cm_conf:
                        router.dispatch(
                            "POST",
                            "/api/plugins/cloud/autodl/instances/autodl-mock-4090d/slurm-detach",
                            body=bad_confirm,
                            user=admin,
                        )
                    self.assertEqual(cm_conf.exception.status, 400)
                    self.assertEqual(cm_conf.exception.code, "CONFIRMATION_REQUIRED")

                _, det_res = router.dispatch(
                    "POST",
                    "/api/plugins/cloud/autodl/instances/autodl-mock-4090d/slurm-detach",
                    body={"confirm": True},
                    user=admin,
                )
                self.assertTrue(det_res["ok"])
                self.assertIsNone(kernel.store.get_node("cloud-autodl-demo"))
                _, listed2 = router.dispatch("GET", "/api/plugins/cloud/slurm-attachments", user=viewer)
                self.assertEqual(listed2["attachments"], [])
                audits_after = hub_store.list_audit(limit=10)
                self.assertTrue(any(a["action"] == "cloud.slurm.detach" and a["target_node"] == "cloud-autodl-demo" for a in audits_after))

                # 6. MCP tool inventory (32 tools: 15 read, 11 write, 6 admin) + annotations + RBAC + confirm guard
                self.assertEqual(len(MCP_TOOL_SPECS), 32)
                by_name = {s["name"]: s for s in MCP_TOOL_SPECS}
                self.assertEqual(sum(1 for s in MCP_TOOL_SPECS if s["access"] == "read"), 15)
                self.assertEqual(sum(1 for s in MCP_TOOL_SPECS if s["access"] == "write"), 11)
                self.assertEqual(sum(1 for s in MCP_TOOL_SPECS if s["access"] == "admin"), 6)

                self.assertEqual(by_name["cloud_slurm_attach"]["requiredRole"], "admin")
                self.assertTrue(by_name["cloud_slurm_attach"]["annotations"]["openWorldHint"])
                self.assertFalse(by_name["cloud_slurm_attach"]["annotations"]["destructiveHint"])

                self.assertEqual(by_name["cloud_slurm_detach"]["requiredRole"], "admin")
                self.assertTrue(by_name["cloud_slurm_detach"]["annotations"]["openWorldHint"])
                self.assertTrue(by_name["cloud_slurm_detach"]["annotations"]["destructiveHint"])

                # Non-admin MCP calls -> FORBIDDEN
                for non_admin in (viewer, writer):
                    r_forb = execute_mcp_tool(
                        router,
                        "cloud_slurm_attach",
                        {"provider": "autodl", "instance_id": "autodl-mock-4090d"},
                        non_admin,
                        validate_args=True,
                    )
                    self.assertTrue(r_forb["isError"])
                    self.assertEqual(json.loads(r_forb["content"][0]["text"])["code"], "FORBIDDEN")

                # Admin MCP attach -> succeeds
                r_att = execute_mcp_tool(
                    router,
                    "cloud_slurm_attach",
                    {
                        "provider": "autodl",
                        "instance_id": "autodl-mock-4090d",
                        "node_name": "cloud-mcp-node",
                    },
                    admin,
                    validate_args=True,
                )
                self.assertFalse(r_att["isError"])
                att_payload = json.loads(r_att["content"][0]["text"])
                self.assertTrue(att_payload["ok"])
                self.assertEqual(att_payload["attachment"]["nodeName"], "cloud-mcp-node")

                # Admin MCP detach without confirm=True -> CONFIRMATION_REQUIRED
                r_no_conf = execute_mcp_tool(
                    router,
                    "cloud_slurm_detach",
                    {"provider": "autodl", "instance_id": "autodl-mock-4090d"},
                    admin,
                    validate_args=True,
                )
                self.assertTrue(r_no_conf["isError"])
                self.assertEqual(json.loads(r_no_conf["content"][0]["text"])["code"], "CONFIRMATION_REQUIRED")

                # Admin MCP detach with confirm=True -> succeeds
                r_det = execute_mcp_tool(
                    router,
                    "cloud_slurm_detach",
                    {"provider": "autodl", "instance_id": "autodl-mock-4090d", "confirm": True},
                    admin,
                    validate_args=True,
                )
                self.assertFalse(r_det["isError"])
                self.assertTrue(json.loads(r_det["content"][0]["text"])["ok"])

                # Dynamic SKILL.md and /api/ai/config reflect 32 tools including cloud_slurm_*
                _, ai_cfg = router.dispatch("GET", "/api/ai/config", user=admin)
                self.assertEqual(ai_cfg["toolsCount"], 32)
                _, sk = router.dispatch("GET", "/api/ai/skill", query={"format": "json"}, user=admin)
                self.assertIn("Available MCP Tools (32)", sk["markdown"])
                self.assertIn("cloud_slurm_attach", sk["markdown"])
                self.assertIn("cloud_slurm_detach", sk["markdown"])
            finally:
                kernel.stop()
                hub_store.close()

    def test_fastmcp_asgi_parity_for_cloud_slurm_tools(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from rexp.hub.asgi import create_hub_asgi_app
        except ImportError:
            self.skipTest("fastapi/mcp optional dependencies not installed")

        app = create_hub_asgi_app(mock_mode=True, monitoring_mode="always", enable_legacy_api=False)
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        with TestClient(app) as client:
            r_list = client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                headers=headers,
            )
            self.assertEqual(r_list.status_code, 200, r_list.text)
            tools = r_list.json()["result"]["tools"]
            self.assertEqual(len(tools), 32)
            by_name = {t["name"]: t for t in tools}
            self.assertIn("cloud_slurm_attach", by_name)
            self.assertIn("cloud_slurm_detach", by_name)
            self.assertTrue(by_name["cloud_slurm_attach"]["annotations"]["openWorldHint"])
            self.assertTrue(by_name["cloud_slurm_detach"]["annotations"]["destructiveHint"])

            r_att = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "cloud_slurm_attach",
                        "arguments": {
                            "provider": "autodl",
                            "instance_id": "autodl-mock-4090d",
                            "node_name": "cloud-asgi-demo",
                        },
                    },
                },
                headers=headers,
            )
            self.assertEqual(r_att.status_code, 200, r_att.text)
            res_att = r_att.json()["result"]
            self.assertFalse(res_att["isError"])
            self.assertEqual(json.loads(res_att["content"][0]["text"])["attachment"]["nodeName"], "cloud-asgi-demo")

            r_det_no_confirm = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "cloud_slurm_detach",
                        "arguments": {"provider": "autodl", "instance_id": "autodl-mock-4090d"},
                    },
                },
                headers=headers,
            )
            self.assertEqual(r_det_no_confirm.status_code, 200, r_det_no_confirm.text)
            res_no = r_det_no_confirm.json()["result"]
            self.assertTrue(res_no["isError"])
            self.assertEqual(json.loads(res_no["content"][0]["text"])["code"], "CONFIRMATION_REQUIRED")

            r_det_ok = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "cloud_slurm_detach",
                        "arguments": {
                            "provider": "autodl",
                            "instance_id": "autodl-mock-4090d",
                            "confirm": True,
                        },
                    },
                },
                headers=headers,
            )
            self.assertEqual(r_det_ok.status_code, 200, r_det_ok.text)
            res_ok = r_det_ok.json()["result"]
            self.assertFalse(res_ok["isError"])
            self.assertTrue(json.loads(res_ok["content"][0]["text"])["ok"])

    def test_disabled_cloud_slurm_returns_503_in_non_mock_mode(self) -> None:
        kernel = create_hub_kernel(
            mock_mode=False,
            monitoring_mode="standby",
            sqlite_path=":memory:",
            config_dict={
                "plugins": {
                    "providers": {
                        "static-ssh": {"enabled": False},
                        "slurm-nodes": {"enabled": False},
                    }
                }
            },
        )
        try:
            admin = AuthContext(user_id="admin", name="Admin", role="admin", strategy="forward-auth")
            _, listed = kernel.router.dispatch("GET", "/api/plugins/cloud/slurm-attachments", user=admin)
            self.assertFalse(listed["enabled"])
            self.assertEqual(listed["attachments"], [])

            with self.assertRaises(RouteError) as cm:
                kernel.router.dispatch(
                    "POST",
                    "/api/plugins/cloud/autodl/instances/inst-1/slurm-attach",
                    body={"host": "example.invalid", "port": 22000},
                    user=admin,
                )
            self.assertEqual(cm.exception.status, 503)
            self.assertEqual(cm.exception.code, "CLOUD_SLURM_DISABLED")
        finally:
            kernel.stop()


class _PermissionDeniedPath(type(Path())):
    """Real Path subclass deterministically raising PermissionError on read/write (cross-platform Windows & Linux)."""

    def read_text(self, *args, **kwargs):
        raise PermissionError(f"Permission denied: {self}")

    def read_bytes(self):
        raise PermissionError(f"Permission denied: {self}")

    def write_text(self, *args, **kwargs):
        raise PermissionError(f"Permission denied: {self}")


class TestCloudSlurmHardeningAndRealSubprocess(unittest.TestCase):
    def test_bootstrap_dash_n_umask_group_and_dead_slurmd_detection(self) -> None:
        topo = parse_slurmd_c_topology(
            "CPUs=16 Sockets=1 CoresPerSocket=8 ThreadsPerCore=2 RealMemory=64000"
        )
        cgroup_conf = render_container_cgroup_conf()
        slurm_conf = render_container_slurm_conf(
            node_name="cloud-autodl-deadchk",
            controller_host="hub-ctrl",
            topology=topo,
            partition="zone-cloud",
            gpu_type="rtx4090",
            gpu_count=1,
        )
        gres_conf = render_container_gres_conf("cloud-autodl-deadchk", "rtx4090", 1)
        script = render_remote_bootstrap_script(
            node_name="cloud-autodl-deadchk",
            container_cgroup_conf=cgroup_conf,
            container_slurm_conf=slurm_conf,
            container_gres_conf=gres_conf,
            slurm_key_b64=base64.b64encode(b"secret-key-0123456789abcdef").decode("ascii"),
        )
        # 1. Explicit -N <node_name> passed to slurmd
        self.assertIn("/usr/sbin/slurmd -N cloud-autodl-deadchk -f /etc/slurm/slurm.conf", script)
        # 2. (umask 077; ...) wraps slurm.key creation BEFORE chown/chmod
        umask_pos = script.find("(umask 077;")
        chown_pos = script.find("chown slurm:slurm /etc/slurm/slurm.key")
        self.assertGreater(umask_pos, 0)
        self.assertGreater(chown_pos, umask_pos)
        # 3. Handles pre-existing slurm group
        self.assertIn("useradd -r -M -g slurm -s /usr/sbin/nologin slurm", script)
        # 4. Real liveness failure exits non-zero with log tail on stderr (no `|| true` on final check!)
        self.assertIn("tail -n 50 /var/log/slurmd.log >&2", script)
        self.assertIn("exit 1", script)
        self.assertNotIn("pgrep -x slurmd | head -n 1 || true; fi", script)

        # 5. Execute the exact liveness check section under real POSIX `sh` when available
        sh_bin = shutil.which("sh")
        if sh_bin:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                fake_slurmd = root / "fake_slurmd.sh"
                fake_slurmd.write_text(
                    "#!/bin/sh\necho 'fatal: auth/slurm key mismatch' >&2\nexit 2\n",
                    encoding="utf-8",
                )
                try:
                    fake_slurmd.chmod(0o755)
                except OSError:
                    pass
                log_file = root / "slurmd.log"
                pid_file = root / "slurmd.pid"

                def _to_posix(p: Path) -> str:
                    if os.name != "nt":
                        return str(p)
                    rcyg = subprocess.run([sh_bin, "-c", 'cygpath -u "$1"', "--", str(p)], capture_output=True, text=True, timeout=5)
                    if rcyg.returncode == 0 and rcyg.stdout.strip().startswith("/"):
                        return rcyg.stdout.strip()
                    posix_s = p.as_posix()
                    return f"/{posix_s[0].lower()}{posix_s[2:]}"

                # Extract from the nohup launch line through the end and point paths at our temp files
                launch_idx = script.index("nohup /usr/sbin/slurmd ")
                liveness_snippet = "set -eu\n" + script[launch_idx:]
                liveness_snippet = (
                    liveness_snippet.replace("/usr/sbin/slurmd", _to_posix(fake_slurmd))
                    .replace("/var/log/slurmd.log", _to_posix(log_file))
                    .replace("/run/slurm/slurmd.pid", _to_posix(pid_file))
                    .replace("pgrep -x slurmd", "false")
                )
                res_dead = subprocess.run(
                    [sh_bin, "-s"],
                    input=liveness_snippet,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertNotEqual(res_dead.returncode, 0, "Dead slurmd must fail with non-zero exit code")
                self.assertIn("fatal: auth/slurm key mismatch", res_dead.stderr)

    def test_dcu_gres_sync_users_crlf_ssh_config_and_strict_config_validation(self) -> None:
        # 1. DCU (bw1000) gres.conf never emits /dev/nvidia*
        g_dcu1 = render_container_gres_conf("cloud-scnet-dcu1", "bw1000", 1)
        self.assertIn("File=/dev/kfd", g_dcu1)
        self.assertNotIn("/dev/nvidia", g_dcu1)
        g_dcu4 = render_container_gres_conf("cloud-scnet-dcu4", "bw1000", 4)
        self.assertIn("AutoDetect=rsmi", g_dcu4)
        self.assertNotIn("/dev/nvidia", g_dcu4)

        # 2. validate_sync_users merges preferring concrete uid >= 1000 over None & rejects uid < 1000
        merged = validate_sync_users(
            [
                {"username": "alice", "uid": None},
                {"username": "alice", "uid": 2101},
                {"username": "bob", "uid": 2102},
                {"username": "bob", "uid": None},
                {"username": "lowuid", "uid": 500},
                {"username": "baduid", "uid": "abc"},
                {"username": "booluid", "uid": True},
                {"username": "root", "uid": 0},
                {"username": "nouid"},
            ]
        )
        self.assertEqual(merged, [("alice", 2101), ("bob", 2102), ("nouid", None)])

        # 3. CRLF tolerance in upsert_managed_block & remove_managed_block
        crlf_cfg = (
            "Host existing\r\n"
            "    HostName 198.51.100.5\r\n\r\n"
            "# BEGIN REXP_CLOUD cloud-crlf-1\r\n"
            "Host cloud-crlf-1\r\n"
            "    Port 22001\r\n"
            "# END REXP_CLOUD cloud-crlf-1\r\n"
        )
        updated = upsert_managed_block(crlf_cfg, "cloud-crlf-1", "Host cloud-crlf-1\r\n    Port 22002\r\n")
        self.assertEqual(updated.count("# BEGIN REXP_CLOUD cloud-crlf-1"), 1)
        self.assertIn("Port 22002", updated)
        self.assertNotIn("Port 22001", updated)
        self.assertNotIn("\r", updated)
        removed = remove_managed_block(crlf_cfg, "cloud-crlf-1")
        self.assertNotIn("cloud-crlf-1", removed)
        self.assertIn("Host existing", removed)

        # 4. OpenSSH IdentityFile quoting, ssh_key injection rejection, and Include ~/.ssh/config for short alias jumpHost
        blk_alias = render_ssh_config_block(
            node_name="cloud-autodl-j1",
            ssh_host="connect.example.invalid",
            ssh_port=28123,
            ssh_user="root",
            ssh_key="/tmp/rexp_ed25519",
            jump_host="bastion-edge",
        )
        self.assertIn('IdentityFile "/tmp/rexp_ed25519"', blk_alias)
        self.assertIn("Host bastion-edge\n    Include ~/.ssh/config", blk_alias)
        self.assertIn("ProxyJump bastion-edge", blk_alias)

        blk_explicit = render_ssh_config_block(
            node_name="cloud-autodl-j2",
            ssh_host="connect.example.invalid",
            ssh_port=28123,
            jump_host="jumpuser@198.51.100.2:2222",
        )
        self.assertNotIn("Include ~/.ssh/config", blk_explicit)
        self.assertIn("ProxyJump jumpuser@198.51.100.2:2222", blk_explicit)

        for bad_key in ("/tmp/my key", '/tmp/key"inject', "/tmp/key'q", "/tmp/key#comment", "-oProxyCommand=id"):
            with self.assertRaises(ValueError, msg=f"Should reject ssh_key={bad_key!r}"):
                render_ssh_config_block(
                    node_name="cloud-autodl-k",
                    ssh_host="connect.example.invalid",
                    ssh_port=22,
                    ssh_key=bad_key,
                )

        # 5. Strict validation in CloudSlurmManager.__init__ & from_config
        for bad_kw in (
            {"sudo_bin": "sudo; id"},
            {"scontrol_bin": "-bad"},
            {"ssh_bin": "ssh -o ProxyCommand=id"},
            {"scp_bin": ""},
            {"cluster_name": "bad;cluster"},
            {"slurmctld_port": True},
            {"slurmd_port": 70000},
            {"port_range": (16820, 16810)},
        ):
            with self.assertRaises(ValueError, msg=f"Should reject __init__ kwargs={bad_kw!r}"):
                CloudSlurmManager(**bad_kw)

        with self.assertRaises(ValueError):
            CloudSlurmManager.from_config({"portRange": [True, 16850]})
        with self.assertRaises(ValueError):
            CloudSlurmManager.from_config({"sudoBin": "sudo && rm -rf /"})

    def test_unreadable_slurm_conf_atomic_sudo_install_and_slurm_key_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sudo_calls: list[tuple[list[str], str | None, str | Path | None]] = []

            def _sudo_runner(argv, *, input_text=None, input_bytes=None, timeout_s=60.0, cwd=None):
                av = list(argv)
                sudo_calls.append((av, input_text, cwd))
                if av[:3] == ["sudo", "-n", "cat"]:
                    return CommandResult(0, stdout="ClusterName=rexp\nNodeName=lan1 CPUs=8 State=UNKNOWN\n")
                if av[:5] == ["sudo", "-n", "python3", "-I", "-c"]:
                    # Execute the real atomic writer snippet locally with sys.executable -I to prove real same-dir rename!
                    real_script = av[5]
                    real_dest = av[6]
                    real_mode = av[7]
                    proc = subprocess.run(
                        [sys.executable, "-I", "-c", real_script, real_dest, real_mode],
                        input=(input_text or "").encode("utf-8"),
                        capture_output=True,
                        timeout=10.0,
                        shell=False,
                    )
                    return CommandResult(
                        proc.returncode,
                        stdout=proc.stdout.decode("utf-8", errors="replace"),
                        stderr=proc.stderr.decode("utf-8", errors="replace"),
                    )
                if av[:4] == ["sudo", "-n", "base64", "-w"]:
                    return CommandResult(1, stderr="sudo: a password is required\n")
                return CommandResult(0, stdout="")

            # 1. _read_text_file distinguishes FileNotFoundError vs PermissionError (fail-closed when use_sudo=False)
            mgr_no_sudo = CloudSlurmManager(
                enabled=True,
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                use_sudo=False,
                slurm_key_path=tmp_path / "missing.key",
                cmd_runner=_sudo_runner,
            )
            try:
                self.assertEqual(mgr_no_sudo._read_text_file(tmp_path / "does_not_exist.conf"), "")
                denied_path = _PermissionDeniedPath(tmp_path / "slurm.conf")
                with self.assertRaises(RuntimeError) as cm_perm:
                    mgr_no_sudo._read_text_file(denied_path, allow_sudo=True)
                self.assertIn("Permission denied", str(cm_perm.exception))

                # Missing configured slurm.key MUST fail fast (fail-closed)
                with self.assertRaises(RuntimeError) as cm_key:
                    mgr_no_sudo._read_slurm_key_b64()
                self.assertIn("slurm.key", str(cm_key.exception))

                # Unreadable slurm.key with use_sudo=False MUST fail fast
                mgr_no_sudo.slurm_key_path = _PermissionDeniedPath(tmp_path / "slurm.key")
                with self.assertRaises(RuntimeError):
                    mgr_no_sudo._read_slurm_key_b64()

                # Explicit empty slurm_key_path="" is allowed as unit-test opt-out
                mgr_empty_key = CloudSlurmManager(enabled=True, slurm_key_path="")
                try:
                    self.assertIsNone(mgr_empty_key.slurm_key_path)
                    self.assertIsNone(mgr_empty_key._read_slurm_key_b64())
                finally:
                    mgr_empty_key.stop()
            finally:
                mgr_no_sudo.stop()

            # 2. With use_sudo=True: _read_text_file falls back to `sudo -n cat`;
            #    _write_text_file uses same-dir POSIX atomic helper via stdin (NEVER `sudo tee` or `/tmp` `install`!)
            mgr_sudo = CloudSlurmManager(
                enabled=True,
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                use_sudo=True,
                slurm_key_path=tmp_path / "slurm.key",
                cmd_runner=_sudo_runner,
            )
            try:
                denied_conf = _PermissionDeniedPath(tmp_path / "slurm.conf")
                txt = mgr_sudo._read_text_file(denied_conf, allow_sudo=True)
                self.assertIn("ClusterName=rexp", txt)

                # Simulate PermissionError on direct write by pointing to an unwritable parent path subclass
                target_conf = tmp_path / "etc_slurm_conf"

                class _UnwritableParentPath(type(Path())):
                    @property
                    def parent(self):
                        class _DeniedParent:
                            def mkdir(self, *a, **kw):
                                raise PermissionError("read-only /etc/slurm")
                        return _DeniedParent()

                mgr_sudo._write_text_file(
                    _UnwritableParentPath(target_conf),
                    "NodeName=cloud-test CPUs=8\n",
                    mode=0o644,
                    allow_sudo=True,
                )
                self.assertEqual(target_conf.read_text(encoding="utf-8"), "NodeName=cloud-test CPUs=8\n")
                # Zero leftover .tmp files in destination directory
                self.assertEqual(list(tmp_path.glob("*.tmp")), [])
                py_writes = [(av, inp, cw) for av, inp, cw in sudo_calls if av[:5] == ["sudo", "-n", "python3", "-I", "-c"]]
                self.assertEqual(len(py_writes), 1)
                self.assertEqual(py_writes[0][0][5], _PRIVILEGED_ATOMIC_WRITE_PY)
                self.assertEqual(py_writes[0][0][6], str(target_conf))
                self.assertEqual(py_writes[0][0][7], "0644")
                self.assertEqual(py_writes[0][1], "NodeName=cloud-test CPUs=8\n")
                self.assertEqual(py_writes[0][2], "/")
                # NEVER uses sudo tee or cross-filesystem sudo install
                self.assertFalse(any("tee" in av or "install" in av for av, _, _ in sudo_calls))

                # Also verify explicit privilegedWriteBin helper option
                mgr_helper = CloudSlurmManager(
                    enabled=True,
                    controller_host="hub-ctrl",
                    controller_ip="198.51.100.10",
                    use_sudo=True,
                    privileged_write_bin="/usr/local/sbin/rexp-atomic-write",
                    cmd_runner=_sudo_runner,
                )
                try:
                    mgr_helper._write_text_file(
                        _UnwritableParentPath(tmp_path / "via_helper.conf"),
                        "ClusterName=rexp\n",
                        mode=0o644,
                        allow_sudo=True,
                    )
                    helper_calls = [av for av, _, _ in sudo_calls if "/usr/local/sbin/rexp-atomic-write" in av]
                    self.assertEqual(len(helper_calls), 1)
                    self.assertEqual(
                        helper_calls[0],
                        ["sudo", "-n", "/usr/local/sbin/rexp-atomic-write", "--mode", "0644", "--", str(tmp_path / "via_helper.conf")],
                    )
                finally:
                    mgr_helper.stop()

                # Failing `sudo -n base64 -w 0` on slurm.key MUST fail closed!
                mgr_sudo.slurm_key_path = _PermissionDeniedPath(tmp_path / "slurm.key")
                with self.assertRaises(RuntimeError) as cm_skey:
                    mgr_sudo._read_slurm_key_b64()
                self.assertIn("sudo base64", str(cm_skey.exception))
            finally:
                mgr_sudo.stop()

    def test_partial_attach_full_rollback_port_and_name_reuse_and_reattach_rename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            hub_store = HubStore(tmp_path / "hub")
            hub_store._conn.execute(
                """
                INSERT INTO user_node_bindings(
                    username, node_id, node_instance_id, uid, verified_at,
                    server_username, auth_provider, linked_legacy_user, updated_at
                ) VALUES ('alice', '*', '', 2101, '2026-01-01T00:00:00Z', 'alice', 'forward-auth', NULL, '2026-01-01T00:00:00Z')
                """
            )
            hub_store._conn.commit()

            plugins_yaml = tmp_path / "plugins.yaml"
            hub_config_yaml = tmp_path / "hub_config.yaml"
            hub_config_yaml.write_text(
                yaml.safe_dump({"plugins": {"providers": {"static-ssh": {"hosts": []}}}}),
                encoding="utf-8",
            )

            kernel = create_hub_kernel(
                mock_mode=False,
                monitoring_mode="standby",
                sqlite_path=":memory:",
                plugins_config_path=plugins_yaml,
                hub_store=hub_store,
                config_dict={
                    "plugins": {
                        "providers": {
                            "static-ssh": {"enabled": True, "hosts": []},
                            "slurm-nodes": {"enabled": False},
                        }
                    }
                },
            )
            slurm_conf = tmp_path / "slurm.conf"
            slurm_conf.write_text(
                "ClusterName=rexp\nNodeName=node-lan CPUs=16 State=UNKNOWN\nPartitionName=zone-a Nodes=node-lan Default=YES State=UP\n",
                encoding="utf-8",
            )
            gres_conf = tmp_path / "gres.conf"
            gres_conf.write_text("NodeName=node-lan Name=gpu Type=rtx4090 File=/dev/nvidia0\n", encoding="utf-8")
            ssh_cfg = tmp_path / "config.hub"
            slurm_key = tmp_path / "slurm.key"
            slurm_key.write_bytes(b"0123456789abcdef0123456789abcdef")

            fail_first_scontrol = {"remaining": 1}
            scontrol_calls: list[list[str]] = []
            tunnels: list[_FakeTunnelHandle] = []

            def _runner(argv, *, input_text=None, input_bytes=None, timeout_s=60.0):
                av = list(argv)
                joined = " ".join(av)
                if "test -x /usr/sbin/slurmd" in joined:
                    return CommandResult(0, stdout="INSTALLED\n")
                if "/usr/sbin/slurmd -C" in joined:
                    return CommandResult(
                        0,
                        stdout="NodeName=c CPUs=16 Sockets=1 CoresPerSocket=8 ThreadsPerCore=2 RealMemory=64000\n",
                    )
                if av[-2:] == ["sh", "-s"]:
                    return CommandResult(0, stdout="9999\n")
                if "scontrol" in av:
                    scontrol_calls.append(av)
                    if fail_first_scontrol["remaining"] > 0:
                        fail_first_scontrol["remaining"] -= 1
                        return CommandResult(1, stderr="slurmctld busy")
                    return CommandResult(0, stdout="")
                return CommandResult(0, stdout="")

            def _starter(argv):
                h = _FakeTunnelHandle(list(argv), pid=51000 + len(tunnels))
                tunnels.append(h)
                return h

            mgr = CloudSlurmManager(
                enabled=True,
                db_path=tmp_path / "cloud_slurm.db",
                partition="zone-cloud",
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                port_range=(16818, 16820),
                ssh_config_path=ssh_cfg,
                slurm_conf_path=slurm_conf,
                gres_conf_path=gres_conf,
                slurm_key_path=slurm_key,
                reconcile_interval_s=0.0,
                use_sudo=False,
                hub_config_path=hub_config_yaml,
                hub_store=hub_store,
                registry=kernel.registry,
                telemetry_store=kernel.store,
                plugin_host=kernel.plugin_host,
                scheduler=_IdleTestScheduler(),
                cmd_runner=_runner,
                tcp_prober=lambda _h, _p, _t: True,
                port_prober=lambda _ip, _port: True,
                tunnel_starter=_starter,
            )
            try:
                # 1. Step 9 (`scontrol reconfigure`) fails -> full declarative rollback of Steps 1..8 + rollback reload!
                with self.assertRaises(RuntimeError):
                    mgr.attach(
                        provider="autodl",
                        instance_id="inst-fail",
                        node_name="cloud-reusable-node",
                        ssh_host="fail.example.invalid",
                        ssh_port=22001,
                        gpu_name="RTX 4090",
                        gpu_count=1,
                    )

                # Every Hub artifact rolled back cleanly
                self.assertEqual(len(tunnels), 1)
                self.assertTrue(tunnels[0].stopped, "Tunnel must be stopped on rollback")
                self.assertNotIn("cloud-reusable-node", slurm_conf.read_text(encoding="utf-8"))
                self.assertNotIn("PartitionName=zone-cloud", slurm_conf.read_text(encoding="utf-8"))
                self.assertNotIn("cloud-reusable-node", gres_conf.read_text(encoding="utf-8"))
                self.assertNotIn("cloud-reusable-node", ssh_cfg.read_text(encoding="utf-8"))
                self.assertEqual(hub_store.list_user_node_bindings(node_id="cloud-reusable-node"), [])
                self.assertEqual(len(hub_store.list_user_node_bindings(node_id="*")), 1)
                self.assertIsNone(kernel.store.get_node("cloud-reusable-node"))
                # Rollback called best-effort scontrol reconfigure (1 failed attach call + 1 rollback call = 2)
                self.assertEqual(len(scontrol_calls), 2)
                # plugins.yaml MUST NOT be clobbered by _upsert_static_ssh_host!
                self.assertFalse(plugins_yaml.exists(), "registry.save() must NOT clobber plugins.yaml")
                # YAML hubConfigPath cleaned on rollback
                cfg_yaml_data = yaml.safe_load(hub_config_yaml.read_text(encoding="utf-8"))
                self.assertEqual(cfg_yaml_data["plugins"]["providers"]["static-ssh"]["hosts"], [])

                # Row status is 'error'
                err_row = mgr.get_attachment("autodl", "inst-fail")
                self.assertIsNotNone(err_row)
                self.assertEqual(err_row["status"], "error")

                # 2. `'error'` row does NOT permanently lock local_port (16818) or node_name!
                res2 = mgr.attach(
                    provider="autodl",
                    instance_id="inst-good",
                    node_name="cloud-reusable-node",
                    ssh_host="good.example.invalid",
                    ssh_port=22002,
                    gpu_name="RTX 4090",
                    gpu_count=1,
                )
                self.assertTrue(res2["ok"])
                self.assertEqual(res2["attachment"]["nodeName"], "cloud-reusable-node")
                self.assertEqual(res2["attachment"]["localPort"], 16818)
                # YAML hubConfigPath persisted cleanly without touching plugins.yaml
                self.assertFalse(plugins_yaml.exists())
                cfg_yaml_after = yaml.safe_load(hub_config_yaml.read_text(encoding="utf-8"))
                self.assertEqual(
                    [h["id"] for h in cfg_yaml_after["plugins"]["providers"]["static-ssh"]["hosts"]],
                    ["cloud-reusable-node"],
                )

                # 3. Re-attach same instance with DIFFERENT node_name & partition -> old node cleanly removed!
                res3 = mgr.attach(
                    provider="autodl",
                    instance_id="inst-good",
                    node_name="cloud-renamed-node",
                    partition="zone-cloud-v2",
                    ssh_host="good.example.invalid",
                    ssh_port=22002,
                    gpu_name="RTX 4090",
                    gpu_count=1,
                )
                self.assertTrue(res3["ok"])
                self.assertEqual(res3["attachment"]["nodeName"], "cloud-renamed-node")
                self.assertEqual(res3["attachment"]["partition"], "zone-cloud-v2")
                self.assertNotIn("cloud-reusable-node", slurm_conf.read_text(encoding="utf-8"))
                self.assertNotIn("PartitionName=zone-cloud ", slurm_conf.read_text(encoding="utf-8"))
                self.assertIn("cloud-renamed-node", slurm_conf.read_text(encoding="utf-8"))
                self.assertIn("PartitionName=zone-cloud-v2 Nodes=cloud-renamed-node", slurm_conf.read_text(encoding="utf-8"))
                self.assertNotIn("cloud-reusable-node", gres_conf.read_text(encoding="utf-8"))
                self.assertNotIn("cloud-reusable-node", ssh_cfg.read_text(encoding="utf-8"))
                self.assertEqual(hub_store.list_user_node_bindings(node_id="cloud-reusable-node"), [])
                self.assertEqual(len(hub_store.list_user_node_bindings(node_id="cloud-renamed-node")), 1)
                self.assertIsNone(kernel.store.get_node("cloud-reusable-node"))
                self.assertIsNotNone(kernel.store.get_node("cloud-renamed-node"))
                cfg_yaml_renamed = yaml.safe_load(hub_config_yaml.read_text(encoding="utf-8"))
                self.assertEqual(
                    [h["id"] for h in cfg_yaml_renamed["plugins"]["providers"]["static-ssh"]["hosts"]],
                    ["cloud-renamed-node"],
                )
            finally:
                mgr.stop()
                kernel.stop()
                hub_store.close()

    def test_real_ssh_tunnel_handle_stderr_flood_early_exit_tcp_readiness_and_stop_race(self) -> None:
        # 1. >100KB stderr flood does NOT deadlock child subprocess; stderr_tail stays bounded <= 4096 chars
        with tempfile.TemporaryDirectory() as td:
            done_marker = Path(td) / "flood_done.txt"
            flood_script = (
                "import pathlib, sys, time\n"
                "sys.stderr.write('X' * 140000 + 'TAIL_MARKER_END\\n')\n"
                "sys.stderr.flush()\n"
                f"pathlib.Path({str(done_marker)!r}).write_text('ok', encoding='utf-8')\n"
                "time.sleep(15)\n"
            )
            h_flood = SshTunnelHandle([sys.executable, "-c", flood_script], ready_timeout_s=3.0)
            try:
                self.assertIsNone(h_flood.start_error)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not done_marker.exists():
                    time.sleep(0.05)
                self.assertTrue(done_marker.exists(), "Subprocess deadlocked on stderr pipe!")
                deadline_tail = time.monotonic() + 3.0
                while time.monotonic() < deadline_tail and "TAIL_MARKER_END" not in h_flood.stderr_tail:
                    time.sleep(0.05)
                self.assertIn("TAIL_MARKER_END", h_flood.stderr_tail)
                self.assertLessEqual(len(h_flood.stderr_tail), 4096)
            finally:
                h_flood.stop()

        # 2. Early exit captures stderr tail in start_error
        early_script = (
            "import sys\n"
            "sys.stderr.write('Permission denied (publickey).\\n')\n"
            "sys.stderr.flush()\n"
            "sys.exit(255)\n"
        )
        h_early = SshTunnelHandle([sys.executable, "-c", early_script], ready_timeout_s=2.0)
        try:
            self.assertIsNotNone(h_early.start_error)
            self.assertIn("255", h_early.start_error)
            self.assertIn("Permission denied (publickey)", h_early.start_error)
        finally:
            h_early.stop()

        # 3. Real TCP readiness wait: subprocess binds 127.0.0.1:<port> after 0.25s delay
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
            probe_sock.bind(("127.0.0.1", 0))
            free_port = int(probe_sock.getsockname()[1])

        bind_script = (
            "import socket, time\n"
            "time.sleep(0.25)\n"
            "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
            "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
            f"s.bind(('127.0.0.1', {free_port}))\n"
            "s.listen(4)\n"
            "time.sleep(15)\n"
        )
        t0 = time.monotonic()
        h_ready = SshTunnelHandle(
            [sys.executable, "-c", bind_script],
            ready_host="127.0.0.1",
            ready_port=free_port,
            ready_timeout_s=5.0,
        )
        elapsed = time.monotonic() - t0
        try:
            self.assertIsNone(h_ready.start_error)
            self.assertTrue(h_ready.is_alive)
            self.assertGreaterEqual(elapsed, 0.2, "Should wait until TCP port is actually listening")
            with socket.create_connection(("127.0.0.1", free_port), timeout=1.0):
                pass
        finally:
            h_ready.stop()

        # 4. Readiness timeout fails cleanly and terminates child when port never opens
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock2:
            probe_sock2.bind(("127.0.0.1", 0))
            unused_port = int(probe_sock2.getsockname()[1])
        h_timeout = SshTunnelHandle(
            [sys.executable, "-c", "import time; time.sleep(15)"],
            ready_host="127.0.0.1",
            ready_port=unused_port,
            ready_timeout_s=0.35,
        )
        try:
            self.assertIsNotNone(h_timeout.start_error)
            self.assertIn("did not become ready", h_timeout.start_error)
            self.assertFalse(h_timeout.is_alive)
        finally:
            h_timeout.stop()

        # 5. Concurrent stop() vs _spawn() leaves zero orphan processes
        for _ in range(3):
            h_race = SshTunnelHandle([sys.executable, "-c", "import time; time.sleep(15)"], ready_timeout_s=0.1)
            h_race.stop()
            self.assertFalse(h_race.is_alive)
            self.assertIsNone(h_race.pid)

    def test_hub_restart_tunnel_respawn_and_pid_identity_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_file = tmp_path / "cloud_slurm.db"
            slurm_conf = tmp_path / "slurm.conf"
            slurm_conf.write_text("ClusterName=rexp\n", encoding="utf-8")
            gres_conf = tmp_path / "gres.conf"
            gres_conf.write_text("", encoding="utf-8")
            ssh_cfg = tmp_path / "config.hub"
            slurm_key = tmp_path / "slurm.key"
            slurm_key.write_bytes(b"0123456789abcdef0123456789abcdef")

            def _runner(argv, *, input_text=None, input_bytes=None, timeout_s=60.0):
                joined = " ".join(argv)
                if "test -x /usr/sbin/slurmd" in joined:
                    return CommandResult(0, stdout="INSTALLED\n")
                if "/usr/sbin/slurmd -C" in joined:
                    return CommandResult(
                        0,
                        stdout="NodeName=x CPUs=8 Sockets=1 CoresPerSocket=4 ThreadsPerCore=2 RealMemory=32000\n",
                    )
                return CommandResult(0, stdout="1234\n")

            tunnels_1: list[_FakeTunnelHandle] = []
            mgr1 = CloudSlurmManager(
                enabled=True,
                db_path=db_file,
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                port_range=(16818, 16825),
                ssh_config_path=ssh_cfg,
                slurm_conf_path=slurm_conf,
                gres_conf_path=gres_conf,
                slurm_key_path=slurm_key,
                reconcile_interval_s=0.0,
                use_sudo=False,
                scheduler=_IdleTestScheduler(),
                cmd_runner=_runner,
                tcp_prober=lambda _h, _p, _t: True,
                port_prober=lambda _ip, _port: True,
                tunnel_starter=lambda argv: (tunnels_1.append(_FakeTunnelHandle(list(argv), pid=61001)) or tunnels_1[-1]),
            )
            try:
                res = mgr1.attach(
                    provider="autodl",
                    instance_id="persist-1",
                    ssh_host="persist.example.invalid",
                    ssh_port=22011,
                    gpu_name="RTX 4090",
                    gpu_count=1,
                )
                self.assertEqual(res["attachment"]["tunnelPid"], 61001)
            finally:
                mgr1.stop()

            # Simulate Hub restart with a fresh CloudSlurmManager on the same SQLite DB
            tunnels_2: list[_FakeTunnelHandle] = []
            proc_root = tmp_path / "fake_proc"
            proc_root.mkdir()
            mgr2 = CloudSlurmManager(
                enabled=True,
                db_path=db_file,
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                port_range=(16818, 16825),
                ssh_config_path=ssh_cfg,
                slurm_conf_path=slurm_conf,
                gres_conf_path=gres_conf,
                slurm_key_path=slurm_key,
                reconcile_interval_s=0.0,
                use_sudo=False,
                cmd_runner=_runner,
                tcp_prober=lambda _h, _p, _t: True,
                port_prober=lambda _ip, _port: True,
                tunnel_starter=lambda argv: (tunnels_2.append(_FakeTunnelHandle(list(argv), pid=62002)) or tunnels_2[-1]),
                proc_root=proc_root,
            )
            try:
                mgr2.start()
                self.assertEqual(len(tunnels_2), 1, "start() must automatically respawn persisted attached tunnels")
                self.assertEqual(tunnels_2[0].argv[-1], "cloud-autodl-persist-1")
                att_after = mgr2.get_attachment("autodl", "persist-1")
                self.assertEqual(att_after["tunnelPid"], 62002)

                # PID identity safety verification against /proc/<pid>/cmdline
                child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"])
                try:
                    pid_dir = proc_root / str(child.pid)
                    pid_dir.mkdir(parents=True)
                    # Unrelated process cmdline -> MUST NOT match or kill!
                    (pid_dir / "cmdline").write_bytes(b"/usr/bin/python3\x00worker.py\x00")
                    self.assertFalse(_verify_linux_tunnel_pid(child.pid, "cloud-autodl-persist-1", proc_root=proc_root))
                    killed_wrong = mgr2._stop_tunnel_for(
                        ("autodl", "other-inst"),
                        child.pid,
                        expected_node_name="cloud-autodl-persist-1",
                    )
                    self.assertFalse(killed_wrong)
                    self.assertIsNone(child.poll(), "Unrelated process must NOT be killed on PID reuse!")

                    # Matching ssh but DIFFERENT node_name -> MUST NOT match!
                    (pid_dir / "cmdline").write_bytes(b"/usr/bin/ssh\x00-N\x00cloud-autodl-different\x00")
                    self.assertFalse(_verify_linux_tunnel_pid(child.pid, "cloud-autodl-persist-1", proc_root=proc_root))

                    # Matching ssh AND exact node_name -> verified!
                    (pid_dir / "cmdline").write_bytes(b"/usr/bin/ssh\x00-N\x00cloud-autodl-persist-1\x00")
                    self.assertTrue(_verify_linux_tunnel_pid(child.pid, "cloud-autodl-persist-1", proc_root=proc_root))
                finally:
                    child.terminate()
                    child.wait(timeout=3.0)
            finally:
                mgr2.stop()

    def test_reconcile_race_guard_non_gpu_detach_backoff_and_clean_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            slurm_conf = tmp_path / "slurm.conf"
            slurm_conf.write_text("ClusterName=rexp\n", encoding="utf-8")
            gres_conf = tmp_path / "gres.conf"
            gres_conf.write_text("", encoding="utf-8")
            ssh_cfg = tmp_path / "config.hub"
            slurm_key = tmp_path / "slurm.key"
            slurm_key.write_bytes(b"0123456789abcdef0123456789abcdef")

            attach_attempts = {"bad-auto": 0}

            def _runner(argv, *, input_text=None, input_bytes=None, timeout_s=60.0):
                joined = " ".join(argv)
                if "cloud-autodl-bad-auto" in joined and "test -x /usr/sbin/slurmd" in joined:
                    attach_attempts["bad-auto"] += 1
                    return CommandResult(255, stderr="Connection refused")
                if "test -x /usr/sbin/slurmd" in joined:
                    return CommandResult(0, stdout="INSTALLED\n")
                if "/usr/sbin/slurmd -C" in joined:
                    return CommandResult(
                        0,
                        stdout="NodeName=x CPUs=8 Sockets=1 CoresPerSocket=4 ThreadsPerCore=2 RealMemory=32000\n",
                    )
                return CommandResult(0, stdout="1234\n")

            mgr = CloudSlurmManager(
                enabled=True,
                db_path=tmp_path / "cloud_slurm.db",
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                port_range=(16818, 16825),
                ssh_config_path=ssh_cfg,
                slurm_conf_path=slurm_conf,
                gres_conf_path=gres_conf,
                slurm_key_path=slurm_key,
                auto_attach_providers=("autodl",),
                auto_attach_max_retries=2,
                auto_attach_backoff_base_s=60.0,
                reconcile_interval_s=0.05,
                use_sudo=False,
                scheduler=_IdleTestScheduler(),
                cmd_runner=_runner,
                tcp_prober=lambda _h, _p, _t: True,
                port_prober=lambda _ip, _port: True,
                tunnel_starter=lambda argv: _FakeTunnelHandle(list(argv), pid=63000),
                cloud_instances_fetcher=lambda: ([], {"autodl": {"configured": False}}),
            )
            try:
                res = mgr.attach(
                    provider="autodl",
                    instance_id="race-1",
                    ssh_host="race.example.invalid",
                    ssh_port=22012,
                    gpu_name="RTX 4090",
                    gpu_count=1,
                )
                att_ms = int(res["attachment"]["attachedAtMs"])

                # 1. Stale fetch (`fetch_started_ms <= attachedAtMs`) MUST NOT auto-detach!
                r_stale = mgr.reconcile_once(
                    [],
                    provider_states={"autodl": {"configured": True}},
                    fetch_started_ms=att_ms - 500,
                )
                self.assertEqual(r_stale["detached"], [])
                self.assertEqual(len(mgr.list_attachments()), 1)

                # 2. Missing provider_states or unconfigured provider MUST NOT auto-detach missing instance!
                r_no_state = mgr.reconcile_once([], provider_states=None, fetch_started_ms=att_ms + 5000)
                self.assertEqual(r_no_state["detached"], [])
                r_unconf = mgr.reconcile_once([], provider_states={"autodl": {"configured": False}}, fetch_started_ms=att_ms + 5000)
                self.assertEqual(r_unconf["detached"], [])

                # 3. Transition to nonGpuMode=True auto-detaches attached instance!
                r_nongpu = mgr.reconcile_once(
                    [
                        {
                            "id": "race-1",
                            "provider": "autodl",
                            "status": "running",
                            "nonGpuMode": True,
                            "gpuCount": 1,
                        }
                    ],
                    provider_states={"autodl": {"configured": True}},
                    fetch_started_ms=att_ms + 5000,
                )
                self.assertEqual(len(r_nongpu["detached"]), 1)
                self.assertEqual(r_nongpu["detached"][0]["reason"], "reconcile_non_gpu")

                # 4. Auto-attach failure backoff + malformed instance parsing resilience
                bad_list = [
                    {
                        "id": "bad-auto",
                        "provider": "autodl",
                        "status": "running",
                        "gpuName": "RTX 4090",
                        "gpuCount": 1,
                        "ssh": {"host": "down.example.invalid", "port": 22013, "user": "root"},
                    },
                    {
                        "id": "malformed-inst",
                        "provider": "autodl",
                        "status": "running",
                        "gpuCount": "not-an-int",
                        "ssh": {"host": "m.example.invalid", "port": "badport"},
                    },
                ]
                r_fail1 = mgr.reconcile_once(bad_list, provider_states={"autodl": {"configured": True}})
                self.assertEqual(attach_attempts["bad-auto"], 1)
                self.assertTrue(any(e["instanceId"] == "malformed-inst" for e in r_fail1["errors"]))

                # Second immediate tick is suppressed by exponential backoff (zero attach storm!)
                r_fail2 = mgr.reconcile_once(bad_list, provider_states={"autodl": {"configured": True}})
                self.assertEqual(attach_attempts["bad-auto"], 1)
                self.assertEqual(r_fail2["attached"], [])

                # 5. Background reconciler start() + stop() completes cleanly without deadlock or closed-DB errors
                mgr.start()
                time.sleep(0.12)
                mgr.stop()
                self.assertEqual(mgr.list_attachments(), [])
            finally:
                mgr.stop()

    def test_cloud_module_disabled_hot_reload_get_ssh_fallback_validation_and_power_auto_detach(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            plugins_yaml = tmp_path / "plugins.yaml"
            slurm_conf = tmp_path / "slurm.conf"
            slurm_conf.write_text("ClusterName=rexp\n", encoding="utf-8")
            gres_conf = tmp_path / "gres.conf"
            gres_conf.write_text("", encoding="utf-8")
            ssh_cfg = tmp_path / "config.hub"
            slurm_key = tmp_path / "slurm.key"
            slurm_key.write_bytes(b"0123456789abcdef0123456789abcdef")

            # 1. Disabled cloud module MUST NOT start CloudSlurmManager reconciler
            plugins_yaml.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "plugins": {
                            "providers": {"static-ssh": {"enabled": False}, "slurm-nodes": {"enabled": False}, "mock": {"enabled": False}},
                            "modules": {
                                "cloud": {
                                    "enabled": False,
                                    "slurmCloud": {
                                        "enabled": True,
                                        "partition": "zone-cloud",
                                        "controllerHost": "hub-ctrl",
                                        "controllerIp": "198.51.100.10",
                                        "reconcileIntervalSeconds": 1,
                                    },
                                }
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            kernel_dis = create_hub_kernel(
                mock_mode=False,
                monitoring_mode="standby",
                sqlite_path=":memory:",
                plugins_config_path=plugins_yaml,
            )
            try:
                cloud_mod = kernel_dis.plugin_host.modules["cloud"]["plugin"]
                self.assertIsNone(cloud_mod._slurm_manager, "Disabled cloud module must NOT start CloudSlurmManager!")

                # 2. Hot-reloading plugins.yaml enables cloud + updates partition dynamically!
                plugins_yaml.write_text(
                    yaml.safe_dump(
                        {
                            "schemaVersion": 1,
                            "plugins": {
                                "providers": {"static-ssh": {"enabled": False}, "slurm-nodes": {"enabled": False}, "mock": {"enabled": False}},
                                "modules": {
                                    "cloud": {
                                        "enabled": True,
                                        "slurmCloud": {
                                            "enabled": True,
                                            "partition": "zone-cloud-hot",
                                            "controllerHost": "hub-ctrl",
                                            "controllerIp": "198.51.100.10",
                                            "reconcileIntervalSeconds": 0,
                                        },
                                    }
                                },
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                kernel_dis.plugin_host.reload_manifest()
                self.assertIsNotNone(cloud_mod._slurm_manager)
                self.assertEqual(cloud_mod._slurm_manager.partition, "zone-cloud-hot")
            finally:
                kernel_dis.stop()

            # 3. Live provider fallback to get_ssh_info(), non-running/nonGpuMode guard, and power_instance(off) auto-detach
            class _StubCloudProvider:
                id = "autodl"
                name = "Stub AutoDL"
                version = "0.1.0"
                description = "Stub provider"
                capabilities = {"listInstances": True, "power": True, "release": True, "nonGpu": True}

                def __init__(self) -> None:
                    self.power_actions: list[tuple[str, str]] = []
                    self.ssh_fallback_calls: list[str] = []

                def is_configured(self) -> bool:
                    return True

                def provider_status(self) -> dict:
                    return {"id": self.id, "configured": True}

                def list_instances(self) -> dict:
                    return {
                        "configured": True,
                        "instances": [
                            {
                                "id": "inst-need-ssh",
                                "provider": "autodl",
                                "status": "running",
                                "gpuName": "RTX 4090",
                                "gpuCount": 1,
                                "region": "westDC3",
                                # Deliberately omit `ssh` so slurm_attach_instance MUST fall back to get_ssh_info()!
                            },
                            {
                                "id": "inst-stopped",
                                "provider": "autodl",
                                "status": "shutdown",
                                "gpuName": "RTX 4090",
                                "gpuCount": 1,
                                "ssh": {"host": "stopped.example.invalid", "port": 22020, "user": "root"},
                            },
                            {
                                "id": "inst-nongpu",
                                "provider": "autodl",
                                "status": "running",
                                "nonGpuMode": True,
                                "gpuName": "RTX 4090",
                                "gpuCount": 1,
                                "ssh": {"host": "nongpu.example.invalid", "port": 22021, "user": "root"},
                            },
                        ],
                    }

                def get_ssh_info(self, instance_id: str) -> dict:
                    self.ssh_fallback_calls.append(instance_id)
                    if instance_id == "inst-need-ssh":
                        return {
                            "configured": True,
                            "ssh": {"host": "fallback.example.invalid", "port": 22099, "user": "root"},
                        }
                    raise KeyError(instance_id)

                def power_action(self, instance_id: str, action: str, *, tier=None) -> dict:
                    self.power_actions.append((instance_id, action))
                    return {"configured": True, "ok": True, "provider": "autodl", "instanceId": instance_id, "action": action}

                def start(self, ctx) -> None:
                    pass

                def stop(self) -> None:
                    pass

            def _ok_runner(argv, *, input_text=None, input_bytes=None, timeout_s=60.0):
                joined = " ".join(argv)
                if "test -x /usr/sbin/slurmd" in joined:
                    return CommandResult(0, stdout="INSTALLED\n")
                if "/usr/sbin/slurmd -C" in joined:
                    return CommandResult(
                        0,
                        stdout="NodeName=x CPUs=8 Sockets=1 CoresPerSocket=4 ThreadsPerCore=2 RealMemory=32000\n",
                    )
                return CommandResult(0, stdout="2222\n")

            hub_store = HubStore(tmp_path / "hub2")
            stub_prov = _StubCloudProvider()
            kernel = create_hub_kernel(
                mock_mode=False,
                monitoring_mode="standby",
                sqlite_path=":memory:",
                hub_store=hub_store,
                config_dict={
                    "plugins": {
                        "providers": {"static-ssh": {"enabled": False}, "slurm-nodes": {"enabled": False}, "mock": {"enabled": False}},
                    }
                },
            )
            mgr = CloudSlurmManager(
                enabled=True,
                db_path=tmp_path / "cloud_slurm_live.db",
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                port_range=(16818, 16825),
                ssh_config_path=ssh_cfg,
                slurm_conf_path=slurm_conf,
                gres_conf_path=gres_conf,
                slurm_key_path=slurm_key,
                reconcile_interval_s=0.0,
                use_sudo=False,
                hub_store=hub_store,
                registry=kernel.registry,
                telemetry_store=kernel.store,
                plugin_host=kernel.plugin_host,
                scheduler=_IdleTestScheduler(),
                cmd_runner=_ok_runner,
                tcp_prober=lambda _h, _p, _t: True,
                port_prober=lambda _ip, _port: True,
                tunnel_starter=lambda argv: _FakeTunnelHandle(list(argv), pid=64000),
            )
            try:
                cloud_mod = kernel.plugin_host.modules["cloud"]["plugin"]
                cloud_mod._explicit_slurm_manager = mgr
                cloud_mod._slurm_manager = mgr
                kernel.plugin_host.register_provider(stub_prov, enabled=True)
                admin = AuthContext(user_id="admin", name="Admin", role="admin", strategy="forward-auth")

                # Reject non-running instance unless allowNonRunning=true
                with self.assertRaises(RouteError) as cm_stop:
                    kernel.router.dispatch(
                        "POST",
                        "/api/plugins/cloud/autodl/instances/inst-stopped/slurm-attach",
                        body={},
                        user=admin,
                    )
                self.assertEqual(cm_stop.exception.status, 400)

                # Reject nonGpuMode instance unless allowNonGpu=true
                with self.assertRaises(RouteError) as cm_ng:
                    kernel.router.dispatch(
                        "POST",
                        "/api/plugins/cloud/autodl/instances/inst-nongpu/slurm-attach",
                        body={},
                        user=admin,
                    )
                self.assertEqual(cm_ng.exception.status, 400)

                # Fallback to prov.get_ssh_info() when list_instances() lacks ssh!
                _, att_res = kernel.router.dispatch(
                    "POST",
                    "/api/plugins/cloud/autodl/instances/inst-need-ssh/slurm-attach",
                    body={},
                    user=admin,
                )
                self.assertTrue(att_res["ok"])
                self.assertEqual(stub_prov.ssh_fallback_calls, ["inst-need-ssh"])
                self.assertEqual(att_res["attachment"]["sshHost"], "fallback.example.invalid")
                self.assertEqual(att_res["attachment"]["sshPort"], 22099)

                # power_instance(action="off") automatically detaches attached instance!
                _, pwr_res = kernel.router.dispatch(
                    "POST",
                    "/api/plugins/cloud/autodl/instances/inst-need-ssh/power",
                    body={"action": "off"},
                    user=admin,
                )
                self.assertTrue(pwr_res["ok"])
                self.assertTrue(pwr_res["slurmDetached"])
                self.assertEqual(mgr.list_attachments(), [])
                audits = hub_store.list_audit(limit=10)
                self.assertTrue(any(a["action"] == "cloud.slurm.detach" for a in audits))
            finally:
                mgr.stop()
                kernel.stop()
                hub_store.close()

            # 4. Mock mode validates sshKey & cleans up old node name on re-attach rename!
            kernel_mock = create_hub_kernel(mock_mode=True, monitoring_mode="standby", sqlite_path=":memory:")
            try:
                admin = AuthContext(user_id="admin", name="Admin", role="admin", strategy="forward-auth")
                with self.assertRaises(RouteError) as cm_bad_key:
                    kernel_mock.router.dispatch(
                        "POST",
                        "/api/plugins/cloud/autodl/instances/autodl-mock-4090d/slurm-attach",
                        body={"sshKey": "/tmp/bad key with space"},
                        user=admin,
                    )
                self.assertEqual(cm_bad_key.exception.status, 400)

                _, r1 = kernel_mock.router.dispatch(
                    "POST",
                    "/api/plugins/cloud/autodl/instances/autodl-mock-4090d/slurm-attach",
                    body={"nodeName": "cloud-mock-old"},
                    user=admin,
                )
                self.assertTrue(r1["ok"])
                self.assertIsNotNone(kernel_mock.store.get_node("cloud-mock-old"))

                _, r2 = kernel_mock.router.dispatch(
                    "POST",
                    "/api/plugins/cloud/autodl/instances/autodl-mock-4090d/slurm-attach",
                    body={"nodeName": "cloud-mock-new"},
                    user=admin,
                )
                self.assertTrue(r2["ok"])
                self.assertIsNone(kernel_mock.store.get_node("cloud-mock-old"))
                self.assertIsNotNone(kernel_mock.store.get_node("cloud-mock-new"))
            finally:
                kernel_mock.stop()

    def test_active_job_guard_409_cluster_name_alignment_and_adopt_zero_disruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            slurm_conf = tmp_path / "slurm.conf"
            slurm_conf.write_text(
                "ClusterName=rexp-lab\nNodeName=lan1 CPUs=16 State=UNKNOWN\nPartitionName=zone-a Nodes=lan1 Default=YES State=UP\n",
                encoding="utf-8",
            )
            gres_conf = tmp_path / "gres.conf"
            gres_conf.write_text("", encoding="utf-8")
            ssh_cfg = tmp_path / "config.hub"
            slurm_key = tmp_path / "slurm.key"
            slurm_key.write_bytes(b"0123456789abcdef0123456789abcdef")

            active_jobs_state = {
                "jobs": [
                    {
                        "jobId": "284",
                        "name": "prod-training",
                        "user": "alice",
                        "state": "running",
                        "nodeList": ["cloud-busy-1"],
                    }
                ]
            }

            class _StubScheduler:
                id = "slurm"

                def is_available(self) -> bool:
                    return True

                def list_jobs(self) -> list[dict]:
                    return list(active_jobs_state["jobs"])

                def list_nodes(self) -> list[dict]:
                    return []

            class _StubProvider:
                id = "autodl"
                name = "Stub AutoDL"
                version = "0.1.0"
                description = "Stub"
                capabilities = {"listInstances": True, "power": True, "release": True, "nonGpu": True}

                def __init__(self) -> None:
                    self.power_calls: list[tuple[str, str]] = []
                    self.raise_list_error = False

                def is_configured(self) -> bool:
                    return True

                def provider_status(self) -> dict:
                    return {"id": self.id, "configured": True}

                def list_instances(self) -> dict:
                    if self.raise_list_error:
                        raise RuntimeError("AutoDL upstream 503")
                    return {
                        "configured": True,
                        "instances": [
                            {
                                "id": "inst-busy-1",
                                "provider": "autodl",
                                "status": "running",
                                "gpuName": "RTX PRO 6000",
                                "gpuCount": 1,
                                "ssh": {"host": "busy.example.invalid", "port": 22084, "user": "root"},
                            }
                        ],
                    }

                def power_action(self, inst_id: str, action: str, *, tier=None) -> dict:
                    self.power_calls.append((inst_id, action))
                    return {"configured": True, "ok": True, "provider": "autodl", "instanceId": inst_id, "action": action}

                def start(self, ctx) -> None:
                    pass

                def stop(self) -> None:
                    pass

            commands: list[tuple[list[str], str | None]] = []

            def _runner(argv, *, input_text=None, input_bytes=None, timeout_s=60.0):
                av = list(argv)
                commands.append((av, input_text))
                joined = " ".join(av)
                if "test -x /usr/sbin/slurmd" in joined:
                    return CommandResult(0, stdout="INSTALLED\n")
                if "/usr/sbin/slurmd -C" in joined:
                    return CommandResult(
                        0,
                        stdout="NodeName=x CPUs=16 Sockets=1 CoresPerSocket=8 ThreadsPerCore=2 RealMemory=64000\n",
                    )
                return CommandResult(0, stdout="7777\n")

            hub_store = HubStore(tmp_path / "hub")
            kernel = create_hub_kernel(
                mock_mode=False,
                monitoring_mode="standby",
                sqlite_path=":memory:",
                hub_store=hub_store,
                config_dict={"plugins": {"providers": {"static-ssh": {"enabled": False}, "slurm-nodes": {"enabled": False}, "mock": {"enabled": False}}}},
            )
            stub_sched = _StubScheduler()
            stub_prov = _StubProvider()
            kernel.plugin_host.register_scheduler(stub_sched, enabled=True)
            kernel.plugin_host._refresh_schedulers()
            kernel.plugin_host.register_provider(stub_prov, enabled=True)

            # 1. Explicit conflicting clusterName MUST fail closed!
            mgr_bad_cluster = CloudSlurmManager(
                enabled=True,
                db_path=tmp_path / "bad_cluster.db",
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                ssh_config_path=ssh_cfg,
                slurm_conf_path=slurm_conf,
                gres_conf_path=gres_conf,
                slurm_key_path=slurm_key,
                cluster_name="wrong-cluster",
                reconcile_interval_s=0.0,
                use_sudo=False,
                scheduler=stub_sched,
                cmd_runner=_runner,
                tcp_prober=lambda _h, _p, _t: True,
                port_prober=lambda _ip, _port: True,
                tunnel_starter=lambda argv: _FakeTunnelHandle(list(argv), pid=65001),
            )
            try:
                with self.assertRaises(RuntimeError) as cm_cl:
                    mgr_bad_cluster.attach(
                        provider="autodl",
                        instance_id="inst-mismatch",
                        node_name="cloud-mismatch-1",
                        ssh_host="m.example.invalid",
                        ssh_port=22001,
                        gpu_name="RTX 4090",
                        gpu_count=1,
                    )
                self.assertIn("conflicts with Hub slurm.conf ClusterName='rexp-lab'", str(cm_cl.exception))
            finally:
                mgr_bad_cluster.stop()

            # 2. Default clusterName="rexp" auto-inherits real Hub ClusterName="rexp-lab"!
            tunnels: list[_FakeTunnelHandle] = []
            mgr = CloudSlurmManager(
                enabled=True,
                db_path=tmp_path / "live_guard.db",
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                ssh_config_path=ssh_cfg,
                ssh_key="/tmp/hub_default_key",
                jump_host="alice@bastion-edge:2222",
                slurm_conf_path=slurm_conf,
                gres_conf_path=gres_conf,
                slurm_key_path=slurm_key,
                cluster_name="rexp",
                reconcile_interval_s=0.0,
                use_sudo=False,
                hub_store=hub_store,
                registry=kernel.registry,
                telemetry_store=kernel.store,
                plugin_host=kernel.plugin_host,
                scheduler=stub_sched,
                cmd_runner=_runner,
                tcp_prober=lambda _h, _p, _t: False,
                port_prober=lambda _ip, _port: True,
                tunnel_starter=lambda argv: (tunnels.append(_FakeTunnelHandle(list(argv), pid=65100 + len(tunnels))) or tunnels[-1]),
            )
            try:
                cloud_mod = kernel.plugin_host.modules["cloud"]["plugin"]
                cloud_mod._explicit_slurm_manager = mgr
                cloud_mod._slurm_manager = mgr
                admin = AuthContext(user_id="admin", name="Admin", role="admin", strategy="forward-auth")

                # Temporarily clear active jobs to perform initial attach (testing blank sshKey/jumpHost normalization too!)
                saved_jobs = list(active_jobs_state["jobs"])
                active_jobs_state["jobs"] = []
                _, att = kernel.router.dispatch(
                    "POST",
                    "/api/plugins/cloud/autodl/instances/inst-busy-1/slurm-attach",
                    body={"nodeName": "cloud-busy-1", "sshKey": "   ", "jumpHost": ""},
                    user=admin,
                )
                self.assertTrue(att["ok"])
                self.assertEqual(att["clusterName"], "rexp-lab")
                # Blank sshKey/jumpHost normalized to None -> Hub defaults preserved!
                self.assertEqual(att["attachment"]["jumpHost"], "alice@bastion-edge:2222")
                ssh_txt = ssh_cfg.read_text(encoding="utf-8")
                self.assertIn('IdentityFile "/tmp/hub_default_key"', ssh_txt)
                self.assertIn("Host bastion-edge\n    Include ~/.ssh/config", ssh_txt)
                # Verify rendered container slurm.conf inside bootstrap script inherited ClusterName=rexp-lab
                boot_stdin = [inp for av, inp in commands if av[-2:] == ["sh", "-s"]][-1]
                m_slurm = re.search(r"printf '%s' '?([A-Za-z0-9+/=]+)'? \| base64 -d > /etc/slurm/slurm\.conf", boot_stdin)
                self.assertIsNotNone(m_slurm)
                decoded_container_slurm = base64.b64decode(m_slurm.group(1)).decode("utf-8")
                self.assertIn("ClusterName=rexp-lab", decoded_container_slurm)

                # 3. Restore active running job #284 on cloud-busy-1 -> detach, re-attach, and power(off) MUST return HTTP 409!
                active_jobs_state["jobs"] = saved_jobs
                with self.assertRaises(RouteError) as cm_det409:
                    kernel.router.dispatch(
                        "POST",
                        "/api/plugins/cloud/autodl/instances/inst-busy-1/slurm-detach",
                        body={"confirm": True},
                        user=admin,
                    )
                self.assertEqual(cm_det409.exception.status, 409)
                self.assertEqual(cm_det409.exception.code, "NODE_HAS_ACTIVE_JOBS")
                self.assertEqual(cm_det409.exception.details["activeJobs"][0]["jobId"], "284")
                self.assertFalse(tunnels[0].stopped, "Tunnel must NOT be killed when active jobs block detach")

                with self.assertRaises(RouteError) as cm_reatt409:
                    kernel.router.dispatch(
                        "POST",
                        "/api/plugins/cloud/autodl/instances/inst-busy-1/slurm-attach",
                        body={"nodeName": "cloud-busy-1"},
                        user=admin,
                    )
                self.assertEqual(cm_reatt409.exception.status, 409)
                self.assertEqual(cm_reatt409.exception.code, "NODE_HAS_ACTIVE_JOBS")

                with self.assertRaises(RouteError) as cm_pwr409:
                    kernel.router.dispatch(
                        "POST",
                        "/api/plugins/cloud/autodl/instances/inst-busy-1/power",
                        body={"action": "off"},
                        user=admin,
                    )
                self.assertEqual(cm_pwr409.exception.status, 409)
                self.assertEqual(cm_pwr409.exception.code, "NODE_HAS_ACTIVE_JOBS")
                self.assertEqual(stub_prov.power_calls, [], "power_action must NOT fire while active Slurm jobs run!")

                # 4. Fail-closed when provider.list_instances() errors and no override is set -> HTTP 502!
                stub_prov.raise_list_error = True
                try:
                    with self.assertRaises(RouteError) as cm_list502:
                        kernel.router.dispatch(
                            "POST",
                            "/api/plugins/cloud/autodl/instances/inst-new-err/slurm-attach",
                            body={"host": "manual.example.invalid", "port": 22002},
                            user=admin,
                        )
                    self.assertEqual(cm_list502.exception.status, 502)
                finally:
                    stub_prov.raise_list_error = False

                # 5. Force detach succeeds (200) and invokes _teardown_remote_slurmd BEFORE deleting SSH config!
                commands.clear()
                _, det_ok = kernel.router.dispatch(
                    "POST",
                    "/api/plugins/cloud/autodl/instances/inst-busy-1/slurm-detach",
                    body={"confirm": True, "force": True},
                    user=admin,
                )
                self.assertTrue(det_ok["ok"])
                self.assertTrue(det_ok["cleaned"]["remoteCleaned"])
                self.assertTrue(any("pkill -x slurmd" in " ".join(av) and "/etc/slurm/slurm.key" in " ".join(av) for av, _ in commands))

                # 6. Zero-disruption adopt() via HTTP route registers live node WITHOUT touching slurmd or tunnels!
                commands.clear()
                tunnels_before_adopt = len(tunnels)
                _, adopt_res = kernel.router.dispatch(
                    "POST",
                    "/api/plugins/cloud/autodl/instances/inst-prod-284/slurm-adopt",
                    body={
                        "nodeName": "autodl-pro6000-1",
                        "partition": "zone-cloud",
                        "localPort": 16822,
                        "gpuType": "rtx_pro_6000",
                        "gpuCount": 1,
                        "tunnelPid": 42424,
                        "externalTunnel": True,
                    },
                    user=admin,
                )
                self.assertTrue(adopt_res["ok"])
                self.assertTrue(adopt_res["adopted"])
                self.assertTrue(adopt_res["attachment"]["externalTunnel"])
                self.assertEqual(adopt_res["attachment"]["nodeName"], "autodl-pro6000-1")
                self.assertEqual(commands, [], "adopt() must NEVER execute remote commands or pkill slurmd!")
                self.assertEqual(len(tunnels), tunnels_before_adopt, "adopt() must NEVER spawn or kill tunnels!")
                self.assertIsNotNone(kernel.store.get_node("autodl-pro6000-1"))

                # recover_tunnels() preserves externalTunnel=True without spawning a duplicate tunnel!
                rec_list = mgr.recover_tunnels()
                self.assertEqual(len(tunnels), tunnels_before_adopt)
                self.assertTrue(any(r["nodeName"] == "autodl-pro6000-1" and r.get("externalTunnel") for r in rec_list))
            finally:
                mgr.stop()
                kernel.stop()
                hub_store.close()

    def test_reattach_preflight_preservation_cutover_zero_ghost_and_uid_conflict_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            slurm_conf = tmp_path / "slurm.conf"
            slurm_conf.write_text("ClusterName=rexp\n", encoding="utf-8")
            gres_conf = tmp_path / "gres.conf"
            gres_conf.write_text("", encoding="utf-8")
            ssh_cfg = tmp_path / "config.hub"
            slurm_key = tmp_path / "slurm.key"
            slurm_key.write_bytes(b"0123456789abcdef0123456789abcdef")

            mode_ctrl = {"fail_topo": False, "fail_tunnel": False}
            remote_teardowns: list[str] = []
            tunnels: list[_FakeTunnelHandle] = []

            def _runner(argv, *, input_text=None, input_bytes=None, timeout_s=60.0):
                joined = " ".join(argv)
                if "pkill -x slurmd" in joined and "/etc/slurm/slurm.key" in joined:
                    remote_teardowns.append(joined)
                    return CommandResult(0, stdout="")
                if "test -x /usr/sbin/slurmd" in joined:
                    return CommandResult(0, stdout="INSTALLED\n")
                if "/usr/sbin/slurmd -C" in joined:
                    if mode_ctrl["fail_topo"]:
                        return CommandResult(255, stderr="ssh unreachable during preflight")
                    return CommandResult(
                        0,
                        stdout="NodeName=x CPUs=8 Sockets=1 CoresPerSocket=4 ThreadsPerCore=2 RealMemory=32000\n",
                    )
                return CommandResult(0, stdout="8888\n")

            def _starter(argv):
                if mode_ctrl["fail_tunnel"]:
                    h = _FakeTunnelHandle(list(argv), pid=0)
                    h.start_error = "bind failed on tunnel port"
                    return h
                h = _FakeTunnelHandle(list(argv), pid=66000 + len(tunnels))
                tunnels.append(h)
                return h

            mgr = CloudSlurmManager(
                enabled=True,
                db_path=tmp_path / "reattach.db",
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                port_range=(16818, 16825),
                ssh_config_path=ssh_cfg,
                slurm_conf_path=slurm_conf,
                gres_conf_path=gres_conf,
                slurm_key_path=slurm_key,
                reconcile_interval_s=0.0,
                use_sudo=False,
                scheduler=_IdleTestScheduler(),
                cmd_runner=_runner,
                tcp_prober=lambda _h, _p, _t: True,
                port_prober=lambda _ip, _port: True,
                tunnel_starter=_starter,
            )
            try:
                # 1. Initial healthy attach
                r0 = mgr.attach(
                    provider="autodl",
                    instance_id="inst-re",
                    node_name="cloud-same-1",
                    ssh_host="orig.example.invalid",
                    ssh_port=22001,
                    gpu_name="RTX 4090",
                    gpu_count=1,
                )
                self.assertTrue(r0["ok"])
                orig_ssh_snapshot = ssh_cfg.read_text(encoding="utf-8")

                # 2. Re-attach fails in Phase A pre-flight (`slurmd -C` fails) -> old tunnel & slurm.conf & ssh_cfg STAY INTACT!
                mode_ctrl["fail_topo"] = True
                with self.assertRaises(RuntimeError):
                    mgr.attach(
                        provider="autodl",
                        instance_id="inst-re",
                        node_name="cloud-same-1",
                        ssh_host="new-unreachable.example.invalid",
                        ssh_port=22002,
                        gpu_name="RTX 4090",
                        gpu_count=1,
                    )
                self.assertFalse(tunnels[0].stopped, "Phase A pre-flight failure must NOT kill existing live tunnel!")
                self.assertEqual(mgr.get_attachment("autodl", "inst-re")["status"], "attached")
                self.assertEqual(ssh_cfg.read_text(encoding="utf-8"), orig_ssh_snapshot)
                self.assertIn("NodeName=cloud-same-1", slurm_conf.read_text(encoding="utf-8"))

                # 3. Re-attach passes Phase A, enters Phase B cutover, then fails at Step 4 (tunnel start) ->
                #    remote_slurmd teardown runs AND zero ghost node remains in slurm.conf/gres.conf/ssh_cfg!
                mode_ctrl["fail_topo"] = False
                mode_ctrl["fail_tunnel"] = True
                with self.assertRaises(RuntimeError):
                    mgr.attach(
                        provider="autodl",
                        instance_id="inst-re",
                        node_name="cloud-same-1",
                        ssh_host="orig.example.invalid",
                        ssh_port=22001,
                        gpu_name="RTX 4090",
                        gpu_count=1,
                    )
                self.assertTrue(tunnels[0].stopped)
                self.assertEqual(mgr.get_attachment("autodl", "inst-re")["status"], "error")
                self.assertNotIn("cloud-same-1", slurm_conf.read_text(encoding="utf-8"), "Zero ghost node allowed on error!")
                self.assertNotIn("cloud-same-1", gres_conf.read_text(encoding="utf-8"))
                self.assertNotIn("cloud-same-1", ssh_cfg.read_text(encoding="utf-8"))
                self.assertEqual(len(remote_teardowns), 1, "Rollback must purge remote slurmd & slurm.key after Step 3!")

                # 4. Circular ~/.ssh/config Include detection
                user_ssh_cfg = tmp_path / "user_ssh_config"
                user_ssh_cfg.write_text(f"Include {ssh_cfg.name}\n", encoding="utf-8")
                mgr._user_ssh_config_path = user_ssh_cfg
                self.assertFalse(mgr._should_include_user_ssh_config())
                user_ssh_cfg.write_text("Host bastion\n    HostName 198.51.100.9\n", encoding="utf-8")
                self.assertTrue(mgr._should_include_user_ssh_config())

                # 5. Strict syncUsers UID conflict detection in render_remote_bootstrap_script (no `-o`, no `|| true`)
                topo = parse_slurmd_c_topology("CPUs=8 Sockets=1 CoresPerSocket=4 ThreadsPerCore=2 RealMemory=32000")
                boot = render_remote_bootstrap_script(
                    node_name="cloud-uid-chk",
                    container_cgroup_conf=render_container_cgroup_conf(),
                    container_slurm_conf=render_container_slurm_conf(
                        node_name="cloud-uid-chk",
                        controller_host="hub-ctrl",
                        topology=topo,
                    ),
                    container_gres_conf=render_container_gres_conf("cloud-uid-chk", "", 0),
                    sync_users=[("alice", 2101)],
                )
                self.assertNotIn("useradd -m -o", boot)
                self.assertNotIn("useradd -m -u 2101 -s /bin/bash alice ||", boot)
                self.assertIn("UID conflict for user alice", boot)
                sh_bin = shutil.which("sh")
                if sh_bin:
                    # Simulate existing user `alice` with UID 9999 vs expected 2101 in real POSIX sh!
                    uid_idx = boot.index("if id -u alice ")
                    end_idx = boot.index("pkill -x slurmd")
                    uid_snippet = (
                        "set -eu\n"
                        "id() { echo 9999; return 0; }\n"
                        + boot[uid_idx:end_idx]
                    )
                    r_uid = subprocess.run([sh_bin, "-s"], input=uid_snippet, capture_output=True, text=True, timeout=10)
                    self.assertNotEqual(r_uid.returncode, 0)
                    self.assertIn("UID conflict for user alice", r_uid.stderr)
            finally:
                mgr.stop()

    def test_concurrent_reload_manifest_attach_reconcile_barrier_and_restart_telemetry_ssot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_file = tmp_path / "cloud_ssot.db"
            slurm_conf = tmp_path / "slurm.conf"
            slurm_conf.write_text("ClusterName=rexp\n", encoding="utf-8")
            gres_conf = tmp_path / "gres.conf"
            gres_conf.write_text("", encoding="utf-8")
            ssh_cfg = tmp_path / "config.hub"
            slurm_key = tmp_path / "slurm.key"
            slurm_key.write_bytes(b"0123456789abcdef0123456789abcdef")
            plugins_yaml = tmp_path / "plugins.yaml"
            plugins_yaml.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "plugins": {
                            "providers": {"static-ssh": {"enabled": True, "hosts": []}, "slurm-nodes": {"enabled": False}, "mock": {"enabled": False}},
                            "modules": {
                                "cloud": {
                                    "enabled": True,
                                    "slurmCloud": {
                                        "enabled": True,
                                        "sqlitePath": str(db_file),
                                        "partition": "zone-cloud",
                                        "controllerHost": "hub-ctrl",
                                        "controllerIp": "198.51.100.10",
                                        "sshConfigPath": str(ssh_cfg),
                                        "slurmConfPath": str(slurm_conf),
                                        "gresConfPath": str(gres_conf),
                                        "slurmKeyPath": str(slurm_key),
                                        "reconcileIntervalSeconds": 0,
                                        "useSudo": False,
                                    },
                                }
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            def _runner(argv, *, input_text=None, input_bytes=None, timeout_s=60.0):
                joined = " ".join(argv)
                if "test -x /usr/sbin/slurmd" in joined:
                    return CommandResult(0, stdout="INSTALLED\n")
                if "/usr/sbin/slurmd -C" in joined:
                    return CommandResult(
                        0,
                        stdout="NodeName=x CPUs=8 Sockets=1 CoresPerSocket=4 ThreadsPerCore=2 RealMemory=32000\n",
                    )
                return CommandResult(0, stdout="3333\n")

            # 1. Attach with default hubConfigPath="" -> verify telemetry survives Hub restart & reload_manifest!
            kernel1 = create_hub_kernel(
                mock_mode=False,
                monitoring_mode="standby",
                sqlite_path=":memory:",
                plugins_config_path=plugins_yaml,
            )
            mgr1 = CloudSlurmManager(
                enabled=True,
                db_path=db_file,
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                port_range=(16818, 16830),
                ssh_config_path=ssh_cfg,
                slurm_conf_path=slurm_conf,
                gres_conf_path=gres_conf,
                slurm_key_path=slurm_key,
                hub_config_path="",  # Explicitly default empty!
                auto_attach_providers=("autodl",),
                reconcile_interval_s=0.0,
                use_sudo=False,
                registry=kernel1.registry,
                telemetry_store=kernel1.store,
                plugin_host=kernel1.plugin_host,
                scheduler=_IdleTestScheduler(),
                cmd_runner=_runner,
                tcp_prober=lambda _h, _p, _t: True,
                port_prober=lambda _ip, _port: True,
                tunnel_starter=lambda argv: _FakeTunnelHandle(list(argv), pid=67001),
            )
            try:
                cloud_mod = kernel1.plugin_host.modules["cloud"]["plugin"]
                old_auto_mgr = cloud_mod._slurm_manager
                if old_auto_mgr is not None and old_auto_mgr is not mgr1:
                    old_auto_mgr.stop()
                cloud_mod._explicit_slurm_manager = mgr1
                cloud_mod._slurm_manager = mgr1

                r_init = mgr1.attach(
                    provider="autodl",
                    instance_id="inst-ssot",
                    node_name="cloud-ssot-custom",
                    ssh_host="ssot.example.invalid",
                    ssh_port=22031,
                    gpu_name="RTX 4090",
                    gpu_count=1,
                )
                self.assertTrue(r_init["ok"])
                node_snap1 = kernel1.store.get_node("cloud-ssot-custom")
                self.assertIsNotNone(node_snap1)
                self.assertEqual(node_snap1["ssh"]["alias"], "cloud-ssot-custom")
                self.assertEqual(node_snap1["ssh"]["configFile"], str(ssh_cfg))

                # 2. Barrier concurrency test: reload_manifest + attach(skip_if_active=True) + reconcile_once
                #    Must finish cleanly without AB-BA deadlock, without overwriting custom node, and without stale detach!
                barrier = threading.Barrier(3)
                thread_errors: list[Exception] = []
                stale_fetch_ms = int(r_init["attachment"]["attachedAtMs"]) - 50

                def _w_reload() -> None:
                    try:
                        barrier.wait(timeout=5.0)
                        kernel1.plugin_host.reload_manifest()
                    except Exception as exc:
                        thread_errors.append(exc)

                def _w_reconcile() -> None:
                    try:
                        barrier.wait(timeout=5.0)
                        # Attempt both stale detach & auto-attach of same already-active instance
                        mgr1.reconcile_once(
                            [],
                            provider_states={"autodl": {"configured": True}},
                            fetch_started_ms=stale_fetch_ms,
                        )
                        res_skip = mgr1.attach(
                            provider="autodl",
                            instance_id="inst-ssot",
                            node_name="cloud-auto-should-skip",
                            ssh_host="ssot.example.invalid",
                            ssh_port=22031,
                            gpu_name="RTX 4090",
                            gpu_count=1,
                            skip_if_active=True,
                        )
                        assert res_skip.get("skipped") is True
                    except Exception as exc:
                        thread_errors.append(exc)

                def _w_atomic_detach_skip() -> None:
                    try:
                        barrier.wait(timeout=5.0)
                        res_d = mgr1.detach(
                            "autodl",
                            "inst-ssot",
                            reason="reconcile_missing",
                            force=True,
                            expected_max_attached_at_ms=stale_fetch_ms,
                        )
                        assert res_d.get("skipped") is True
                    except Exception as exc:
                        thread_errors.append(exc)

                threads = [
                    threading.Thread(target=_w_reload),
                    threading.Thread(target=_w_reconcile),
                    threading.Thread(target=_w_atomic_detach_skip),
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10.0)
                    self.assertFalse(t.is_alive(), "Concurrent reload_manifest + attach + reconcile deadlocked!")
                self.assertEqual(thread_errors, [])
                # Custom attachment survived untouched!
                self.assertEqual(mgr1.get_attachment("autodl", "inst-ssot")["nodeName"], "cloud-ssot-custom")
                self.assertIsNotNone(kernel1.store.get_node("cloud-ssot-custom"))

                # 3. Verify CloudModulePlugin subscribes ONLY to manifest:reloaded (never plugin:status)
                #    and cleanly unsubscribes on stop()!
                plugin_status_before = list(kernel1.event_bus._listeners.get("plugin:status", []))
                self.assertEqual(len(kernel1.event_bus._listeners.get("manifest:reloaded", [])), 1)
                cloud_mod.stop()
                self.assertEqual(len(kernel1.event_bus._listeners.get("manifest:reloaded", [])), 0)
                self.assertEqual(
                    list(kernel1.event_bus._listeners.get("plugin:status", [])),
                    plugin_status_before,
                )
            finally:
                mgr1.stop()
                kernel1.stop()

            # 4. Simulate fresh Hub restart with hubConfigPath="" -> recover_tunnels() rebuilds full telemetry from SQLite!
            plugins_yaml_k2 = tmp_path / "plugins_k2.yaml"
            plugins_yaml_k2.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "plugins": {
                            "providers": {"static-ssh": {"enabled": True, "hosts": []}, "slurm-nodes": {"enabled": False}, "mock": {"enabled": False}},
                            "modules": {
                                "cloud": {
                                    "enabled": True,
                                    "slurmCloud": {"enabled": False},
                                }
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            kernel2 = create_hub_kernel(
                mock_mode=False,
                monitoring_mode="standby",
                sqlite_path=":memory:",
                plugins_config_path=plugins_yaml_k2,
            )
            mgr2 = CloudSlurmManager(
                enabled=True,
                db_path=db_file,
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                port_range=(16818, 16830),
                ssh_config_path=ssh_cfg,
                slurm_conf_path=slurm_conf,
                gres_conf_path=gres_conf,
                slurm_key_path=slurm_key,
                hub_config_path="",
                reconcile_interval_s=0.0,
                use_sudo=False,
                registry=kernel2.registry,
                telemetry_store=kernel2.store,
                plugin_host=kernel2.plugin_host,
                scheduler=_IdleTestScheduler(),
                cmd_runner=_runner,
                tcp_prober=lambda _h, _p, _t: True,
                port_prober=lambda _ip, _port: True,
                tunnel_starter=lambda argv: _FakeTunnelHandle(list(argv), pid=67002),
            )
            try:
                self.assertIsNone(kernel2.store.get_node("cloud-ssot-custom"))
                mgr2.start()
                restored_node = kernel2.store.get_node("cloud-ssot-custom")
                self.assertIsNotNone(restored_node, "Restart with hubConfigPath='' must rebuild telemetry from cloud_slurm.db!")
                self.assertEqual(restored_node["ssh"]["alias"], "cloud-ssot-custom")
                self.assertEqual(restored_node["ssh"]["configFile"], str(ssh_cfg))
                # Survives reload_manifest() too!
                kernel2.plugin_host.reload_manifest()
                self.assertIsNotNone(kernel2.store.get_node("cloud-ssot-custom"))
            finally:
                mgr2.stop()
                kernel2.stop()

    def test_tunnel_timeout_fail_closed_reconnect_pid_persistence_and_verified_reuse(self) -> None:
        # 1. Hanging ready_prober triggers startup wait fail-closed & terminates child (zero orphan!)
        def _hanging_prober(_h: str, _p: int, _t: float) -> bool:
            time.sleep(3.5)
            return False

        h_hang = SshTunnelHandle(
            [sys.executable, "-c", "import time; time.sleep(20)"],
            ready_host="127.0.0.1",
            ready_port=1,
            ready_timeout_s=0.1,
            ready_prober=_hanging_prober,
        )
        try:
            self.assertFalse(h_hang.is_ready)
            self.assertIsNotNone(h_hang.start_error)
            self.assertFalse(h_hang.is_alive)
        finally:
            h_hang.stop()

        # 2. Automatic reconnect fires on_pid_change with NEW PID & stop() leaves zero orphan process
        seen_pids: list[int | None] = []
        reconnect_event = threading.Event()

        def _on_pid(pid: int | None) -> None:
            seen_pids.append(pid)
            if pid is not None:
                reconnect_event.set()

        # Child stays alive 0.6s (strictly past the 0.35s initial settle), exits, and handle respawns with a fresh PID!
        h_reconn = SshTunnelHandle(
            [sys.executable, "-c", "import time; time.sleep(0.6)"],
            reconnect_delay_s=0.05,
            ready_timeout_s=1.0,
            on_pid_change=_on_pid,
        )
        first_pid = h_reconn.pid
        try:
            self.assertTrue(h_reconn.is_ready)
            self.assertIsNotNone(first_pid)
            self.assertTrue(reconnect_event.wait(timeout=4.0), "Expected on_pid_change on automatic reconnect")
            new_pid = seen_pids[0]
            self.assertIsNotNone(new_pid)
            self.assertNotEqual(new_pid, first_pid)
        finally:
            h_reconn.stop()
        if seen_pids and seen_pids[-1]:
            # Give OS brief moment to reap terminated child and verify zero orphan
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and _pid_is_alive(int(seen_pids[-1])):
                time.sleep(0.05)
            self.assertFalse(_pid_is_alive(int(seen_pids[-1])), "Reconnected tunnel child must be reaped on stop()!")

        # 3. recover_tunnels() recognizes already-live verified tunnel on listening TCP port without stealing port!
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_file = tmp_path / "reuse.db"
            proc_root = tmp_path / "fake_proc"
            proc_root.mkdir()
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1", 0))
                listen_port = int(probe.getsockname()[1])

            listener_code = (
                "import socket, time\n"
                "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
                "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
                f"s.bind(('127.0.0.1', {listen_port}))\n"
                "s.listen(4)\n"
                "time.sleep(20)\n"
            )
            live_proc = subprocess.Popen([sys.executable, "-c", listener_code])
            try:
                # Wait until listener port is actually accepting TCP connections
                dl = time.monotonic() + 5.0
                while time.monotonic() < dl:
                    try:
                        with socket.create_connection(("127.0.0.1", listen_port), timeout=0.2):
                            break
                    except OSError:
                        time.sleep(0.05)

                pdir = proc_root / str(live_proc.pid)
                pdir.mkdir(parents=True)
                (pdir / "cmdline").write_bytes(b"/usr/bin/ssh\x00-N\x00cloud-autodl-live\x00")

                spawned: list[list[str]] = []
                mgr = CloudSlurmManager(
                    enabled=True,
                    db_path=db_file,
                    controller_host="hub-ctrl",
                    controller_ip="127.0.0.1",
                    port_range=(16818, 16899),
                    ssh_config_path=tmp_path / "config.hub",
                    slurm_conf_path=tmp_path / "slurm.conf",
                    gres_conf_path=tmp_path / "gres.conf",
                    slurm_key_path="",
                    reconcile_interval_s=0.0,
                    use_sudo=False,
                    proc_root=proc_root,
                    tunnel_starter=lambda argv: (spawned.append(list(argv)) or _FakeTunnelHandle(list(argv), pid=68001)),
                )
                try:
                    mgr._save_attachment_row(
                        provider="autodl",
                        instance_id="live-1",
                        node_name="cloud-autodl-live",
                        partition="zone-cloud",
                        local_port=listen_port,
                        ssh_host="live.example.invalid",
                        ssh_port=22050,
                        ssh_user="root",
                        jump_host="",
                        gpu_type="rtx_pro_6000",
                        gpu_count=1,
                        status="attached",
                        tunnel_pid=live_proc.pid,
                        attached_at_ms=int(time.time() * 1000),
                        last_error="",
                        created_by="admin",
                        external_tunnel=False,
                    )
                    rec = mgr.recover_tunnels()
                    self.assertEqual(len(rec), 1)
                    self.assertTrue(rec[0].get("reusedExistingTunnel"))
                    self.assertEqual(spawned, [], "Must NOT steal port or respawn when verified live tunnel is listening!")
                    self.assertIsNone(live_proc.poll(), "Existing live verified tunnel must NOT be killed!")
                finally:
                    mgr.stop()
            finally:
                live_proc.terminate()
                live_proc.wait(timeout=3.0)

    def test_non_zero_and_non_contiguous_container_nvidia_devices_discovered_into_gres_conf(self) -> None:
        from rexp.hub.slurm_cloud import (
            _GPU_DEV_MARKER,
            parse_remote_gpu_devices,
            render_container_gres_conf,
            render_container_slurm_conf,
            upsert_gres_conf_node,
        )

        # 1. Pure parser + multi-GPU non-contiguous container devices (e.g. AutoDL host GPU 3 or 2+5)
        raw_out = (
            "NodeName=autodl-container-xyz CPUs=128 Boards=1 SocketsPerBoard=2 CoresPerSocket=32 "
            f"ThreadsPerCore=2 RealMemory=949167\n{_GPU_DEV_MARKER}\n/dev/nvidia5\n/dev/nvidiactl\n/dev/nvidia2\n"
        )
        devs = parse_remote_gpu_devices(raw_out)
        self.assertEqual(devs, ["/dev/nvidia2", "/dev/nvidia5"])

        gres_single = render_container_gres_conf("cloud-autodl-gpu3", "rtx4090", 1, device_files=["/dev/nvidia3"])
        self.assertEqual(gres_single, "NodeName=cloud-autodl-gpu3 Name=gpu Type=rtx4090 File=/dev/nvidia3\n")
        self.assertNotIn("/dev/nvidia0", gres_single)

        gres_multi = render_container_gres_conf("cloud-autodl-gpu25", "rtx4090", 2, device_files=devs)
        self.assertEqual(
            gres_multi,
            "NodeName=cloud-autodl-gpu25 Name=gpu Type=rtx4090 File=/dev/nvidia2\n"
            "NodeName=cloud-autodl-gpu25 Name=gpu Type=rtx4090 File=/dev/nvidia5\n",
        )
        hub_gres = upsert_gres_conf_node("", node_name="cloud-autodl-gpu3", gpu_type="rtx4090", gpu_count=1, device_files=["/dev/nvidia3"])
        self.assertIn("File=/dev/nvidia3", hub_gres)

        # 2. Container slurm.conf includes SlurmdLogFile=/var/log/slurmd.log
        sconf = render_container_slurm_conf(
            node_name="cloud-autodl-gpu3",
            controller_host="hub-ctrl",
            topology={"cpus": 128, "sockets": 2, "cores_per_socket": 32, "threads_per_core": 2, "real_memory": 873233},
            gpu_type="rtx4090",
            gpu_count=1,
        )
        self.assertIn("SlurmdLogFile=/var/log/slurmd.log", sconf)

        # 3. Full attach() with remote container exposing ONLY /dev/nvidia3 writes /dev/nvidia3 into BOTH Hub & container gres.conf
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            slurm_conf = tmp_path / "slurm.conf"
            gres_conf = tmp_path / "gres.conf"
            ssh_cfg = tmp_path / "config.hub"
            slurm_key = tmp_path / "slurm.key"
            slurm_conf.write_text("ClusterName=rexp-lab\n", encoding="utf-8")
            gres_conf.write_text("", encoding="utf-8")
            ssh_cfg.write_text("", encoding="utf-8")
            slurm_key.write_bytes(b"real-slurm-key-bytes")

            captured_boot: list[str] = []

            def _runner(argv, *, input_text=None, timeout_s=30.0):
                cmd = " ".join(argv)
                if "test -x /usr/sbin/slurmd" in cmd:
                    return CommandResult(returncode=0, stdout="INSTALLED\n", stderr="")
                if "/usr/sbin/slurmd -C" in cmd:
                    return CommandResult(
                        returncode=0,
                        stdout=f"NodeName=autodl-c CPUs=128 Boards=1 SocketsPerBoard=2 CoresPerSocket=32 ThreadsPerCore=2 RealMemory=949167\n{_GPU_DEV_MARKER}\n/dev/nvidia3\n",
                        stderr="",
                    )
                if argv[-2:] == ["sh", "-s"]:
                    captured_boot.append(str(input_text or ""))
                    return CommandResult(returncode=0, stdout="12345\n", stderr="")
                return CommandResult(returncode=0, stdout="", stderr="")

            mgr = CloudSlurmManager(
                enabled=True,
                db_path=tmp_path / "cloud.db",
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                ssh_config_path=ssh_cfg,
                slurm_conf_path=slurm_conf,
                gres_conf_path=gres_conf,
                slurm_key_path=slurm_key,
                use_sudo=False,
                scheduler=_IdleTestScheduler(),
                cmd_runner=_runner,
                tcp_prober=lambda _h, _p, _t: True,
                port_prober=lambda _ip, _port: True,
                tunnel_starter=lambda argv: _FakeTunnelHandle(list(argv), pid=41234),
            )
            try:
                res = mgr.attach(
                    provider="autodl",
                    instance_id="inst-gpu3",
                    ssh_host="gpu3.example.invalid",
                    ssh_port=39893,
                    gpu_name="RTX 4090",
                    gpu_count=1,
                )
                self.assertTrue(res["ok"])
                self.assertIn("File=/dev/nvidia3", gres_conf.read_text(encoding="utf-8"))
                self.assertNotIn("File=/dev/nvidia0", gres_conf.read_text(encoding="utf-8"))
                self.assertEqual(len(captured_boot), 1)
                self.assertIn("Waiting for gres", captured_boot[0])
                # Verify container gres.conf payload inside base64 carries /dev/nvidia3
                import base64 as _b64
                import re as _re
                b64_matches = _re.findall(r"printf '%s' '?([A-Za-z0-9+/=]+)'? \| base64 -d > /etc/slurm/gres\.conf", captured_boot[0])
                self.assertEqual(len(b64_matches), 1)
                decoded_gres = _b64.b64decode(b64_matches[0]).decode("utf-8")
                self.assertIn("File=/dev/nvidia3", decoded_gres)
                self.assertNotIn("File=/dev/nvidia0", decoded_gres)
            finally:
                mgr.stop()

    def test_force_jump_host_from_config_and_registry_default_skips_tcp_prober(self) -> None:
        from rexp.hub.kernel.registry import DEFAULT_PLUGIN_MANIFEST

        slurm_cloud_defaults = DEFAULT_PLUGIN_MANIFEST["plugins"]["modules"]["cloud"]["slurmCloud"]
        self.assertIn("forceJumpHost", slurm_cloud_defaults)
        self.assertIs(slurm_cloud_defaults["forceJumpHost"], False)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            slurm_conf = tmp_path / "slurm.conf"
            gres_conf = tmp_path / "gres.conf"
            ssh_cfg = tmp_path / "config.hub"
            slurm_key = tmp_path / "slurm.key"
            slurm_conf.write_text("ClusterName=rexp-lab\n", encoding="utf-8")
            gres_conf.write_text("", encoding="utf-8")
            ssh_cfg.write_text("", encoding="utf-8")
            slurm_key.write_bytes(b"real-slurm-key-bytes")

            tcp_probe_calls: list[tuple[str, int, float]] = []

            def _failing_tcp_prober(host: str, port: int, timeout_s: float) -> bool:
                tcp_probe_calls.append((host, port, timeout_s))
                return True

            def _runner(argv, *, input_text=None, timeout_s=30.0):
                cmd = " ".join(argv)
                if "test -x /usr/sbin/slurmd" in cmd:
                    return CommandResult(returncode=0, stdout="INSTALLED\n", stderr="")
                if "/usr/sbin/slurmd -C" in cmd:
                    return CommandResult(
                        returncode=0,
                        stdout="NodeName=autodl-c CPUs=16 Sockets=1 CoresPerSocket=8 ThreadsPerCore=2 RealMemory=64000\n",
                        stderr="",
                    )
                return CommandResult(returncode=0, stdout="43210\n", stderr="")

            mgr = CloudSlurmManager.from_config(
                {
                    "enabled": True,
                    "controllerHost": "hub-ctrl",
                    "controllerIp": "198.51.100.10",
                    "sshConfigPath": str(ssh_cfg),
                    "slurmConfPath": str(slurm_conf),
                    "gresConfPath": str(gres_conf),
                    "slurmKeyPath": str(slurm_key),
                    "jumpHost": "jump-box",
                    "forceJumpHost": True,
                    "useSudo": False,
                },
                db_path=tmp_path / "cloud_force_jump.db",
                scheduler=_IdleTestScheduler(),
                cmd_runner=_runner,
                tcp_prober=_failing_tcp_prober,
                port_prober=lambda _ip, _port: True,
                tunnel_starter=lambda argv: _FakeTunnelHandle(list(argv), pid=43210),
            )
            try:
                self.assertIs(mgr.force_jump_host, True)
                res = mgr.attach(
                    provider="autodl",
                    instance_id="inst-force-jump",
                    ssh_host="connect.example.invalid",
                    ssh_port=28123,
                    gpu_name="RTX 4090",
                    gpu_count=1,
                )
                self.assertTrue(res["ok"])
                self.assertEqual(
                    tcp_probe_calls,
                    [],
                    "forceJumpHost=True MUST skip direct tcp_prober completely during attach()",
                )
                self.assertEqual(res["attachment"]["jumpHost"], "jump-box")
                self.assertIn("ProxyJump jump-box", ssh_cfg.read_text(encoding="utf-8"))
            finally:
                mgr.stop()

    def test_grant_container_root_and_hub_stage_reverse_tunnel(self) -> None:
        from rexp.hub.kernel.registry import DEFAULT_PLUGIN_MANIFEST
        from rexp.hub.slurm_cloud import (
            DEFAULT_HUB_STAGE_FORWARD_PORT,
            build_container_bootstrap_script,
        )

        # 1. Registry defaults match hardened P0-2 / P0-1 contract (grantContainerRoot=False + containerRootUsers=[])
        sc_defaults = DEFAULT_PLUGIN_MANIFEST["plugins"]["modules"]["cloud"]["slurmCloud"]
        self.assertIs(sc_defaults["grantContainerRoot"], False)
        self.assertEqual(sc_defaults["containerRootUsers"], [])
        self.assertEqual(sc_defaults["hubStageForwardPort"], 16800)
        self.assertEqual(sc_defaults["hubLocalHost"], "127.0.0.1")
        self.assertEqual(sc_defaults["hubLocalPort"], 0)
        self.assertEqual(DEFAULT_HUB_STAGE_FORWARD_PORT, 16800)
        self.assertIs(build_container_bootstrap_script, render_remote_bootstrap_script)

        jobs_defaults = DEFAULT_PLUGIN_MANIFEST["plugins"]["modules"]["jobs"]
        self.assertEqual(jobs_defaults["stageListenHost"], "127.0.0.1")
        self.assertEqual(jobs_defaults["stageListenPort"], 0)

        # 2. Default grant_container_root=False emits ZERO sudoers lines, ZERO usermod, ZERO 1777,
        #    and creates per-user 0700 private NVMe dirs under /root/autodl-tmp/rexp-users/<uname>!
        topo = parse_slurmd_c_topology(
            "NodeName=x CPUs=16 Sockets=1 CoresPerSocket=8 ThreadsPerCore=2 RealMemory=64000"
        )
        cg = render_container_cgroup_conf()
        sc = render_container_slurm_conf(
            node_name="cloud-autodl-root",
            controller_host="hub-ctrl",
            topology=topo,
            gpu_type="rtx4090",
            gpu_count=1,
        )
        gc = render_container_gres_conf("cloud-autodl-root", "rtx4090", 1)

        script_default = build_container_bootstrap_script(
            node_name="cloud-autodl-root",
            container_cgroup_conf=cg,
            container_slurm_conf=sc,
            container_gres_conf=gc,
            sync_users=[("rexp_alice", 2101), ("rexp_bob", 2102)],
        )
        self.assertIn("useradd -m -u 2101 -s /bin/bash rexp_alice", script_default)
        self.assertIn('mkdir -m 0700 -p "/root/autodl-tmp/rexp-users/rexp_alice"', script_default)
        self.assertIn('ln -sfn "/root/autodl-tmp/rexp-users/rexp_alice" "/home/rexp_alice/autodl-tmp"', script_default)
        for forbidden in (
            "usermod -aG",
            "chmod 1777 /root/autodl-tmp",
            "/etc/sudoers.d/rexp-cloud-users",
            "--no-install-recommends sudo",
            "NOPASSWD: ALL",
        ):
            self.assertNotIn(forbidden, script_default, f"default bootstrap must not emit {forbidden!r}")

        # 3. grant_container_root=True with empty container_root_users STILL emits ZERO sudoers lines!
        script_root_empty = build_container_bootstrap_script(
            node_name="cloud-autodl-root",
            container_cgroup_conf=cg,
            container_slurm_conf=sc,
            container_gres_conf=gc,
            sync_users=[("rexp_alice", 2101), ("rexp_bob", 2102)],
            grant_container_root=True,
            container_root_users=[],
        )
        self.assertNotIn("/etc/sudoers.d/rexp-cloud-users", script_root_empty)
        self.assertNotIn("usermod -aG", script_root_empty)
        self.assertIn("REXP_CONTAINER_ROOT_STATUS=no_allowed_users", script_root_empty)

        # 4. grant_container_root=True with explicit container_root_users=["rexp_alice"] puts ONLY rexp_alice
        #    (NEVER non-listed rexp_bob!) in sudoers & usermod, AND includes NoNewPrivs guard!
        script_root = build_container_bootstrap_script(
            node_name="cloud-autodl-root",
            container_cgroup_conf=cg,
            container_slurm_conf=sc,
            container_gres_conf=gc,
            sync_users=[("rexp_alice", 2101), ("root", 0), ("slurm", 999), ("rexp_bob", 2102)],
            grant_container_root=True,
            container_root_users=["rexp_alice"],
        )
        self.assertIn('usermod -aG "$g" rexp_alice', script_root)
        self.assertNotIn('usermod -aG "$g" rexp_bob', script_root)
        self.assertNotIn('usermod -aG "$g" root', script_root)
        self.assertNotIn('usermod -aG "$g" slurm', script_root)
        self.assertIn("chmod 0755 /root 2>/dev/null || true", script_root)
        self.assertNotIn("chmod 1777 /root/autodl-tmp", script_root)
        self.assertIn("NoNewPrivs:", script_root)
        self.assertIn("REXP_CONTAINER_ROOT_STATUS=blocked_no_new_privs", script_root)
        self.assertIn("REXP_CONTAINER_ROOT_STATUS=granted", script_root)
        self.assertIn("apt-get install -y -qq --no-install-recommends sudo", script_root)
        self.assertIn("chmod 0440 /etc/sudoers.d/.rexp-cloud-users.tmp", script_root)
        self.assertIn("visudo -cf /etc/sudoers.d/.rexp-cloud-users.tmp", script_root)
        self.assertIn("mv -f /etc/sudoers.d/.rexp-cloud-users.tmp /etc/sudoers.d/rexp-cloud-users", script_root)

        m_sudo = re.search(
            r"printf '%s' '?([A-Za-z0-9+/=]+)'? \| base64 -d > /etc/sudoers\.d/\.rexp-cloud-users\.tmp",
            script_root,
        )
        self.assertIsNotNone(m_sudo)
        assert m_sudo is not None
        decoded_sudoers = base64.b64decode(m_sudo.group(1)).decode("utf-8")
        self.assertEqual(decoded_sudoers, "rexp_alice ALL=(ALL:ALL) NOPASSWD: ALL\n")
        self.assertNotIn("rexp_bob", decoded_sudoers)

        # Invalid/system entries in containerRootUsers are rejected fail-closed
        with self.assertRaises(ValueError):
            validate_container_root_users(["root"])
        with self.assertRaises(ValueError):
            validate_container_root_users("rexp_alice")  # type: ignore[arg-type]

        # P2-2: Verify NoNewPrivs=1 vs NoNewPrivs=0 branch execution in real POSIX sh/bash when available
        sh_bin = shutil.which("bash") or shutil.which("sh")
        if sh_bin:
            with tempfile.TemporaryDirectory() as nnp_tmp:
                st1 = Path(nnp_tmp) / "status_1"
                st0 = Path(nnp_tmp) / "status_0"
                st1.write_text("Name:\tsh\nNoNewPrivs:\t1\nSeccomp:\t2\n", encoding="utf-8")
                st0.write_text("Name:\tsh\nNoNewPrivs:\t0\nSeccomp:\t0\n", encoding="utf-8")
                guard_snippet = (
                    "_REXP_NO_NEW_PRIVS=0\n"
                    'if grep -qE \'^NoNewPrivs:[[:space:]]*1$\' "${REXP_PROC_STATUS:-/proc/self/status}" 2>/dev/null; then\n'
                    "  _REXP_NO_NEW_PRIVS=1\n"
                    "fi\n"
                    'if [ "$_REXP_NO_NEW_PRIVS" = "1" ]; then\n'
                    '  echo "REXP_CONTAINER_ROOT_STATUS=blocked_no_new_privs"\n'
                    "else\n"
                    '  echo "REXP_CONTAINER_ROOT_STATUS=allowed"\n'
                    "fi\n"
                )
                r_nnp1 = subprocess.run(
                    [sh_bin, "-c", guard_snippet],
                    env={**os.environ, "REXP_PROC_STATUS": str(st1)},
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(r_nnp1.returncode, 0, r_nnp1.stderr)
                self.assertIn("REXP_CONTAINER_ROOT_STATUS=blocked_no_new_privs", r_nnp1.stdout)

                r_nnp0 = subprocess.run(
                    [sh_bin, "-c", guard_snippet],
                    env={**os.environ, "REXP_PROC_STATUS": str(st0)},
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(r_nnp0.returncode, 0, r_nnp0.stderr)
                self.assertIn("REXP_CONTAINER_ROOT_STATUS=allowed", r_nnp0.stdout)

        # 5. build_ssh_tunnel_argv reverse tunnel for Hub job staging
        argv_stage = build_ssh_tunnel_argv(
            ssh_config_path="/tmp/config.hub",
            controller_ip="198.51.100.10",
            local_port=16818,
            node_name="cloud-autodl-stage",
            hub_stage_forward_port=16800,
            hub_local_host="127.0.0.1",
            hub_local_port=8765,
        )
        self.assertEqual(argv_stage[-3:], ["-R", "127.0.0.1:16800:127.0.0.1:8765", "cloud-autodl-stage"])

        argv_no_stage = build_ssh_tunnel_argv(
            ssh_config_path="/tmp/config.hub",
            controller_ip="198.51.100.10",
            local_port=16818,
            node_name="cloud-autodl-stage",
            hub_stage_forward_port=16800,
            hub_local_host="127.0.0.1",
            hub_local_port=0,
        )
        self.assertNotIn("127.0.0.1:16800:127.0.0.1:0", argv_no_stage)
        self.assertEqual(argv_no_stage.count("-R"), 1)
        self.assertEqual(argv_no_stage[-1], "cloud-autodl-stage")

        with self.assertRaises(ValueError):
            build_ssh_tunnel_argv(
                ssh_config_path="/tmp/config.hub",
                controller_ip="198.51.100.10",
                local_port=16818,
                node_name="cloud-autodl-stage",
                slurmctld_port=6817,
                hub_stage_forward_port=6817,
                hub_local_port=8765,
            )

        # 5. CloudSlurmManager.from_config wires grantContainerRoot + hubStageForwardPort/Host/Port
        #    through effective_hub_stage_forward_port(), attach(), and recover_tunnels()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            slurm_conf = tmp_path / "slurm.conf"
            gres_conf = tmp_path / "gres.conf"
            ssh_cfg = tmp_path / "config.hub"
            slurm_key = tmp_path / "slurm.key"
            slurm_conf.write_text("ClusterName=rexp-lab\n", encoding="utf-8")
            gres_conf.write_text("", encoding="utf-8")
            ssh_cfg.write_text("", encoding="utf-8")
            slurm_key.write_bytes(b"real-slurm-key-bytes")

            captured_boots: list[str] = []
            captured_tunnels: list[list[str]] = []

            def _runner(argv, *, input_text=None, timeout_s=30.0):
                cmd = " ".join(argv)
                if "test -x /usr/sbin/slurmd" in cmd:
                    return CommandResult(returncode=0, stdout="INSTALLED\n", stderr="")
                if "/usr/sbin/slurmd -C" in cmd:
                    return CommandResult(
                        returncode=0,
                        stdout="NodeName=autodl-c CPUs=16 Sockets=1 CoresPerSocket=8 ThreadsPerCore=2 RealMemory=64000\n",
                        stderr="",
                    )
                if argv[-2:] == ["sh", "-s"]:
                    captured_boots.append(str(input_text or ""))
                    return CommandResult(returncode=0, stdout="54321\n", stderr="")
                return CommandResult(returncode=0, stdout="", stderr="")

            def _start_tunnel(argv):
                captured_tunnels.append(list(argv))
                return _FakeTunnelHandle(list(argv), pid=54321)

            mgr = CloudSlurmManager.from_config(
                {
                    "enabled": True,
                    "controllerHost": "hub-ctrl",
                    "controllerIp": "198.51.100.10",
                    "sshConfigPath": str(ssh_cfg),
                    "slurmConfPath": str(slurm_conf),
                    "gresConfPath": str(gres_conf),
                    "slurmKeyPath": str(slurm_key),
                    "syncUsers": [{"username": "alice", "uid": 2101}],
                    "grantContainerRoot": False,
                    "hubStageForwardPort": 16800,
                    "hubLocalHost": "127.0.0.1",
                    "hubLocalPort": 8765,
                    "useSudo": False,
                },
                db_path=tmp_path / "cloud_m3.db",
                scheduler=_IdleTestScheduler(),
                cmd_runner=_runner,
                tcp_prober=lambda _h, _p, _t: True,
                port_prober=lambda _ip, _port: True,
                tunnel_starter=_start_tunnel,
            )
            try:
                self.assertIs(mgr.grant_container_root, False)
                self.assertEqual(mgr.hub_stage_forward_port, 16800)
                self.assertEqual(mgr.hub_local_host, "127.0.0.1")
                self.assertEqual(mgr.hub_local_port, 8765)
                self.assertEqual(mgr.effective_hub_stage_forward_port(), 16800)

                res = mgr.attach(
                    provider="autodl",
                    instance_id="inst-m3-stage",
                    ssh_host="stage.example.invalid",
                    ssh_port=28123,
                    gpu_name="RTX 4090",
                    gpu_count=1,
                )
                self.assertTrue(res["ok"])
                self.assertEqual(len(captured_boots), 1)
                self.assertNotIn("/etc/sudoers.d/rexp-cloud-users", captured_boots[0])
                self.assertIn("127.0.0.1:16800:127.0.0.1:8765", res["tunnelArgv"])
                self.assertIn("127.0.0.1:16800:127.0.0.1:8765", captured_tunnels[0])

                # Simulate Hub restart: recover_tunnels() ALSO carries the Hub staging reverse tunnel!
                mgr._tunnels.clear()
                rec = mgr.recover_tunnels()
                self.assertEqual(len(rec), 1)
                self.assertTrue(rec[0]["ok"])
                self.assertEqual(len(captured_tunnels), 2)
                self.assertIn("127.0.0.1:16800:127.0.0.1:8765", captured_tunnels[1])
            finally:
                mgr.stop()

            # Default config (grantContainerRoot=False, hubLocalPort=0) disables root & standalone staging forward cleanly
            mgr_def = CloudSlurmManager.from_config({"enabled": True}, db_path=":memory:")
            try:
                self.assertIs(mgr_def.grant_container_root, False)
                self.assertEqual(mgr_def.container_root_users, ())
                self.assertEqual(mgr_def.hub_stage_forward_port, 16800)
                self.assertEqual(mgr_def.hub_local_host, "127.0.0.1")
                self.assertEqual(mgr_def.hub_local_port, 0)
                self.assertEqual(mgr_def.effective_hub_stage_forward_port(), 0)
            finally:
                mgr_def.stop()

    def test_p0_1_p1_1_p1_2_p1_3_p1_4_cloud_slurm_security_hardening(self) -> None:
        import http.client
        from rexp.hub.plugins.modules.jobs import get_stage_download_server, get_stage_store

        # P1-4: forceJumpHost=True with empty jumpHost MUST fail at __init__ AND from_config!
        with self.assertRaises(ValueError):
            CloudSlurmManager(enabled=True, force_jump_host=True, jump_host="")
        with self.assertRaises(ValueError):
            CloudSlurmManager.from_config({"enabled": True, "forceJumpHost": True, "jumpHost": ""})

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            slurm_conf = tmp_path / "slurm.conf"
            gres_conf = tmp_path / "gres.conf"
            ssh_cfg = tmp_path / "config.hub"
            slurm_key = tmp_path / "slurm.key"
            slurm_conf.write_text("ClusterName=rexp-sec\n", encoding="utf-8")
            gres_conf.write_text("", encoding="utf-8")
            ssh_cfg.write_text("", encoding="utf-8")
            slurm_key.write_bytes(b"secret-cluster-slurm-key-01234567")

            hub_store = HubStore(tmp_path / "hub")
            kernel = create_hub_kernel(
                mock_mode=False,
                monitoring_mode="standby",
                sqlite_path=":memory:",
                hub_store=hub_store,
                config_dict={
                    "plugins": {
                        "providers": {"static-ssh": {"enabled": False}, "slurm-nodes": {"enabled": False}, "mock": {"enabled": False}},
                    }
                },
            )
            kernel.set_runtime_bind(scheme="http", host="127.0.0.1", port=8800)

            sched_state: dict[str, object] = {
                "available": True,
                "raise_err": False,
                "jobs_seq": [],
                "jobs": [],
                "calls": 0,
            }

            class _ControllableScheduler:
                id = "slurm"

                def is_available(self) -> bool:
                    return bool(sched_state["available"])

                def list_jobs(self) -> list[dict]:
                    sched_state["calls"] = int(sched_state["calls"]) + 1
                    if sched_state["raise_err"]:
                        raise RuntimeError("squeue timed out")
                    seq = sched_state["jobs_seq"]
                    if isinstance(seq, list) and seq:
                        return list(seq.pop(0))
                    return list(sched_state["jobs"])  # type: ignore[arg-type]

                def list_nodes(self) -> list[dict]:
                    return []

            commands: list[tuple[list[str], str | None]] = []
            boot_fail = {"mode": None}

            def _runner(argv, *, input_text=None, timeout_s=30.0):
                av = list(argv)
                commands.append((av, input_text))
                joined = " ".join(av)
                if "test -x /usr/sbin/slurmd" in joined:
                    return CommandResult(0, stdout="INSTALLED\n")
                if "/usr/sbin/slurmd -C" in joined:
                    return CommandResult(
                        0,
                        stdout="NodeName=x CPUs=16 Sockets=1 CoresPerSocket=8 ThreadsPerCore=2 RealMemory=64000\n",
                    )
                if av[-2:] == ["sh", "-s"]:
                    if boot_fail["mode"] == "rc1":
                        return CommandResult(1, stderr="UID conflict for user alice")
                    if boot_fail["mode"] == "timeout":
                        raise subprocess.TimeoutExpired(av, timeout_s)
                    return CommandResult(0, stdout="REXP_CONTAINER_ROOT_STATUS=disabled\n55111\n")
                return CommandResult(0, stdout="")

            tunnels: list[_FakeTunnelHandle] = []
            mgr = CloudSlurmManager(
                enabled=True,
                db_path=tmp_path / "cloud_sec.db",
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                ssh_config_path=ssh_cfg,
                slurm_conf_path=slurm_conf,
                gres_conf_path=gres_conf,
                slurm_key_path=slurm_key,
                jump_host="campus-jump",
                force_jump_host=True,
                hub_stage_forward_port=16800,
                hub_local_host="127.0.0.1",
                hub_local_port=8800,  # Intentionally misconfigured to main Hub port; MUST route via StageDownloadServer!
                reconcile_interval_s=0.0,
                use_sudo=False,
                hub_store=hub_store,
                registry=kernel.registry,
                telemetry_store=kernel.store,
                plugin_host=kernel.plugin_host,
                scheduler=_ControllableScheduler(),
                cmd_runner=_runner,
                tcp_prober=lambda _h, _p, _t: True,
                port_prober=lambda _ip, _port: True,
                tunnel_starter=lambda argv: (tunnels.append(_FakeTunnelHandle(list(argv), pid=68000 + len(tunnels))) or tunnels[-1]),
            )
            try:
                # 1. P1-1: list_jobs() raising MUST fail-closed (503 ACTIVE_JOB_CHECK_FAILED) with ZERO remote commands!
                sched_state["raise_err"] = True
                commands.clear()
                with self.assertRaises(CloudSlurmError) as cm_503_att:
                    mgr.attach(
                        provider="autodl",
                        instance_id="inst-sec-1",
                        node_name="cloud-sec-1",
                        ssh_host="sec1.example.invalid",
                        ssh_port=22001,
                        gpu_name="RTX 4090",
                        gpu_count=1,
                    )
                self.assertEqual(cm_503_att.exception.http_status, 503)
                self.assertEqual(cm_503_att.exception.code, "ACTIVE_JOB_CHECK_FAILED")
                self.assertEqual(commands, [], "Failed active-job check MUST NOT emit any remote command!")
                sched_state["raise_err"] = False

                # 2. P1-3: Bootstrap failure (rc=1) AND timeout MUST trigger remote `rm -f /etc/slurm/slurm.key` cleanup!
                for fail_mode in ("rc1", "timeout"):
                    boot_fail["mode"] = fail_mode
                    commands.clear()
                    with self.assertRaises((RuntimeError, subprocess.TimeoutExpired)):
                        mgr.attach(
                            provider="autodl",
                            instance_id="inst-sec-1",
                            node_name="cloud-sec-1",
                            ssh_host="sec1.example.invalid",
                            ssh_port=22001,
                            gpu_name="RTX 4090",
                            gpu_count=1,
                        )
                    boot_cmds = [inp for av, inp in commands if av[-2:] == ["sh", "-s"] and inp]
                    self.assertEqual(len(boot_cmds), 1)
                    self.assertIn("trap 'if [ \"$_REXP_KEY_OK\" != \"1\" ]; then rm -f /etc/slurm/slurm.key; fi' EXIT", boot_cmds[0])
                    cleanup_cmds = [" ".join(av) for av, _ in commands if any("rm -f" in tok and "/etc/slurm/slurm.key" in tok for tok in av)]
                    self.assertGreaterEqual(len(cleanup_cmds), 1, f"Missing remote slurm.key cleanup on {fail_mode}")
                boot_fail["mode"] = None

                # 3. P0-1: Successful attach routes `-R 127.0.0.1:16800:...` EXCLUSIVELY to dedicated StageDownloadServer
                #    (NEVER main Hub port 8800!), and StageDownloadServer rejects /api/me & /mcp with 404!
                commands.clear()
                res_ok = mgr.attach(
                    provider="autodl",
                    instance_id="inst-sec-1",
                    node_name="cloud-sec-1",
                    ssh_host="sec1.example.invalid",
                    ssh_port=22001,
                    gpu_name="RTX 4090",
                    gpu_count=1,
                )
                self.assertTrue(res_ok["ok"])
                stage_srv = get_stage_download_server(kernel.plugin_host)
                self.assertIsNotNone(stage_srv)
                assert stage_srv is not None
                self.assertNotEqual(stage_srv.port, 8800)
                self.assertIn(f"127.0.0.1:16800:127.0.0.1:{stage_srv.port}", res_ok["tunnelArgv"])
                self.assertNotIn("127.0.0.1:16800:127.0.0.1:8800", res_ok["tunnelArgv"])

                stage_store = get_stage_store(kernel.plugin_host)
                rec = stage_store.stage_files([{"path": "p.py", "content": "print(1)\n"}], created_by="alice")
                tok = stage_store.issue_download_token(rec["stageId"], ttl_s=300)
                c_bad = http.client.HTTPConnection("127.0.0.1", stage_srv.port, timeout=5.0)
                try:
                    c_bad.request("GET", "/api/me", headers={"X-Forwarded-User": "evil", "X-Forwarded-Groups": "admin"})
                    self.assertEqual(c_bad.getresponse().status, 404)
                finally:
                    c_bad.close()
                c_ok = http.client.HTTPConnection("127.0.0.1", stage_srv.port, timeout=5.0)
                try:
                    c_ok.request(
                        "GET",
                        f"/api/plugins/jobs/stages/{rec['stageId']}/download",
                        headers={"Authorization": f"Bearer {tok}"},
                    )
                    r_dl = c_ok.getresponse()
                    r_dl.read()
                    self.assertEqual(r_dl.status, 200)
                finally:
                    c_ok.close()

                # 4. P1-2: Re-attach of already-attached node drains FIRST, then aborts with 409 + RESUME
                #    if a job races in before cutover (never stopping live tunnel or restarting slurmd!)
                commands.clear()
                sched_state["jobs_seq"] = [
                    [],  # Check #1 (before DRAIN): empty
                    [{"jobId": "777", "name": "raced-job", "user": "alice", "state": "running", "nodeList": ["cloud-sec-1"]}],  # Check #2 (after DRAIN, before cutover): job raced in!
                ]
                with self.assertRaises(CloudSlurmConflictError) as cm_409_race:
                    mgr.attach(
                        provider="autodl",
                        instance_id="inst-sec-1",
                        node_name="cloud-sec-1",
                        ssh_host="sec1.example.invalid",
                        ssh_port=22001,
                        gpu_name="RTX 4090",
                        gpu_count=1,
                    )
                self.assertEqual(cm_409_race.exception.http_status, 409)
                self.assertEqual(cm_409_race.exception.code, "NODE_HAS_ACTIVE_JOBS")
                # VERY FIRST command MUST be scontrol update State=DRAIN!
                self.assertEqual(
                    commands[0][0],
                    ["scontrol", "update", "NodeName=cloud-sec-1", "State=DRAIN", "Reason=rexp_cloud_reconfigure"],
                )
                # Bootstrap (`sh -s`) MUST NOT have been invoked, live tunnel stayed running, and RESUME was emitted!
                self.assertFalse(any(av[-2:] == ["sh", "-s"] for av, _ in commands))
                self.assertFalse(tunnels[0].stopped)
                self.assertTrue(
                    any(av == ["scontrol", "update", "NodeName=cloud-sec-1", "State=RESUME"] for av, _ in commands)
                )

                # 5. P1-1 & P2-11: SUSPENDED job blocks detach with 409; scheduler error blocks detach with 503 & 0 remote cmds!
                sched_state["jobs_seq"] = []
                sched_state["jobs"] = [
                    {"jobId": "888", "name": "paused-job", "user": "alice", "state": "suspended", "nodeList": ["cloud-sec-1"]}
                ]
                with self.assertRaises(CloudSlurmConflictError) as cm_susp:
                    mgr.detach("autodl", "inst-sec-1")
                self.assertEqual(cm_susp.exception.http_status, 409)

                sched_state["jobs"] = []
                sched_state["raise_err"] = True
                commands.clear()
                with self.assertRaises(CloudSlurmError) as cm_503_det:
                    mgr.detach("autodl", "inst-sec-1")
                self.assertEqual(cm_503_det.exception.http_status, 503)
                self.assertEqual(cm_503_det.exception.code, "ACTIVE_JOB_CHECK_FAILED")
                self.assertEqual(commands, [])
                sched_state["raise_err"] = False

                # 6. P1-4: adopt() with empty jump_host MUST inherit self.jump_host & emit descriptor WITH jumpHost!
                adopt_res = mgr.adopt(
                    provider="autodl",
                    instance_id="inst-adopt-jump",
                    node_name="cloud-adopt-jump",
                    local_port=16840,
                    ssh_host="adopt.example.invalid",
                    ssh_port=22040,
                    jump_host="",  # Explicitly empty -> must inherit campus-jump!
                    gpu_type="rtx4090",
                    gpu_count=1,
                )
                self.assertTrue(adopt_res["ok"])
                self.assertEqual(adopt_res["attachment"]["jumpHost"], "campus-jump")
                adopted_node = kernel.store.get_node("cloud-adopt-jump")
                self.assertIsNotNone(adopted_node)
                assert adopted_node is not None
                self.assertEqual(adopted_node["ssh"].get("jumpHost"), "campus-jump")
            finally:
                mgr.stop()
                kernel.stop()
                hub_store.close()


class TestCloudSlurmOptInPreemption(unittest.TestCase):
    """Real tests for opt-in cloud container GPU preemption (strictly default OFF)."""

    @staticmethod
    def _create_preempt_artifacts(root: Path) -> tuple[Path, Path, Path]:
        cc_path = root / "cuda-checkpoint"
        cc_path.write_bytes(b"\x7fELF-fake-cuda-checkpoint-binary-v1")
        gl_path = root / "librexp_gpu_gate.so"
        gl_path.write_bytes(b"\x7fELF-fake-librexp-gpu-gate-so-v1")
        hooks_dir = root / "hooks"
        hooks_dir.mkdir(parents=True, exist_ok=True)
        # Intentionally include CRLF line endings to verify bundle normalizes hooks to pure LF.
        (hooks_dir / "prolog.sh").write_bytes(b"#!/usr/bin/env bash\r\necho prolog\r\nexit 0\r\n")
        (hooks_dir / "epilog.sh").write_bytes(b"#!/usr/bin/env bash\r\necho epilog\r\nexit 0\r\n")
        (hooks_dir / "task_prolog.sh").write_bytes(b"#!/usr/bin/env bash\r\necho task_prolog\r\nexit 0\r\n")
        return cc_path, gl_path, hooks_dir

    @staticmethod
    def _extract_bundle_from_script(script_text: str) -> bytes:
        marker = "__REXP_PREEMPT_BUNDLE_EOF__"
        start_idx = script_text.index(marker)
        body_start = script_text.index("\n", start_idx) + 1
        body_end = script_text.index(f"\n{marker}", body_start)
        b64_payload = script_text[body_start:body_end]
        return base64.b64decode("".join(b64_payload.split()), validate=True)

    def test_pure_helpers_gpu_map_preempt_yaml_and_offline_bundle(self) -> None:
        from rexp.preempt.models import PreemptConfig

        # 1. build_slurm_to_local_gpu_map
        self.assertEqual(build_slurm_to_local_gpu_map(["/dev/nvidia3"], 1), {3: 0})
        self.assertEqual(build_slurm_to_local_gpu_map(["/dev/nvidia2", "/dev/nvidia5"], 2), {2: 0, 5: 1})
        self.assertEqual(build_slurm_to_local_gpu_map(["/dev/nvidia5", "/dev/nvidia2"], 2), {2: 0, 5: 1})
        self.assertEqual(build_slurm_to_local_gpu_map(None, 2), {0: 0, 1: 1})
        self.assertEqual(build_slurm_to_local_gpu_map([], 2), {0: 0, 1: 1})
        self.assertEqual(build_slurm_to_local_gpu_map([], 0), {})
        with self.assertRaises(ValueError):
            build_slurm_to_local_gpu_map(["/dev/sda"], 1)
        with self.assertRaises(ValueError):
            build_slurm_to_local_gpu_map(["/dev/nvidia3"], 2)

        # 2. render_container_preempt_yaml -> parsed cleanly by real PreemptConfig.from_dict
        yaml_text = render_container_preempt_yaml(
            node_name="cloud-preempt-1",
            gpu_count=2,
            device_files=["/dev/nvidia5", "/dev/nvidia2"],
            default_borrow_user="rexp_alice",
            min_idle_s=45.0,
            mem_reserve_mib=4096,
        )
        self.assertNotIn("\r", yaml_text)
        raw_cfg = yaml.safe_load(yaml_text)
        cfg = PreemptConfig.from_dict(raw_cfg)
        self.assertEqual(cfg.node_id, "cloud-preempt-1")
        self.assertEqual(cfg.slurm_node, "cloud-preempt-1")
        self.assertEqual(cfg.enabled_gpus, [0, 1])
        self.assertEqual(cfg.slurm_to_physical_gpu, {2: 0, 5: 1})
        self.assertFalse(cfg.use_systemd_scope)
        self.assertFalse(cfg.allow_root_borrow)
        self.assertEqual(cfg.default_borrow_user, "rexp_alice")
        self.assertEqual(cfg.min_idle_s, 45.0)
        self.assertEqual(cfg.mem_reserve_mib, 4096)
        self.assertEqual(cfg.cuda_checkpoint_bin, "/usr/local/bin/cuda-checkpoint")
        self.assertEqual(cfg.gate_lib_path, "/usr/local/lib/rexp/librexp_gpu_gate.so")
        self.assertEqual(cfg.runtime_dir, "/run/rexp-preempt")
        self.assertEqual(cfg.state_db_path, "/var/lib/rexp-preempt/state.db")
        self.assertEqual(cfg.borrow_log_dir, "/var/log/rexp-preempt")

        with self.assertRaises(ValueError):
            render_container_preempt_yaml(node_name="cloud-p1", gpu_count=1, min_idle_s=2.0)
        with self.assertRaises(ValueError):
            render_container_preempt_yaml(node_name="cloud-p1", gpu_count=1, mem_reserve_mib=-1)
        with self.assertRaises(ValueError):
            render_container_preempt_yaml(node_name="cloud-p1", gpu_count=1, default_borrow_user="root")

        # 3. build_preempt_container_bundle: fail-closed + deterministic tar.gz + pure LF + real Python import
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cc_path, gl_path, hooks_dir = self._create_preempt_artifacts(root)

            with self.assertRaises(RuntimeError):
                build_preempt_container_bundle(
                    cuda_checkpoint_path=root / "missing-cc",
                    gate_lib_path=gl_path,
                    hooks_dir=hooks_dir,
                    preempt_yaml_text=yaml_text,
                )
            with self.assertRaises(RuntimeError):
                build_preempt_container_bundle(
                    cuda_checkpoint_path=cc_path,
                    gate_lib_path=root / "missing-gate.so",
                    hooks_dir=hooks_dir,
                    preempt_yaml_text=yaml_text,
                )
            bad_hooks = root / "incomplete_hooks"
            bad_hooks.mkdir()
            (bad_hooks / "prolog.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                build_preempt_container_bundle(
                    cuda_checkpoint_path=cc_path,
                    gate_lib_path=gl_path,
                    hooks_dir=bad_hooks,
                    preempt_yaml_text=yaml_text,
                )

            bundle_1 = build_preempt_container_bundle(
                cuda_checkpoint_path=cc_path,
                gate_lib_path=gl_path,
                hooks_dir=hooks_dir,
                preempt_yaml_text=yaml_text,
            )
            bundle_2 = build_preempt_container_bundle(
                cuda_checkpoint_path=cc_path,
                gate_lib_path=gl_path,
                hooks_dir=hooks_dir,
                preempt_yaml_text=yaml_text,
            )
            self.assertEqual(bundle_1, bundle_2, "Preemption bundle tar.gz must be deterministic")

            extract_root = root / "extracted"
            extract_root.mkdir()
            with tarfile.open(fileobj=io.BytesIO(bundle_1), mode="r:gz") as tf:
                members = {m.name: m for m in tf.getmembers()}
                for exec_name in (
                    "bin/cuda-checkpoint",
                    "lib/librexp_gpu_gate.so",
                    "lib/prolog.sh",
                    "lib/epilog.sh",
                    "lib/task_prolog.sh",
                ):
                    self.assertIn(exec_name, members)
                    self.assertEqual(members[exec_name].mode, 0o755)
                self.assertIn("etc/preempt.yaml", members)
                self.assertEqual(members["etc/preempt.yaml"].mode, 0o644)
                for req_py in (
                    "py/rexp/__init__.py",
                    "py/rexp/preempt/__init__.py",
                    "py/rexp/preempt/daemon.py",
                    "py/rexp/preempt/models.py",
                    "py/rexp/preempt/standalone_cli.py",
                    "py/rexp/hub/__init__.py",
                    "py/rexp/hub/kernel/__init__.py",
                    "py/rexp/hub/kernel/contracts.py",
                    "py/rexp/hub/store.py",
                    "py/rexp/core/__init__.py",
                    "py/rexp/core/process.py",
                    "py/rexp/core/state_store.py",
                ):
                    self.assertIn(req_py, members)
                    self.assertEqual(members[req_py].mode, 0o644)

                for lf_name in ("lib/prolog.sh", "lib/epilog.sh", "lib/task_prolog.sh", "etc/preempt.yaml"):
                    extracted_file = tf.extractfile(members[lf_name])
                    assert extracted_file is not None
                    raw_b = extracted_file.read()
                    self.assertNotIn(b"\r", raw_b, f"{lf_name} must be normalized to pure LF")

                for m in tf.getmembers():
                    if m.name.startswith("py/") and m.isfile():
                        dest = extract_root / m.name
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        src_f = tf.extractfile(m)
                        assert src_f is not None
                        dest.write_bytes(src_f.read())

            # Real isolated `-I` subprocess test running the exact standalone_cli wrapper entrypoint!
            probe = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    (
                        "import sys; sys.path.insert(0, sys.argv[1]); "
                        "from rexp.preempt.standalone_cli import main; "
                        "raise SystemExit(main(['preempt', '--help']))"
                    ),
                    str(extract_root / "py"),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            self.assertEqual(
                probe.returncode,
                0,
                f"Standalone preemption bundle failed isolated -I CLI help: stdout={probe.stdout!r} stderr={probe.stderr!r}",
            )
            self.assertIn("daemon", probe.stdout)
            self.assertIn("status", probe.stdout)
            self.assertIn("reclaim", probe.stdout)

            # 4. render_remote_preempt_bootstrap_script invariants
            script = render_remote_preempt_bootstrap_script(
                bundle_b64=base64.b64encode(bundle_1).decode("ascii")
            )
            self.assertNotIn("\r", script)
            self.assertIn("set -eu", script)
            self.assertIn("/usr/local/bin/cuda-checkpoint", script)
            self.assertIn("/usr/local/lib/rexp/librexp_gpu_gate.so", script)
            self.assertIn("/etc/rexp/preempt.yaml", script)
            self.assertIn("exec \"$PY\" -I -c", script)
            self.assertIn("rexp.preempt.standalone_cli", script)
            self.assertIn("preempt daemon --config /etc/rexp/preempt.yaml", script)
            self.assertIn("preempt status --socket /run/rexp-preempt/control.sock --json", script)
            self.assertEqual(self._extract_bundle_from_script(script), bundle_1)

    def test_default_preemption_strictly_off_migration_attach_and_http_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Defaults strictly OFF in both direct constructor & from_config
            default_mgr = CloudSlurmManager(db_path=":memory:")
            try:
                self.assertFalse(default_mgr.enable_preemption)
            finally:
                default_mgr.stop()

            cfg_mgr = CloudSlurmManager.from_config({}, db_path=":memory:")
            try:
                self.assertFalse(cfg_mgr.enable_preemption)
            finally:
                cfg_mgr.stop()

            with self.assertRaises(ValueError):
                CloudSlurmManager.from_config({"enablePreemption": "maybe"}, db_path=":memory:")
            with self.assertRaises(ValueError):
                CloudSlurmManager.from_config({"preemptMinIdleSeconds": 2.5}, db_path=":memory:")
            with self.assertRaises(ValueError):
                CloudSlurmManager.from_config({"preemptMemReserveMiB": -1}, db_path=":memory:")
            with self.assertRaises(ValueError):
                CloudSlurmManager.from_config({"preemptDefaultBorrowUser": "root"}, db_path=":memory:")

            # 2. Backward-compatible SQLite schema migration on pre-existing hub/cloud_slurm.db
            legacy_db = root / "legacy_cloud_slurm.db"
            conn = sqlite3.connect(str(legacy_db))
            conn.executescript(
                """
                CREATE TABLE cloud_slurm_attachments (
                    provider TEXT NOT NULL,
                    instance_id TEXT NOT NULL,
                    node_name TEXT NOT NULL,
                    partition TEXT NOT NULL,
                    local_port INTEGER NOT NULL,
                    ssh_host TEXT NOT NULL,
                    ssh_port INTEGER NOT NULL,
                    jump_host TEXT NOT NULL DEFAULT '',
                    gpu_type TEXT NOT NULL DEFAULT '',
                    gpu_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    tunnel_pid INTEGER,
                    attached_at_ms INTEGER,
                    updated_at_ms INTEGER NOT NULL,
                    last_error TEXT NOT NULL DEFAULT '',
                    created_by TEXT NOT NULL DEFAULT '',
                    ssh_user TEXT NOT NULL DEFAULT 'root',
                    external_tunnel INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (provider, instance_id)
                );
                INSERT INTO cloud_slurm_attachments (
                    provider, instance_id, node_name, partition, local_port,
                    ssh_host, ssh_port, gpu_type, gpu_count, status, updated_at_ms
                ) VALUES (
                    'autodl', 'legacy-1', 'cloud-legacy-1', 'zone-cloud', 16820,
                    'legacy.example.invalid', 22020, 'rtx4090', 1, 'attached', 1700000000000
                );
                """
            )
            conn.commit()
            conn.close()

            migrated_mgr = CloudSlurmManager(db_path=legacy_db)
            try:
                atts = migrated_mgr.list_attachments()
                self.assertEqual(len(atts), 1)
                self.assertFalse(atts[0]["preemptionEnabled"])
            finally:
                migrated_mgr.stop()

            # 3. Default attach (enable_preemption=False) skips preemption bundle/script completely
            hub_dir = root / "hub"
            hub_dir.mkdir(parents=True, exist_ok=True)
            hub_store = HubStore(hub_dir)
            plugins_yaml = root / "plugins.yaml"
            hub_config_json = root / "config.json"
            hub_config_json.write_text(
                json.dumps({"plugins": {"providers": {"static-ssh": {"hosts": []}}}}),
                encoding="utf-8",
            )
            slurm_conf = root / "slurm.conf"
            slurm_conf.write_text(
                "ClusterName=rexp\nNodeName=node-lan CPUs=16 State=UNKNOWN\n"
                "PartitionName=zone-a Nodes=node-lan Default=YES State=UP\n",
                encoding="utf-8",
            )
            gres_conf = root / "gres.conf"
            gres_conf.write_text("NodeName=node-lan Name=gpu Type=rtx4090 File=/dev/nvidia0\n", encoding="utf-8")
            ssh_cfg = root / "config.hub"
            slurm_key = root / "slurm.key"
            slurm_key.write_bytes(b"0123456789abcdef0123456789abcdef")

            commands: list[tuple[list[str], str | None]] = []

            def fake_runner(argv, *, input_text=None, input_bytes=None, timeout_s=60.0):
                av = list(argv)
                commands.append((av, input_text))
                joined = " ".join(av)
                if "test -x /usr/sbin/slurmd" in joined:
                    return CommandResult(0, stdout="INSTALLED\n")
                if "/usr/sbin/slurmd -C" in joined:
                    return CommandResult(
                        0,
                        stdout=(
                            "NodeName=remote CPUs=16 Boards=1 SocketsPerBoard=1 CoresPerSocket=8 "
                            "ThreadsPerCore=2 RealMemory=64000\n---REXP-GPU-DEVS---\n/dev/nvidia3\n"
                        ),
                    )
                if av[-2:] == ["sh", "-s"]:
                    return CommandResult(0, stdout="4321\n")
                if "scontrol" in joined:
                    return CommandResult(0, stdout="ok\n")
                return CommandResult(0, stdout="")

            kernel = create_hub_kernel(
                mock_mode=False,
                monitoring_mode="standby",
                sqlite_path=":memory:",
                plugins_config_path=plugins_yaml,
                hub_store=hub_store,
                config_dict={"plugins": {"providers": {"static-ssh": {"enabled": True, "hosts": []}}}},
            )
            mgr = CloudSlurmManager(
                enabled=True,
                db_path=root / "cloud_slurm.db",
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                ssh_config_path=ssh_cfg,
                slurm_conf_path=slurm_conf,
                gres_conf_path=gres_conf,
                slurm_key_path=slurm_key,
                hub_config_path=hub_config_json,
                # Point to nonexistent preemption paths to prove default OFF never touches them!
                preempt_cuda_checkpoint_path=root / "does-not-exist-cc",
                preempt_gate_lib_path=root / "does-not-exist-gate.so",
                preempt_hooks_dir=root / "does-not-exist-hooks",
                use_sudo=False,
                hub_store=hub_store,
                registry=kernel.registry,
                telemetry_store=kernel.store,
                plugin_host=kernel.plugin_host,
                scheduler=_IdleTestScheduler(),
                cmd_runner=fake_runner,
                tcp_prober=lambda _h, _p, _t=3.0: True,
                port_prober=lambda _ip, _p: True,
                tunnel_starter=lambda argv: _FakeTunnelHandle(argv, 61001),
                tunnel_ready_prober=lambda _h, _p, _t=0.5: True,
            )
            try:
                cloud_mod = kernel.plugin_host.modules["cloud"]["plugin"]
                cloud_mod._explicit_slurm_manager = mgr

                admin_user = AuthContext(user_id="admin", name="Admin", role="admin", strategy="forward-auth")
                ok_list, list_payload = kernel.router.dispatch(
                    "GET", "/api/plugins/cloud/slurm-attachments", user=admin_user
                )
                self.assertTrue(ok_list)
                self.assertFalse(list_payload["enablePreemption"])

                # Strict boolean rejection on HTTP attach endpoint
                with self.assertRaises(RouteError) as cm_bad_bool:
                    kernel.router.dispatch(
                        "POST",
                        "/api/plugins/cloud/autodl/instances/inst-off-1/slurm-attach",
                        body={
                            "host": "off1.example.invalid",
                            "port": 22010,
                            "gpuName": "RTX 4090",
                            "gpuCount": 1,
                            "enablePreemption": "yes",
                        },
                        user=admin_user,
                    )
                self.assertEqual(cm_bad_bool.exception.status, 400)
                self.assertEqual(cm_bad_bool.exception.code, "INVALID_PARAMETER")

                # Default HTTP attach (enablePreemption omitted -> False)
                ok_att, att_res = kernel.router.dispatch(
                    "POST",
                    "/api/plugins/cloud/autodl/instances/inst-off-1/slurm-attach",
                    body={
                        "host": "off1.example.invalid",
                        "port": 22010,
                        "nodeName": "cloud-off-1",
                        "gpuName": "RTX 4090",
                        "gpuCount": 1,
                    },
                    user=admin_user,
                )
                self.assertTrue(ok_att)
                self.assertFalse(att_res["attachment"]["preemptionEnabled"])

                sh_scripts = [inp for av, inp in commands if av[-2:] == ["sh", "-s"]]
                self.assertEqual(len(sh_scripts), 1, "Default OFF must send ONLY Slurm bootstrap, never preemption")
                self.assertNotIn("rexp-preemptd", sh_scripts[0] or "")

                raw_desc, raw_host = mgr._build_cloud_node_descriptors(
                    provider="autodl",
                    instance_id="inst-off-1",
                    node_name="cloud-off-1",
                    partition="zone-cloud",
                    gpu_type="rtx4090",
                    gpu_count=1,
                    preemption_enabled=False,
                )
                self.assertNotIn("preemption", raw_desc)
                self.assertNotIn("preemption", raw_host)

                node_desc = kernel.store.get_node("cloud-off-1")
                self.assertIsNotNone(node_desc)
                assert node_desc is not None
                self.assertIsNone(node_desc.get("preemption"))

                cfg_disk = json.loads(hub_config_json.read_text(encoding="utf-8"))
                hosts = cfg_disk["plugins"]["providers"]["static-ssh"]["hosts"]
                self.assertEqual(len(hosts), 1)
                self.assertNotIn("preemption", hosts[0])
            finally:
                mgr.stop()
                kernel.stop()
                hub_store.close()

    def test_opt_in_preemption_attach_preflight_rollback_restore_and_detach_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cc_path, gl_path, hooks_dir = self._create_preempt_artifacts(root)
            hub_dir = root / "hub"
            hub_dir.mkdir(parents=True, exist_ok=True)
            hub_store = HubStore(hub_dir)
            hub_store._conn.execute(
                """
                INSERT INTO user_node_bindings(
                    username, node_id, node_instance_id, uid, verified_at,
                    server_username, auth_provider, linked_legacy_user, updated_at
                ) VALUES (?, '*', '', ?, '2026-01-01T00:00:00Z', ?, 'forward-auth', NULL, '2026-01-01T00:00:00Z')
                """,
                ("alice", 2101, "rexp_alice"),
            )
            hub_store._conn.commit()

            plugins_yaml = root / "plugins.yaml"
            hub_config_json = root / "config.json"
            hub_config_json.write_text(
                json.dumps({"plugins": {"providers": {"static-ssh": {"hosts": []}}}}),
                encoding="utf-8",
            )
            slurm_conf = root / "slurm.conf"
            slurm_conf.write_text(
                "ClusterName=rexp\nNodeName=node-lan CPUs=16 State=UNKNOWN\n"
                "PartitionName=zone-a Nodes=node-lan Default=YES State=UP\n",
                encoding="utf-8",
            )
            gres_conf = root / "gres.conf"
            gres_conf.write_text("NodeName=node-lan Name=gpu Type=rtx4090 File=/dev/nvidia0\n", encoding="utf-8")
            ssh_cfg = root / "config.hub"
            slurm_key = root / "slurm.key"
            slurm_key.write_bytes(b"0123456789abcdef0123456789abcdef")
            db_file = root / "cloud_slurm.db"

            commands: list[tuple[list[str], str | None]] = []
            fail_reconfigure = {"value": False}

            def fake_runner(argv, *, input_text=None, input_bytes=None, timeout_s=60.0):
                av = list(argv)
                commands.append((av, input_text))
                joined = " ".join(av)
                if "test -x /usr/sbin/slurmd" in joined:
                    return CommandResult(0, stdout="INSTALLED\n")
                if "/usr/sbin/slurmd -C" in joined:
                    return CommandResult(
                        0,
                        stdout=(
                            "NodeName=remote CPUs=32 Boards=1 SocketsPerBoard=1 CoresPerSocket=16 "
                            "ThreadsPerCore=2 RealMemory=128000\n---REXP-GPU-DEVS---\n/dev/nvidia3\n"
                        ),
                    )
                if av[-2:] == ["sh", "-s"]:
                    if input_text and "REXP_PREEMPT_READY=1" in input_text:
                        return CommandResult(0, stdout="REXP_PREEMPT_READY=1\n")
                    return CommandResult(0, stdout="5432\n")
                if "scontrol" in joined and "reconfigure" in joined:
                    if fail_reconfigure["value"]:
                        return CommandResult(1, stderr="simulated reconfigure failure")
                    return CommandResult(0, stdout="ok\n")
                return CommandResult(0, stdout="")

            kernel = create_hub_kernel(
                mock_mode=False,
                monitoring_mode="standby",
                sqlite_path=":memory:",
                plugins_config_path=plugins_yaml,
                hub_store=hub_store,
                config_dict={"plugins": {"providers": {"static-ssh": {"enabled": True, "hosts": []}}}},
            )

            # 1. Fail-closed preflight BEFORE touching the container when cuda-checkpoint is missing
            bad_mgr = CloudSlurmManager(
                enabled=True,
                db_path=db_file,
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                ssh_config_path=ssh_cfg,
                slurm_conf_path=slurm_conf,
                gres_conf_path=gres_conf,
                slurm_key_path=slurm_key,
                hub_config_path=hub_config_json,
                enable_preemption=False,
                preempt_cuda_checkpoint_path=root / "missing-cuda-checkpoint",
                preempt_gate_lib_path=gl_path,
                preempt_hooks_dir=hooks_dir,
                use_sudo=False,
                hub_store=hub_store,
                registry=kernel.registry,
                telemetry_store=kernel.store,
                plugin_host=kernel.plugin_host,
                scheduler=_IdleTestScheduler(),
                cmd_runner=fake_runner,
                tcp_prober=lambda _h, _p, _t=3.0: True,
                port_prober=lambda _ip, _p: True,
                tunnel_starter=lambda argv: _FakeTunnelHandle(argv, 62001),
                tunnel_ready_prober=lambda _h, _p, _t=0.5: True,
            )
            try:
                commands.clear()
                with self.assertRaises(RuntimeError) as cm_preflight:
                    bad_mgr.attach(
                        provider="autodl",
                        instance_id="inst-preempt-bad",
                        node_name="cloud-preempt-bad",
                        ssh_host="pbad.example.invalid",
                        ssh_port=22030,
                        gpu_name="RTX 4090",
                        gpu_count=1,
                        enable_preemption=True,
                    )
                self.assertIn("cuda-checkpoint", str(cm_preflight.exception))
                self.assertEqual(commands, [], "Fail-closed preflight must abort BEFORE running any SSH command")
            finally:
                bad_mgr.stop()

            # 2. Full attach with enable_preemption=True (and CPU-only skip check)
            mgr = CloudSlurmManager(
                enabled=True,
                db_path=db_file,
                controller_host="hub-ctrl",
                controller_ip="198.51.100.10",
                ssh_config_path=ssh_cfg,
                slurm_conf_path=slurm_conf,
                gres_conf_path=gres_conf,
                slurm_key_path=slurm_key,
                hub_config_path=hub_config_json,
                enable_preemption=False,  # Default OFF on manager; explicitly opted-in per attach below!
                preempt_cuda_checkpoint_path=cc_path,
                preempt_gate_lib_path=gl_path,
                preempt_hooks_dir=hooks_dir,
                preempt_min_idle_s=30.0,
                preempt_mem_reserve_mib=4096,
                use_sudo=False,
                hub_store=hub_store,
                registry=kernel.registry,
                telemetry_store=kernel.store,
                plugin_host=kernel.plugin_host,
                scheduler=_IdleTestScheduler(),
                cmd_runner=fake_runner,
                tcp_prober=lambda _h, _p, _t=3.0: True,
                port_prober=lambda _ip, _p: True,
                tunnel_starter=lambda argv: _FakeTunnelHandle(argv, 62002),
                tunnel_ready_prober=lambda _h, _p, _t=0.5: True,
            )
            try:
                # 2a. CPU-only (gpu_count=0) skips preemption even when enable_preemption=True
                commands.clear()
                cpu_res = mgr.attach(
                    provider="autodl",
                    instance_id="inst-cpu-only",
                    node_name="cloud-cpu-only",
                    ssh_host="cpu.example.invalid",
                    ssh_port=22031,
                    gpu_count=0,
                    enable_preemption=True,
                )
                self.assertFalse(cpu_res["attachment"]["preemptionEnabled"])
                self.assertEqual(len([inp for av, inp in commands if av[-2:] == ["sh", "-s"]]), 1)
                cpu_node = kernel.store.get_node("cloud-cpu-only")
                assert cpu_node is not None
                self.assertIsNone(cpu_node.get("preemption"))

                # 2b. GPU container attach with enable_preemption=True + /dev/nvidia3
                commands.clear()
                att_res = mgr.attach(
                    provider="autodl",
                    instance_id="inst-preempt-1",
                    node_name="cloud-preempt-1",
                    ssh_host="p1.example.invalid",
                    ssh_port=22032,
                    gpu_name="RTX 4090",
                    gpu_count=1,
                    enable_preemption=True,
                )
                self.assertTrue(att_res["ok"])
                self.assertTrue(att_res["attachment"]["preemptionEnabled"])

                sh_scripts = [inp for av, inp in commands if av[-2:] == ["sh", "-s"]]
                self.assertEqual(len(sh_scripts), 2, "Expected Slurm bootstrap + preemption bootstrap")
                preempt_script = sh_scripts[1] or ""
                self.assertIn("REXP_PREEMPT_READY=1", preempt_script)

                bundle_bytes = self._extract_bundle_from_script(preempt_script)
                with tarfile.open(fileobj=io.BytesIO(bundle_bytes), mode="r:gz") as tf:
                    yaml_f = tf.extractfile("etc/preempt.yaml")
                    assert yaml_f is not None
                    preempt_cfg = yaml.safe_load(yaml_f.read().decode("utf-8"))
                self.assertEqual(preempt_cfg["node_id"], "cloud-preempt-1")
                self.assertEqual(preempt_cfg["slurm_node"], "cloud-preempt-1")
                self.assertEqual(preempt_cfg["enabled_gpus"], [0])
                self.assertEqual(preempt_cfg["slurm_to_physical_gpu"], {3: 0})
                self.assertFalse(preempt_cfg["use_systemd_scope"])
                self.assertFalse(preempt_cfg["allow_root_borrow"])
                self.assertEqual(preempt_cfg["default_borrow_user"], "rexp_alice")
                self.assertEqual(preempt_cfg["min_idle_s"], 30.0)
                self.assertEqual(preempt_cfg["mem_reserve_mib"], 4096)

                expected_preempt_desc = {
                    "enabled": True,
                    "rexpBin": "/usr/local/bin/rexp",
                    "controlSocket": "/run/rexp-preempt/control.sock",
                }
                live_node = kernel.store.get_node("cloud-preempt-1")
                self.assertIsNotNone(live_node)
                assert live_node is not None
                self.assertEqual(live_node.get("preemption"), expected_preempt_desc)

                cfg_disk = json.loads(hub_config_json.read_text(encoding="utf-8"))
                host_entries = {
                    h["id"]: h for h in cfg_disk["plugins"]["providers"]["static-ssh"]["hosts"]
                }
                self.assertEqual(host_entries["cloud-preempt-1"].get("preemption"), expected_preempt_desc)

                # 3. Rollback on Step 9 failure calls _teardown_remote_preemptd cleanly
                commands.clear()
                fail_reconfigure["value"] = True
                with self.assertRaises(RuntimeError):
                    mgr.attach(
                        provider="autodl",
                        instance_id="inst-preempt-rb",
                        node_name="cloud-preempt-rb",
                        ssh_host="prb.example.invalid",
                        ssh_port=22033,
                        gpu_name="RTX 4090",
                        gpu_count=1,
                        enable_preemption=True,
                    )
                fail_reconfigure["value"] = False
                teardown_preempt_cmds = [
                    " ".join(av)
                    for av, _ in commands
                    if "rexp-preemptd.pid" in " ".join(av) and "kill -TERM" in " ".join(av)
                ]
                self.assertTrue(
                    len(teardown_preempt_cmds) >= 1,
                    f"Expected rollback to invoke _teardown_remote_preemptd, got commands={commands!r}",
                )
                self.assertIn("exit 0", teardown_preempt_cmds[0])
                self.assertIn("control.sock", teardown_preempt_cmds[0])

                # 4. Hub restart restore (`recover_tunnels`) preserves preemption descriptor
                kernel2 = create_hub_kernel(
                    mock_mode=False,
                    monitoring_mode="standby",
                    sqlite_path=":memory:",
                    plugins_config_path=root / "plugins2.yaml",
                    hub_store=hub_store,
                    config_dict={"plugins": {"providers": {"static-ssh": {"enabled": True, "hosts": []}}}},
                )
                mgr2 = CloudSlurmManager(
                    enabled=True,
                    db_path=db_file,
                    controller_host="hub-ctrl",
                    controller_ip="198.51.100.10",
                    ssh_config_path=ssh_cfg,
                    slurm_conf_path=slurm_conf,
                    gres_conf_path=gres_conf,
                    slurm_key_path=slurm_key,
                    enable_preemption=True,
                    use_sudo=False,
                    hub_store=hub_store,
                    registry=kernel2.registry,
                    telemetry_store=kernel2.store,
                    plugin_host=kernel2.plugin_host,
                    scheduler=_IdleTestScheduler(),
                    cmd_runner=fake_runner,
                    tcp_prober=lambda _h, _p, _t=3.0: True,
                    port_prober=lambda _ip, _p: True,
                    tunnel_starter=lambda argv: _FakeTunnelHandle(argv, 62003),
                    tunnel_ready_prober=lambda _h, _p, _t=0.5: True,
                )
                try:
                    mgr2.recover_tunnels()
                    restored_gpu = kernel2.store.get_node("cloud-preempt-1")
                    self.assertIsNotNone(restored_gpu)
                    assert restored_gpu is not None
                    self.assertEqual(restored_gpu.get("preemption"), expected_preempt_desc)

                    restored_cpu = kernel2.store.get_node("cloud-cpu-only")
                    self.assertIsNotNone(restored_cpu)
                    assert restored_cpu is not None
                    self.assertIsNone(restored_cpu.get("preemption"))
                finally:
                    mgr2.stop()
                    kernel2.stop()

                # 5. Detach stops rexp-preemptd gracefully & restores fail-open hook stubs BEFORE slurmd teardown
                commands.clear()
                det_res = mgr.detach("autodl", "inst-preempt-1")
                self.assertTrue(det_res["ok"])
                self.assertTrue(det_res["cleaned"]["preemptCleaned"])
                self.assertFalse(det_res["attachment"]["preemptionEnabled"])

                preempt_idx = next(
                    (
                        i
                        for i, (av, _) in enumerate(commands)
                        if "rexp-preemptd.pid" in " ".join(av) and "kill -TERM" in " ".join(av)
                    ),
                    -1,
                )
                slurmd_idx = next(
                    (i for i, (av, _) in enumerate(commands) if "pkill -x slurmd" in " ".join(av)),
                    -1,
                )
                self.assertGreaterEqual(preempt_idx, 0, "detach() must stop rexp-preemptd when preemptionEnabled=True")
                self.assertGreater(slurmd_idx, preempt_idx, "rexp-preemptd teardown must run before slurmd teardown")
                self.assertIn("control.sock", " ".join(commands[preempt_idx][0]))
                self.assertIn("gate.sock", " ".join(commands[preempt_idx][0]))
                self.assertIn("exit 0", " ".join(commands[preempt_idx][0]))
            finally:
                mgr.stop()
                kernel.stop()
                hub_store.close()


if __name__ == "__main__":
    unittest.main()
