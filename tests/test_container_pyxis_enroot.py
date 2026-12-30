"""Comprehensive tests for Slurm Enroot + Pyxis container execution & staged workdir safety."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from typer.testing import CliRunner

from rexp.cli.hub import hub_app
from rexp.hub.job_staging import build_staged_job_command
from rexp.hub.kernel.app import create_hub_kernel
from rexp.hub.kernel.contracts import AuthContext, SubmitJobSpec
from rexp.hub.kernel.host import RouteError
from rexp.hub.plugins.modules.jobs import _parse_env_probe_output, resolve_node_env_profile
from rexp.hub.plugins.schedulers.slurm import (
    ContainerSpec,
    attach_container_spec,
    build_pyxis_srun_command,
    build_sbatch_argv,
    derive_sqsh_filename,
    is_staged_workdir_deferred,
    normalize_enroot_import_uri,
    validate_container_image,
    validate_container_mounts,
    validate_container_name,
    validate_container_save,
    validate_container_workdir,
)


class TestContainerValidationAndPyxisBuilder(unittest.TestCase):
    def test_validate_container_image_accepts_oci_and_sqsh(self) -> None:
        self.assertEqual(
            validate_container_image("nvcr.io/nvidia/pytorch:25.01-py3"),
            "nvcr.io/nvidia/pytorch:25.01-py3",
        )
        self.assertEqual(
            validate_container_image("docker://pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"),
            "docker://pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime",
        )
        self.assertEqual(validate_container_image("ubuntu:22.04"), "ubuntu:22.04")
        self.assertEqual(
            validate_container_image("/mnt/zone-shared/images/pytorch.sqsh"),
            "/mnt/zone-shared/images/pytorch.sqsh",
        )

    def test_validate_container_image_rejects_unsafe_inputs(self) -> None:
        bad_images = [
            "",
            "   ",
            "a" * 513,
            "nvcr.io/nvidia/pytorch:25.01;id",
            "ubuntu:22.04|cat",
            "ubuntu:22.04&whoami",
            "ubuntu:$(id)",
            "ubuntu:`id`",
            "ubuntu:22.04\nrm -rf /",
            "ubuntu:22.04 'bad'",
            'ubuntu:22.04 "bad"',
            "ubuntu:22.04 with spaces",
            "../evil.sqsh",
            "/mnt/zone-shared/../etc/passwd.sqsh",
            "/mnt/zone-shared/images/not-a-sqsh.tar",
            "/etc/slurm/evil.sqsh",
            "--evil-flag",
        ]
        for bad in bad_images:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_container_image(bad)

    def test_validate_container_mounts_security_and_limits(self) -> None:
        ok = validate_container_mounts(
            [
                "/mnt/zone-shared:/workspace/data:ro",
                "/scratch/user/out:/workspace/out:rw",
                "/data/models:/models",
            ]
        )
        self.assertEqual(
            ok,
            [
                "/mnt/zone-shared:/workspace/data:ro",
                "/scratch/user/out:/workspace/out:rw",
                "/data/models:/models",
            ],
        )

        # Max 32 mounts enforced
        too_many = [f"/data/d{i}:/mnt/d{i}:ro" for i in range(33)]
        with self.assertRaises(ValueError):
            validate_container_mounts(too_many)

        # Forbidden host paths, traversal, bad modes, metachars
        forbidden_mounts = [
            "/:/host:ro",
            "/etc:/mnt/etc:ro",
            "/etc/slurm:/mnt/slurm:ro",
            "/etc/shadow:/mnt/shadow:ro",
            "/etc/sudoers:/mnt/sudoers:ro",
            "/root/.ssh:/mnt/ssh:ro",
            "/root:/mnt/root:ro",
            "/home/alice/.ssh:/mnt/ssh:ro",
            "/proc:/mnt/proc:ro",
            "/sys:/mnt/sys:ro",
            "/dev:/mnt/dev:ro",
            "/var/spool/slurm:/mnt/spool:ro",
            "/run/rexp-preempt:/mnt/preempt:ro",
            "/data/../etc:/mnt/x:ro",
            "/data:/mnt/x:suid",
            "/data:/:rw",
            "relative/path:/mnt/x:ro",
            "/data,evil:/mnt/x:ro",
            "/data;id:/mnt/x:ro",
            "/data:/mnt/x:ro:extra",
            "/data/onlyone",
        ]
        for bad in forbidden_mounts:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_container_mounts([bad])

        # Hub state dir guard
        with self.assertRaises(ValueError):
            validate_container_mounts(
                ["/srv/rexp-hub/state:/mnt/hub:ro"],
                hub_state_dirs=["/srv/rexp-hub/state"],
            )

    def test_validate_aux_fields_and_import_helpers(self) -> None:
        self.assertEqual(validate_container_workdir("/workspace/train"), "/workspace/train")
        with self.assertRaises(ValueError):
            validate_container_workdir("relative/dir")
        with self.assertRaises(ValueError):
            validate_container_workdir("/workspace/../etc")

        self.assertEqual(validate_container_name("pytorch-dev_1.0"), "pytorch-dev_1.0")
        with self.assertRaises(ValueError):
            validate_container_name("-bad-start")
        with self.assertRaises(ValueError):
            validate_container_name("bad name")

        self.assertEqual(
            validate_container_save(
                "/mnt/zone-shared/images/custom.sqsh",
                allowed_dirs=["/mnt/zone-shared/images"],
            ),
            "/mnt/zone-shared/images/custom.sqsh",
        )
        with self.assertRaises(ValueError):
            validate_container_save(
                "/tmp/outside.sqsh",
                allowed_dirs=["/mnt/zone-shared/images"],
            )
        with self.assertRaises(ValueError):
            validate_container_save(
                "/mnt/zone-shared/images/not_sqsh.img",
                allowed_dirs=["/mnt/zone-shared/images"],
            )

        # Enroot import URI normalization
        self.assertEqual(
            normalize_enroot_import_uri("nvcr.io/nvidia/pytorch:25.01-py3"),
            "docker://nvcr.io#nvidia/pytorch:25.01-py3",
        )
        self.assertEqual(
            normalize_enroot_import_uri("docker://nvcr.io/nvidia/pytorch:25.01-py3"),
            "docker://nvcr.io#nvidia/pytorch:25.01-py3",
        )
        self.assertEqual(
            normalize_enroot_import_uri("pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"),
            "docker://pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime",
        )
        self.assertEqual(normalize_enroot_import_uri("ubuntu:22.04"), "docker://ubuntu:22.04")
        with self.assertRaises(ValueError):
            normalize_enroot_import_uri("/mnt/zone-shared/images/local.sqsh")

        self.assertEqual(
            derive_sqsh_filename("nvcr.io/nvidia/pytorch:25.01-py3"),
            "nvcr.io-nvidia-pytorch-25.01-py3.sqsh",
        )
        self.assertEqual(derive_sqsh_filename("ubuntu:22.04", "my-ubuntu"), "my-ubuntu.sqsh")
        with self.assertRaises(ValueError):
            derive_sqsh_filename("ubuntu:22.04", "../escape.sqsh")

    def test_container_options_without_image_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ContainerSpec.from_dict({"containerWritable": True})
        with self.assertRaises(ValueError):
            ContainerSpec.from_dict({"container_mounts": ["/data:/data:ro"]})

    def test_build_pyxis_srun_command_and_sbatch_argv(self) -> None:
        c = ContainerSpec(
            container_image="nvcr.io/nvidia/pytorch:25.01-py3",
            container_mounts=["/mnt/zone-shared:/data:ro"],
            container_workdir="/workspace",
            container_writable=True,
            container_remap_root=True,
            container_name="train-env",
            container_save="/mnt/zone-shared/images/snap.sqsh",
            container_mount_home=False,
        )
        cmd = build_pyxis_srun_command(c, "python train.py --lr 1e-4")
        self.assertTrue(cmd.startswith("srun "))
        self.assertIn("--container-image=nvcr.io/nvidia/pytorch:25.01-py3", cmd)
        self.assertIn("--container-mounts=/mnt/zone-shared:/data:ro", cmd)
        self.assertIn("--container-workdir=/workspace", cmd)
        self.assertIn("--container-writable", cmd)
        self.assertIn("--container-remap-root", cmd)
        self.assertIn("--container-name=train-env", cmd)
        self.assertIn("--container-save=/mnt/zone-shared/images/snap.sqsh", cmd)
        self.assertIn("--no-container-mount-home", cmd)
        # Must isolate host LD_PRELOAD and NEVER re-specify --gres on srun
        self.assertIn("-- env -u LD_PRELOAD bash -lc 'python train.py --lr 1e-4'", cmd)
        self.assertNotIn("--gres", cmd)

        spec = SubmitJobSpec(
            name="pyxis-train",
            command="python train.py",
            gpu_count=2,
            gpu_type="rtx4090",
            workdir="/tmp",
        )
        attach_container_spec(spec, c)
        argv = build_sbatch_argv(spec, default_log_dir="/tmp")
        self.assertIn("--gres=gpu:rtx4090:2", argv)
        wrap_arg = next(a for a in argv if a.startswith("--wrap="))
        self.assertIn("srun --container-image=nvcr.io/nvidia/pytorch:25.01-py3", wrap_arg)
        self.assertIn("env -u LD_PRELOAD bash -lc", wrap_arg)
        # Ensure srun wrap does not contain --gres
        self.assertNotIn("--gres", wrap_arg)

    def test_staged_workdir_deferred_chdir_and_output_safety(self) -> None:
        stage_id = "a" * 64
        spec = SubmitJobSpec(
            name="dlm-staged",
            command="bash /tmp/dlm_stage/run.sh",
            workdir="/tmp/dlm_stage",
            stage_id=stage_id,
            stage_target_dir="/tmp/dlm_stage",
        )
        self.assertTrue(is_staged_workdir_deferred(spec))
        argv = build_sbatch_argv(spec, default_log_dir="/tmp/dlm_stage")
        self.assertIn("--chdir=/tmp", argv)
        self.assertNotIn("--chdir=/tmp/dlm_stage", argv)
        self.assertIn("--output=/tmp/rexp-slurm-%j.out", argv)
        self.assertNotIn("--output=/tmp/dlm_stage/rexp-slurm-%j.out", argv)

        # Subdirectory inside stage_target_dir is also deferred
        spec_sub = SubmitJobSpec(
            name="dlm-staged-sub",
            command="bash run.sh",
            workdir="/tmp/dlm_stage/sub",
            stage_id=stage_id,
            stage_target_dir="/tmp/dlm_stage",
        )
        self.assertTrue(is_staged_workdir_deferred(spec_sub))
        argv_sub = build_sbatch_argv(spec_sub)
        self.assertIn("--chdir=/tmp", argv_sub)
        self.assertIn("--output=/tmp/rexp-slurm-%j.out", argv_sub)

        staged_cmd = build_staged_job_command(
            user_command="bash run.sh",
            stage_id=stage_id,
            stage_target_dir="/tmp/dlm_stage",
            post_extract_workdir="/tmp/dlm_stage/sub",
        )
        self.assertIn('mkdir -m 0700 -p "$_rexp_work_dir"', staged_cmd)
        self.assertIn('export REXP_STAGE_DIR="$_rexp_work_dir"', staged_cmd)
        self.assertIn('cd "$_rexp_work_dir" || exit 1', staged_cmd)
        self.assertIn("mkdir -p /tmp/dlm_stage/sub && cd /tmp/dlm_stage/sub || exit 1", staged_cmd)


class TestContainerHubApiAndCli(unittest.TestCase):
    def test_env_probe_parser_extracts_container_runtime(self) -> None:
        sample = "\n".join(
            [
                "PY:/opt/conda/bin/python",
                "DIR:/mnt/zone-shared/models",
                "ENROOT_VER:4.2.1",
                "PYXIS:1",
                "IMGDIR:/mnt/zone-shared/images",
                "SQSH:/mnt/zone-shared/images/pytorch-25.01.sqsh\t5368709120\t1739500000",
            ]
        )
        parsed = _parse_env_probe_output(sample)
        ct = parsed["containerRuntime"]
        self.assertTrue(ct["supported"])
        self.assertEqual(ct["engine"], "enroot+pyxis")
        self.assertTrue(ct["pyxis"])
        self.assertTrue(ct["enroot"])
        self.assertEqual(ct["enrootVersion"], "4.2.1")
        self.assertEqual(ct["imageDirs"], ["/mnt/zone-shared/images"])
        self.assertEqual(len(ct["localImages"]), 1)
        self.assertEqual(ct["localImages"][0]["name"], "pytorch-25.01.sqsh")
        self.assertEqual(ct["localImages"][0]["sizeBytes"], 5368709120)

    def test_cloud_and_windows_nodes_marked_container_unsupported(self) -> None:
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        try:
            from rexp.hub.kernel.host import PluginContext

            ctx = PluginContext(kernel.plugin_host, "modules", "jobs")
            cloud_prof = resolve_node_env_profile(
                ctx,
                "cloud-autodl-01",
                {"id": "cloud-autodl-01", "zone": "zone-cloud", "provider": "autodl", "os": "linux"},
                probe_live=False,
            )
            self.assertFalse(cloud_prof["containerRuntime"]["supported"])

            win_prof = resolve_node_env_profile(
                ctx,
                "win-99",
                {"id": "win-99", "zone": "zone-b", "os": "windows"},
                probe_live=False,
            )
            self.assertFalse(win_prof["containerRuntime"]["supported"])
        finally:
            kernel.stop()

    def test_hub_container_endpoints_submit_stage_composition_and_guards(self) -> None:
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        writer = AuthContext(user_id="u1", name="alice", role="writer")
        admin = AuthContext(user_id="u0", name="admin", role="admin")
        viewer = AuthContext(user_id="u2", name="viewer", role="viewer")
        try:
            router = kernel.router

            # 1. Capabilities expose containerSupported & containerRuntime
            _, caps = router.dispatch("GET", "/api/plugins/jobs/capabilities", user=viewer)
            by_name = {n["name"]: n for n in caps["nodes"]}
            self.assertTrue(by_name["node-flagship"]["containerSupported"])
            self.assertEqual(by_name["node-flagship"]["containerRuntime"]["engine"], "enroot+pyxis")
            self.assertFalse(by_name["node-win-b"]["containerSupported"])

            # 2. Mock job 102 carries realistic container metadata
            _, jobs_res = router.dispatch("GET", "/api/plugins/jobs/list", user=viewer)
            job_102 = next(j for j in jobs_res["jobs"] if j["jobId"] == "102")
            self.assertEqual(job_102["container"]["image"], "nvcr.io/nvidia/pytorch:25.01-py3")
            self.assertTrue(job_102["container"]["writable"])
            self.assertEqual(job_102["container"]["workdir"], "/workspace")

            # 3. GET /api/plugins/jobs/containers
            _, ct_res = router.dispatch("GET", "/api/plugins/jobs/containers", user=viewer)
            self.assertTrue(ct_res["ok"])
            self.assertTrue(ct_res["available"])
            self.assertEqual(ct_res["engine"], "enroot+pyxis")
            self.assertIn("node-flagship", ct_res["supportedNodes"])
            self.assertIn("node-win-b", ct_res["unsupportedNodes"])
            self.assertGreaterEqual(len(ct_res["localImages"]), 2)
            preset_imgs = [p["image"] for p in ct_res["presets"]]
            self.assertIn("nvcr.io/nvidia/pytorch:25.01-py3", preset_imgs)
            self.assertIn("vllm/vllm-openai:latest", preset_imgs)

            # 4. Submitting container job to unsupported node fails fast with 400 CONTAINER_UNSUPPORTED_ON_NODE
            with self.assertRaises(RouteError) as cm_bad:
                router.dispatch(
                    "POST",
                    "/api/plugins/jobs/submit",
                    body={
                        "name": "bad-win-ct",
                        "command": "python -c 'print(1)'",
                        "nodelist": ["node-win-b"],
                        "containerImage": "ubuntu:22.04",
                    },
                    user=writer,
                )
            self.assertEqual(cm_bad.exception.status, 400)
            self.assertEqual(cm_bad.exception.code, "CONTAINER_UNSUPPORTED_ON_NODE")
            self.assertIn("node-flagship", cm_bad.exception.details["supportedNodes"])

            # 5. Seamless Stage + Container composition
            _, sub_res = router.dispatch(
                "POST",
                "/api/plugins/jobs/submit",
                body={
                    "name": "stage-plus-ct",
                    "command": "python run.py",
                    "nodelist": ["node-flagship"],
                    "workdir": "/tmp/rexp_stage_ct",
                    "stageTargetDir": "/tmp/rexp_stage_ct",
                    "inlineFiles": [{"path": "run.py", "content": "print('hello container')\n"}],
                    "containerImage": "nvcr.io/nvidia/pytorch:25.01-py3",
                    "containerMounts": ["/mnt/zone-shared:/data:ro"],
                    "containerWritable": True,
                    "containerRemapRoot": True,
                    "containerMountHome": False,
                },
                user=writer,
            )
            self.assertTrue(sub_res["ok"])
            jid = sub_res["jobId"]
            argv = sub_res["details"]["argv"]
            self.assertIn("--chdir=/tmp", argv)
            wrap_arg = next(a for a in argv if a.startswith("--wrap="))
            # Stage unpack prologue runs on host, then binds $_rexp_work_dir into Pyxis srun (no double srun!)
            self.assertIn("REXP_STAGE_DIR=", wrap_arg)
            self.assertEqual(wrap_arg.count("srun --container-image="), 1)
            self.assertIn("--container-mounts=/mnt/zone-shared:/data:ro,", wrap_arg)
            self.assertIn('"${_rexp_work_dir}:${_rexp_work_dir}:rw"', wrap_arg)
            self.assertIn('--container-workdir="${_rexp_work_dir}"', wrap_arg)
            self.assertIn("--container-writable", wrap_arg)
            self.assertIn("--container-remap-root", wrap_arg)
            self.assertIn("--no-container-mount-home", wrap_arg)
            self.assertIn("env -u LD_PRELOAD bash -lc", wrap_arg)

            # Verify persisted container metadata appears on GET /api/plugins/jobs/list
            _, jobs_after = router.dispatch("GET", "/api/plugins/jobs/list", user=viewer)
            new_job = next(j for j in jobs_after["jobs"] if j["jobId"] == jid)
            self.assertEqual(new_job["container"]["image"], "nvcr.io/nvidia/pytorch:25.01-py3")
            self.assertEqual(new_job["container"]["mounts"], ["/mnt/zone-shared:/data:ro"])
            self.assertTrue(new_job["container"]["writable"])
            self.assertTrue(new_job["container"]["remapRoot"])
            self.assertFalse(new_job["container"]["mountHome"])

            # 6. POST /api/plugins/jobs/containers/import
            _, imp_res = router.dispatch(
                "POST",
                "/api/plugins/jobs/containers/import",
                body={
                    "image": "nvcr.io/nvidia/pytorch:25.01-py3",
                    "name": "pytorch-custom",
                    "node": "node-flagship",
                },
                user=writer,
            )
            self.assertTrue(imp_res["ok"])
            self.assertEqual(imp_res["node"], "node-flagship")
            self.assertEqual(imp_res["enrootUri"], "docker://nvcr.io#nvidia/pytorch:25.01-py3")
            self.assertEqual(imp_res["outputPath"], "/mnt/zone-shared/images/pytorch-custom.sqsh")
            self.assertTrue(imp_res["jobId"])

            # Import on unsupported node -> 400
            with self.assertRaises(RouteError) as cm_imp_bad:
                router.dispatch(
                    "POST",
                    "/api/plugins/jobs/containers/import",
                    body={"image": "ubuntu:22.04", "node": "node-win-b"},
                    user=writer,
                )
            self.assertEqual(cm_imp_bad.exception.status, 400)
            self.assertEqual(cm_imp_bad.exception.code, "CONTAINER_UNSUPPORTED_ON_NODE")

            # Import to forbidden targetDir -> 400
            with self.assertRaises(RouteError) as cm_dir_bad:
                router.dispatch(
                    "POST",
                    "/api/plugins/jobs/containers/import",
                    body={"image": "ubuntu:22.04", "targetDir": "/etc/slurm"},
                    user=writer,
                )
            self.assertEqual(cm_dir_bad.exception.status, 400)
            self.assertEqual(cm_dir_bad.exception.code, "FORBIDDEN_TARGET_DIR")

            # 7. DELETE /api/plugins/jobs/containers/images — admin-only + strict path guard
            with self.assertRaises(RouteError) as cm_del_forbid:
                router.dispatch(
                    "DELETE",
                    "/api/plugins/jobs/containers/images",
                    query={"path": "/mnt/zone-shared/images/foo.sqsh"},
                    user=writer,
                )
            self.assertEqual(cm_del_forbid.exception.status, 403)

            with self.assertRaises(RouteError) as cm_del_out:
                router.dispatch(
                    "DELETE",
                    "/api/plugins/jobs/containers/images",
                    query={"path": "/tmp/escape.sqsh"},
                    user=admin,
                )
            self.assertEqual(cm_del_out.exception.status, 400)
            self.assertEqual(cm_del_out.exception.code, "FORBIDDEN_IMAGE_PATH")

            with self.assertRaises(RouteError) as cm_del_ext:
                router.dispatch(
                    "DELETE",
                    "/api/plugins/jobs/containers/images",
                    query={"path": "/mnt/zone-shared/images/not-sqsh.txt"},
                    user=admin,
                )
            self.assertEqual(cm_del_ext.exception.status, 400)
        finally:
            kernel.stop()

    def test_cli_slurm_container_commands(self) -> None:
        runner = CliRunner()
        fake_client = mock.MagicMock()
        fake_client.slurm_submit_job.return_value = {"ok": True, "jobId": "501", "status": "queued"}
        fake_client.slurm_containers.return_value = {
            "ok": True,
            "available": True,
            "engine": "enroot+pyxis",
            "supportedNodes": ["node-flagship"],
            "unsupportedNodes": ["node-win-b"],
            "localImages": [
                {"name": "pytorch.sqsh", "path": "/mnt/zone-shared/images/pytorch.sqsh", "sizeBytes": 1024}
            ],
        }
        fake_client.slurm_import_container_image.return_value = {
            "ok": True,
            "jobId": "502",
            "node": "node-flagship",
            "image": "ubuntu:22.04",
            "outputPath": "/mnt/zone-shared/images/ubuntu-22.04.sqsh",
        }

        with mock.patch("rexp.hub.client.HubClient", return_value=fake_client):
            res_sub = runner.invoke(
                hub_app,
                [
                    "slurm",
                    "submit",
                    "--name",
                    "ct-cli",
                    "--command",
                    "python train.py",
                    "--container-image",
                    "nvcr.io/nvidia/pytorch:25.01-py3",
                    "--container-mount",
                    "/mnt/zone-shared:/data:ro",
                    "--container-mount",
                    "/scratch:/scratch:rw",
                    "--container-workdir",
                    "/workspace",
                    "--container-writable",
                    "--container-remap-root",
                    "--container-name",
                    "my-ctr",
                    "--container-save",
                    "/mnt/zone-shared/images/out.sqsh",
                    "--no-container-mount-home",
                ],
            )
            self.assertEqual(res_sub.exit_code, 0, res_sub.output)
            _, kwargs = fake_client.slurm_submit_job.call_args
            self.assertEqual(kwargs["container_image"], "nvcr.io/nvidia/pytorch:25.01-py3")
            self.assertEqual(kwargs["container_mounts"], ["/mnt/zone-shared:/data:ro", "/scratch:/scratch:rw"])
            self.assertEqual(kwargs["container_workdir"], "/workspace")
            self.assertTrue(kwargs["container_writable"])
            self.assertTrue(kwargs["container_remap_root"])
            self.assertEqual(kwargs["container_name"], "my-ctr")
            self.assertEqual(kwargs["container_save"], "/mnt/zone-shared/images/out.sqsh")
            self.assertIs(kwargs["container_mount_home"], False)

            res_ct = runner.invoke(hub_app, ["slurm", "containers", "--refresh"])
            self.assertEqual(res_ct.exit_code, 0, res_ct.output)
            fake_client.slurm_containers.assert_called_once_with(refresh=True)
            self.assertIn("node-flagship", res_ct.output)
            self.assertIn("pytorch.sqsh", res_ct.output)

            res_imp = runner.invoke(
                hub_app,
                [
                    "slurm",
                    "import-image",
                    "ubuntu:22.04",
                    "--name",
                    "ubuntu-22.04.sqsh",
                    "--target-dir",
                    "/mnt/zone-shared/images",
                    "--node",
                    "node-flagship",
                ],
            )
            self.assertEqual(res_imp.exit_code, 0, res_imp.output)
            fake_client.slurm_import_container_image.assert_called_once_with(
                image="ubuntu:22.04",
                name="ubuntu-22.04.sqsh",
                target_dir="/mnt/zone-shared/images",
                node="node-flagship",
                partition=None,
            )


if __name__ == "__main__":
    unittest.main()
