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
        self.assertIn("_rexp_host_root_id=", cmd)
        self.assertNotIn("_REXP_HOST_ROOT_ID", cmd)
        self.assertIn('print $3":"$4', cmd)
        self.assertNotIn('print $1":"$3', cmd)
        self.assertIn("env -u LD_PRELOAD NVIDIA_VISIBLE_DEVICES=void srun --ntasks=1 ", cmd)
        self.assertIn("--container-image=nvcr.io/nvidia/pytorch:25.01-py3", cmd)
        self.assertIn("--container-mounts=/mnt/zone-shared:/data:ro", cmd)
        self.assertIn("--container-workdir=/workspace", cmd)
        self.assertIn("--container-writable", cmd)
        self.assertIn("--container-remap-root", cmd)
        self.assertIn("--container-name=train-env", cmd)
        self.assertIn("--container-save=/mnt/zone-shared/images/snap.sqsh", cmd)
        self.assertIn("--no-container-mount-home", cmd)
        # Must isolate host LD_PRELOAD + CUDA_VISIBLE_DEVICES, guard against silent bare-metal fallback
        # via positional arg $2 (never exported into env), and support non-bash images; NEVER re-specify --gres on srun
        self.assertIn("-- env -u LD_PRELOAD -u CUDA_VISIBLE_DEVICES sh -c ", cmd)
        self.assertIn("FATAL: Pyxis failed to enter container rootfs (refusing bare-metal fallback)", cmd)
        self.assertIn("exit 125", cmd)
        self.assertIn('if command -v bash >/dev/null 2>&1; then exec bash -lc "$1"; else exec sh -c "$1"; fi', cmd)
        self.assertTrue(cmd.endswith("_ 'python train.py --lr 1e-4' \"$_rexp_host_root_id\""))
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
        self.assertIn("--ntasks=1", argv)
        self.assertIn("--gres=gpu:rtx4090:2", argv)
        wrap_arg = next(a for a in argv if a.startswith("--wrap="))
        self.assertIn(
            'NVIDIA_VISIBLE_DEVICES="$_rexp_nv_devs" '
            'NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}" '
            "srun --ntasks=1 --container-image=nvcr.io/nvidia/pytorch:25.01-py3",
            wrap_arg,
        )
        self.assertIn("--query-gpu=uuid --format=csv,noheader", wrap_arg)
        self.assertIn("/usr/bin/nvidia-smi /opt/bin/nvidia-smi /usr/local/nvidia/bin/nvidia-smi /usr/local/bin/nvidia-smi", wrap_arg)
        self.assertIn("grep -E '^(GPU|MIG)-'", wrap_arg)
        self.assertIn("env -u LD_PRELOAD -u CUDA_VISIBLE_DEVICES sh -c", wrap_arg)
        # Ensure srun wrap does not contain --gres
        self.assertNotIn("--gres", wrap_arg)

        # P1-3: Multi-node container job MUST NOT resolve head-node GPU UUIDs in batch preamble
        mn_spec = SubmitJobSpec(
            name="pyxis-multinode",
            command="python train.py",
            gpu_count=2,
            nodelist=["node-a", "node-b"],
            workdir="/tmp",
        )
        attach_container_spec(mn_spec, c)
        mn_argv = build_sbatch_argv(mn_spec, default_log_dir="/tmp")
        mn_wrap = next(a for a in mn_argv if a.startswith("--wrap="))
        self.assertNotIn("--query-gpu=uuid", mn_wrap)
        self.assertNotIn('NVIDIA_VISIBLE_DEVICES="$_rexp_nv_devs"', mn_wrap)
        self.assertIn('NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"', mn_wrap)
        self.assertIn("srun --ntasks=1 --container-image=nvcr.io/nvidia/pytorch:25.01-py3", mn_wrap)

    def test_security_hardening_munge_boot_trailing_slash_and_default_workdir(self) -> None:
        # P1-3: MUNGE / Slurm / Boot mounts must be rejected while /var/lib/rexp/enroot/images stays allowed
        for bad_host in ("/run/munge", "/var/run/munge", "/var/lib/munge", "/var/lib/slurm", "/boot", "/boot/efi"):
            with self.subTest(bad_host=bad_host):
                with self.assertRaises(ValueError):
                    validate_container_mounts([f"{bad_host}:/mnt/x:ro"])
        self.assertEqual(
            validate_container_image("/var/lib/rexp/enroot/images/pytorch.sqsh"),
            "/var/lib/rexp/enroot/images/pytorch.sqsh",
        )

        # P2-3: Trailing slash on local .sqsh path must be rejected
        with self.assertRaises(ValueError):
            validate_container_image("/mnt/zone-shared/images/pytorch.sqsh/")
        with self.assertRaises(ValueError):
            validate_container_save("/mnt/zone-shared/images/out.sqsh/")

        # P1-2: default_workdir sets --container-workdir when container_workdir is omitted
        c_no_wd = ContainerSpec(container_image="nvcr.io/nvidia/pytorch:25.01-py3").validate()
        cmd_sub = build_pyxis_srun_command(
            c_no_wd,
            "python run.py",
            stage_mount_var="_rexp_work_dir",
            default_workdir="/tmp/dlm_stage/sub",
        )
        self.assertIn("env -u LD_PRELOAD NVIDIA_VISIBLE_DEVICES=void srun --ntasks=1 ", cmd_sub)
        self.assertIn("--container-workdir=/tmp/dlm_stage/sub", cmd_sub)
        self.assertNotIn('--container-workdir="${_rexp_work_dir}"', cmd_sub)

        # Explicit container_workdir still overrides default_workdir
        c_explicit = ContainerSpec(
            container_image="nvcr.io/nvidia/pytorch:25.01-py3",
            container_workdir="/workspace",
        ).validate()
        cmd_exp = build_pyxis_srun_command(
            c_explicit,
            "python run.py",
            stage_mount_var="_rexp_work_dir",
            default_workdir="/tmp/dlm_stage/sub",
        )
        self.assertIn("--container-workdir=/workspace", cmd_exp)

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
            self.assertEqual(wrap_arg.count("srun --ntasks=1 --container-image="), 1)
            self.assertIn("--container-mounts=/mnt/zone-shared:/data:ro,", wrap_arg)
            self.assertIn('"${_rexp_work_dir}:${_rexp_work_dir}:rw"', wrap_arg)
            self.assertIn('--container-workdir="${_rexp_work_dir}"', wrap_arg)
            self.assertIn("--container-writable", wrap_arg)
            self.assertIn("--container-remap-root", wrap_arg)
            self.assertIn("--no-container-mount-home", wrap_arg)
            self.assertIn("env -u LD_PRELOAD -u CUDA_VISIBLE_DEVICES sh -c", wrap_arg)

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

    def test_container_review_fixes_shell_injection_posix_stage_interactive_picker_delete_and_attribution(self) -> None:
        import errno as _errno
        import os as _os
        import stat as _stat
        import tempfile as _tempfile
        from pathlib import Path as _Path
        from rexp.hub.plugins.modules.jobs import get_or_create_drain_guard

        with _tempfile.TemporaryDirectory() as tmp:
            hub_dir = _Path(tmp) / "hub-state"
            hub_dir.mkdir()
            local_img_dir = _Path(tmp) / "local-images"
            local_img_dir.mkdir()
            sqsh_file = local_img_dir / "local-only.sqsh"
            sqsh_file.write_bytes(b"sqsh-bytes")

            kernel = create_hub_kernel(hub_dir=hub_dir, mock_mode=True, monitoring_mode="always")
            writer = AuthContext(user_id="u1", name="alice", role="writer")
            admin = AuthContext(user_id="u0", name="admin", role="admin")
            viewer = AuthContext(user_id="u2", name="viewer", role="viewer")
            try:
                router = kernel.router
                sched = kernel.plugin_host.get_active_scheduler()
                self.assertIsNotNone(sched)

                # P0-1 & P0-2: import_cmd uses pure POSIX sh (no pipefail) + printf quoting,
                # and targetDir with shell injection / whitespace / quotes is rejected (400)
                for bad_td in (
                    "/mnt/zone-shared/images/$(id)",
                    "/mnt/zone-shared/images/a b",
                    "/mnt/zone-shared/images/'quoted'",
                    "/mnt/zone-shared/images/a,b",
                    "/mnt/zone-shared/images/a:b",
                ):
                    with self.subTest(bad_td=bad_td):
                        with self.assertRaises(RouteError) as cm_td:
                            router.dispatch(
                                "POST",
                                "/api/plugins/jobs/containers/import",
                                body={"image": "ubuntu:22.04", "targetDir": bad_td, "node": "node-flagship"},
                                user=writer,
                            )
                        self.assertEqual(cm_td.exception.status, 400)
                        self.assertEqual(cm_td.exception.code, "INVALID_TARGET_DIR")

                captured_specs: list[Any] = []
                orig_submit = sched.submit_job

                def _spy_submit(spec: Any, **kwargs: Any) -> dict[str, Any]:
                    captured_specs.append(spec)
                    return orig_submit(spec, **kwargs)

                with mock.patch.object(sched, "submit_job", side_effect=_spy_submit):
                    _, imp_ok = router.dispatch(
                        "POST",
                        "/api/plugins/jobs/containers/import",
                        body={"image": "ubuntu:22.04", "name": "ubuntu-safe", "node": "node-flagship"},
                        user=writer,
                    )
                self.assertTrue(imp_ok["ok"])
                imp_cmd = captured_specs[-1].command
                self.assertNotIn("pipefail", imp_cmd)
                self.assertTrue(imp_cmd.startswith("set -eu; unset LD_PRELOAD; "))
                self.assertIn("printf '[rexp-container] imported %s\\n' ", imp_cmd)
                self.assertNotIn('echo "[rexp-container]', imp_cmd)

                # P0-3: stageTargetDir with ',' / ':' / shell metachars / whitespace (with container) or hub_state_dirs rejected (400)
                for bad_stage_dir in ("/tmp/a,b", "/tmp/a:b", "/tmp/$(id)", "/tmp/has space", str(hub_dir).replace("\\", "/")):
                    if not bad_stage_dir.startswith("/"):
                        continue
                    with self.subTest(bad_stage_dir=bad_stage_dir):
                        with self.assertRaises(RouteError) as cm_st:
                            router.dispatch(
                                "POST",
                                "/api/plugins/jobs/submit",
                                body={
                                    "name": "bad-stage-dir",
                                    "command": "echo hi",
                                    "nodelist": ["node-flagship"],
                                    "stageTargetDir": bad_stage_dir,
                                    "inlineFiles": [{"path": "run.sh", "content": "echo hi\n"}],
                                    "containerImage": "ubuntu:22.04",
                                },
                                user=writer,
                            )
                        self.assertEqual(cm_st.exception.status, 400)
                        self.assertIn(cm_st.exception.code, ("INVALID_JOB_SPEC", "INVALID_STAGE_TARGET_DIR"))

                # P0-3: hub_state_dirs explicitly blocked for staging even without containerImage
                with mock.patch(
                    "rexp.hub.plugins.modules.jobs._collect_hub_log_guards",
                    return_value=([], ["/opt/rexp-hub-state"], [], []),
                ):
                    with self.assertRaises(RouteError) as cm_hs:
                        router.dispatch(
                            "POST",
                            "/api/plugins/jobs/submit",
                            body={
                                "name": "hub-state-stage",
                                "command": "echo hi",
                                "nodelist": ["node-flagship"],
                                "stageTargetDir": "/opt/rexp-hub-state/sub",
                                "inlineFiles": [{"path": "run.sh", "content": "echo hi\n"}],
                            },
                            user=writer,
                        )
                    self.assertEqual(cm_hs.exception.status, 400)
                    self.assertEqual(cm_hs.exception.code, "INVALID_STAGE_TARGET_DIR")

                # P1-2: stageTargetDir + subdir workdir + containerImage sets --container-workdir=/tmp/dlm_stage/sub
                _, sub_wd_res = router.dispatch(
                    "POST",
                    "/api/plugins/jobs/submit",
                    body={
                        "name": "stage-subdir-ct",
                        "command": "python run.py",
                        "nodelist": ["node-flagship"],
                        "workdir": "/tmp/dlm_stage/sub",
                        "stageTargetDir": "/tmp/dlm_stage",
                        "inlineFiles": [{"path": "sub/run.py", "content": "print(1)\n"}],
                        "containerImage": "ubuntu:22.04",
                    },
                    user=writer,
                )
                self.assertTrue(sub_wd_res["ok"])
                wrap_sub = next(a for a in sub_wd_res["details"]["argv"] if a.startswith("--wrap="))
                self.assertIn("env -u LD_PRELOAD NVIDIA_VISIBLE_DEVICES=void srun --ntasks=1 --container-image=ubuntu:22.04", wrap_sub)
                self.assertIn("--container-workdir=/tmp/dlm_stage/sub", wrap_sub)

                # P1-8: interactive + containerImage rejected with 400 CONTAINER_INTERACTIVE_UNSUPPORTED
                for endpoint, payload in (
                    (
                        "/api/plugins/jobs/submit",
                        {
                            "name": "int-ct",
                            "job_kind": "interactive",
                            "nodelist": ["node-flagship"],
                            "containerImage": "ubuntu:22.04",
                        },
                    ),
                    (
                        "/api/plugins/jobs/interactive",
                        {
                            "name": "int-ct-2",
                            "nodelist": ["node-flagship"],
                            "containerImage": "ubuntu:22.04",
                        },
                    ),
                ):
                    with self.subTest(endpoint=endpoint):
                        with self.assertRaises(RouteError) as cm_int:
                            router.dispatch("POST", endpoint, body=payload, user=writer)
                        self.assertEqual(cm_int.exception.status, 400)
                        self.assertEqual(cm_int.exception.code, "CONTAINER_INTERACTIVE_UNSUPPORTED")

                # P1-4: import_container_image auto-node picker skips DRAIN/DOWN nodes and infers non-default partition
                fake_nodes = [
                    {"name": "node-drained", "state": ["IDLE", "DRAIN"], "partitions": ["gpu*"]},
                    {"name": "node-down", "state": ["DOWN"], "partitions": ["gpu*"]},
                    {"name": "node-zoneb", "state": ["IDLE"], "partitions": ["zone-b"]},
                ]
                captured_specs.clear()
                with (
                    mock.patch.object(sched, "list_nodes", return_value=fake_nodes),
                    mock.patch.object(sched, "submit_job", side_effect=_spy_submit),
                    mock.patch(
                        "rexp.hub.plugins.modules.jobs.resolve_node_env_profile",
                        return_value={"containerRuntime": {"supported": True, "engine": "enroot+pyxis"}},
                    ),
                ):
                    _, imp_auto = router.dispatch(
                        "POST",
                        "/api/plugins/jobs/containers/import",
                        body={"image": "ubuntu:22.04"},
                        user=writer,
                    )
                self.assertEqual(imp_auto["node"], "node-zoneb")
                self.assertEqual(captured_specs[-1].partition, "zone-b")

                # P1-5: DELETE /containers/images uses dir_fd unlink, rejects symlinks -> 400 SYMLINK_REFUSED,
                # and maps PermissionError -> 403 FORBIDDEN
                opened_calls: list[tuple[Any, ...]] = []
                unlinked_calls: list[tuple[Any, ...]] = []

                def _fake_open(path: Any, flags: int, dir_fd: int | None = None) -> int:
                    opened_calls.append((path, flags, dir_fd))
                    return 100 + len(opened_calls)

                def _fake_lstat(path: Any, *, dir_fd: int | None = None) -> Any:
                    if path == "link.sqsh":
                        return _os.stat_result((_stat.S_IFLNK | 0o777, 0, 0, 1, 0, 0, 0, 0, 0, 0))
                    if path == "denied.sqsh":
                        raise PermissionError(_errno.EACCES, "Permission denied")
                    return _os.stat_result((_stat.S_IFREG | 0o644, 0, 0, 1, 0, 0, 128, 0, 0, 0))

                def _fake_unlink(path: Any, *, dir_fd: int | None = None) -> None:
                    unlinked_calls.append((path, dir_fd))

                # Cleanly mock dir_fd support using module-level os wrappers
                m_open = mock.MagicMock(side_effect=_fake_open)
                m_lstat = mock.MagicMock(side_effect=_fake_lstat)
                m_unlink = mock.MagicMock(side_effect=_fake_unlink)
                with (
                    mock.patch.object(_os, "open", m_open),
                    mock.patch.object(_os, "lstat", m_lstat),
                    mock.patch.object(_os, "unlink", m_unlink),
                    mock.patch.object(_os, "close", mock.MagicMock()),
                    mock.patch.object(_os, "O_DIRECTORY", 0x10000, create=True),
                    mock.patch.object(_os, "O_NOFOLLOW", 0x20000, create=True),
                    mock.patch.object(_os, "supports_dir_fd", {m_open, m_lstat, m_unlink}),
                ):
                    opened_calls.clear()
                    unlinked_calls.clear()
                    _, del_ok = router.dispatch(
                        "DELETE",
                        "/api/plugins/jobs/containers/images",
                        query={"path": "/mnt/zone-shared/images/sub/ok.sqsh"},
                        user=admin,
                    )
                    self.assertTrue(del_ok["deleted"])
                    self.assertEqual(len(opened_calls), 2)
                    self.assertEqual(opened_calls[0][0], "/mnt/zone-shared/images")
                    self.assertEqual(opened_calls[1][0], "sub")
                    self.assertEqual(opened_calls[1][2], 101)
                    self.assertEqual(unlinked_calls, [("ok.sqsh", 102)])

                    with self.assertRaises(RouteError) as cm_sym:
                        router.dispatch(
                            "DELETE",
                            "/api/plugins/jobs/containers/images",
                            query={"path": "/mnt/zone-shared/images/link.sqsh"},
                            user=admin,
                        )
                    self.assertEqual(cm_sym.exception.status, 400)
                    self.assertEqual(cm_sym.exception.code, "SYMLINK_REFUSED")

                    with self.assertRaises(RouteError) as cm_perm:
                        router.dispatch(
                            "DELETE",
                            "/api/plugins/jobs/containers/images",
                            query={"path": "/mnt/zone-shared/images/denied.sqsh"},
                            user=admin,
                        )
                    self.assertEqual(cm_perm.exception.status, 403)
                    self.assertEqual(cm_perm.exception.code, "FORBIDDEN")

                # P2-2: GET /containers attributes local-only dir images ONLY to local node, NOT all supported nodes
                fake_local_dir = "/var/lib/rexp/enroot/images"
                fake_ent = mock.MagicMock()
                fake_ent.name = "hub-local.sqsh"
                fake_ent.stat.return_value = _os.stat_result((_stat.S_IFREG | 0o644, 0, 0, 1, 0, 0, 2048, 0, 1700000000, 0))
                scandir_cm = mock.MagicMock()
                scandir_cm.__enter__.return_value = iter([fake_ent])
                scandir_cm.__exit__.return_value = False

                with (
                    mock.patch(
                        "rexp.hub.plugins.modules.jobs._configured_container_image_dirs",
                        return_value=[fake_local_dir],
                    ),
                    mock.patch(
                        "rexp.hub.plugins.modules.jobs._is_local_node_name",
                        side_effect=lambda name, _sn: name == "node-flagship",
                    ),
                    mock.patch.object(_Path, "is_dir", return_value=True),
                    mock.patch.object(_Path, "is_symlink", return_value=False),
                    mock.patch("rexp.hub.plugins.modules.jobs.os.scandir", return_value=scandir_cm),
                ):
                    _, ct_attr = router.dispatch("GET", "/api/plugins/jobs/containers", user=viewer)
                local_img = next(i for i in ct_attr["localImages"] if i["name"] == "hub-local.sqsh")
                self.assertEqual(local_img["nodes"], ["node-flagship"])
                self.assertGreater(len(ct_attr["supportedNodes"]), 1)

                # P1-7: externalConfirmTicks wired cleanly into drain guard cache
                g1 = get_or_create_drain_guard(kernel.store, sched, external_confirm_ticks=2)
                self.assertEqual(g1.external_confirm_ticks, 2)
                g2 = get_or_create_drain_guard(kernel.store, sched, external_confirm_ticks=3)
                self.assertIs(g1, g2)
                self.assertEqual(g2.external_confirm_ticks, 3)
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

    def test_import_invalidates_wait_broker_and_wait_forces_refresh_on_miss(self) -> None:
        from types import SimpleNamespace
        from rexp.hub.plugins.modules.jobs import (
            _WAIT_BROKERS_BY_HOST,
            JobWaitBroker,
            validate_wait_request,
        )

        class _FakeSched:
            def __init__(self) -> None:
                self.calls = 0
                self.jobs: list[dict[str, Any]] = []

            def is_available(self) -> bool:
                return True

            def list_jobs(self) -> list[dict[str, Any]]:
                self.calls += 1
                return [dict(j) for j in self.jobs]

        broker = JobWaitBroker(cache_ttl_s=30.0)
        sched = _FakeSched()
        self.assertEqual(broker.list_active_jobs(sched), {})
        self.assertEqual(sched.calls, 1)

        sched.jobs = [{"jobId": "999", "state": "queued", "user": "rexp_arc"}]
        self.assertEqual(broker.list_active_jobs(sched), {})
        fresh = broker.list_active_jobs(sched, force_refresh=True)
        self.assertIn("999", fresh)
        self.assertEqual(sched.calls, 2)

        sched.jobs = [{"jobId": "1000", "state": "running", "user": "rexp_arc"}]
        broker.invalidate_cache()
        after_inv = broker.list_active_jobs(sched)
        self.assertIn("1000", after_inv)
        self.assertEqual(sched.calls, 3)

        class _DummyStore:
            pass

        dummy_store = _DummyStore()
        dummy_ctx = SimpleNamespace(store=dummy_store, registry=None)
        _WAIT_BROKERS_BY_HOST[dummy_store] = broker
        sched.jobs = [{"jobId": "1000", "state": "running"}, {"jobId": "1001", "state": "queued"}]
        val = validate_wait_request(
            dummy_ctx,
            sched,
            {"user": {"id": "arc", "role": "admin", "authenticated": True}, "body": {"jobIds": ["1001"], "mode": "all"}},
        )
        self.assertIn("1001", val["active_map"])

    def test_p2_7_remote_image_delete_uses_root_owned_conda_python3_paths(self) -> None:
        jobs_src = (Path(__file__).resolve().parents[1] / "rexp" / "hub" / "plugins" / "modules" / "jobs.py").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "/opt/conda/bin/python3 /usr/local/conda/bin/python3 /root/miniconda3/bin/python3 /opt/miniconda3/bin/python3",
            jobs_src,
        )
        self.assertIn('PO=$(stat -Lc %u "$c" 2>/dev/null)', jobs_src)

    def test_p0_pyxis_fail_closed_rootfs_guard_and_slurmd_nodename(self) -> None:
        import shlex

        c_sqsh = ContainerSpec(container_image="/mnt/zone-shared/images/pytorch.sqsh").validate()
        cmd = build_pyxis_srun_command(c_sqsh, "python -c 'print(123)'", gpu_count=0)

        # 1. Missing .sqsh error must print SLURMD_NODENAME (REXP Slurm node name) with hostname fallback
        self.assertIn('Container image not found on ${SLURMD_NODENAME:-$(hostname)}: ', cmd)
        self.assertNotIn('Container image not found on $(hostname): ', cmd)

        # 2. Host preamble captures mount-namespace-invariant rootfs identity ($3:$4, NOT $1:$3)
        #    in a local shell variable (NEVER exported into env) before srun
        idx_capture = cmd.index('_rexp_host_root_id="')
        idx_srun = cmd.index("srun --ntasks=1")
        self.assertLess(idx_capture, idx_srun)
        self.assertNotIn("_REXP_HOST_ROOT_ID", cmd)
        self.assertIn('print $3":"$4', cmd)
        self.assertNotIn('print $1":"$3', cmd)

        # 3. Inner shell_dispatch is cleanly shlex-quoted, receives host root id as positional $2,
        #    checks _rexp_cur_root_id vs $2, and refuses bare-metal fallback with exit 125 before exec
        inner_part = cmd.split("-- env -u LD_PRELOAD -u CUDA_VISIBLE_DEVICES sh -c ", 1)[1]
        inner_tokens = shlex.split(inner_part)
        self.assertEqual(len(inner_tokens), 4)
        dispatch_script, arg0, user_cmd, host_root_arg = inner_tokens
        self.assertEqual(arg0, "_")
        self.assertEqual(user_cmd, "python -c 'print(123)'")
        self.assertEqual(host_root_arg, "$_rexp_host_root_id")
        self.assertIn("stat -c '%d:%i' /", dispatch_script)
        self.assertIn("/proc/self/mountinfo", dispatch_script)
        self.assertIn('print $3":"$4', dispatch_script)
        self.assertNotIn('print $1":"$3', dispatch_script)
        self.assertIn('[ -n "${2:-}" ] && [ "$2" != "|" ]', dispatch_script)
        self.assertIn('[ "$_rexp_cur_root_id" = "$2" ]', dispatch_script)
        self.assertIn("FATAL: Pyxis failed to enter container rootfs (refusing bare-metal fallback)", dispatch_script)
        self.assertIn("exit 125", dispatch_script)
        self.assertLess(dispatch_script.index("exit 125"), dispatch_script.index('exec bash -lc "$1"'))


if __name__ == "__main__":
    unittest.main()
