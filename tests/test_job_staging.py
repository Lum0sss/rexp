from __future__ import annotations

import base64
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import unittest

from rexp.hub.job_staging import (
    DEFAULT_MAX_STAGE_BYTES,
    DEFAULT_MAX_STAGE_FILES,
    DEFAULT_MAX_UNPACKED_BYTES,
    DEFAULT_STAGE_TTL_S,
    JobStageError,
    JobStageStore,
    MAX_STAGE_TTL_S,
    MIN_STAGE_TTL_S,
    STAGE_ID_RE,
    StageDownloadServer,
    build_deterministic_tar_gz,
    build_staged_job_command,
    pack_local_path_to_tar_gz,
    validate_and_inspect_tar_gz,
    validate_stage_id,
    validate_stage_relpath,
    validate_stage_target_dir,
)


def _make_raw_tar_gz(builder_fn) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
            builder_fn(tf)
    return buf.getvalue()


class TestStagePathAndTargetValidation(unittest.TestCase):
    def test_validate_stage_relpath_valid_and_normalized(self) -> None:
        self.assertEqual(validate_stage_relpath("train.py"), "train.py")
        self.assertEqual(validate_stage_relpath("src/models/net.py"), "src/models/net.py")
        self.assertEqual(validate_stage_relpath("./scripts/run.sh"), "scripts/run.sh")
        self.assertEqual(validate_stage_relpath("././a/b/c.txt"), "a/b/c.txt")

    def test_validate_stage_relpath_rejects_unsafe_paths(self) -> None:
        bad_paths = [
            "",
            ".",
            "./",
            "/",
            "/etc/passwd",
            "../escape.py",
            "a/../../escape.py",
            "a/./b.py",
            "a//b.py",
            "dir/",
            "a\\b.py",
            "C:train.py",
            "C:/train.py",
            "train\x00.py",
            "train\n.py",
            "train\u202e.py",
            ".ssh/id_rsa",
            "nested/.SSH/authorized_keys",
            "/".join(["d"] * 65),
            "a" * 1025,
        ]
        for bad in bad_paths:
            with self.subTest(path=bad):
                with self.assertRaises(JobStageError) as ctx:
                    validate_stage_relpath(bad)
                self.assertEqual(ctx.exception.code, "INVALID_STAGE_PATH")
                self.assertEqual(ctx.exception.http_status, 400)

    def test_validate_stage_target_dir(self) -> None:
        self.assertIsNone(validate_stage_target_dir(None))
        self.assertIsNone(validate_stage_target_dir("   "))
        self.assertEqual(validate_stage_target_dir("/root/autodl-tmp/jobs/j1"), "/root/autodl-tmp/jobs/j1")
        self.assertEqual(validate_stage_target_dir("/tmp/rexp-work/run-1/"), "/tmp/rexp-work/run-1")
        self.assertEqual(validate_stage_target_dir("/opt/work/exp"), "/opt/work/exp")

        bad_targets = [
            "relative/path",
            "\\tmp\\work",
            "/",
            "/home",
            "/root",
            "/etc",
            "/etc/cron.d",
            "/proc/1",
            "/sys/fs",
            "/dev/shm",
            "/usr/local",
            "/var/tmp",
            "/run/rexp",
            "/tmp/../etc",
            "/home/user/.ssh",
            "/root/autodl-tmp/.ssh/keys",
            "/tmp/bad\x00dir",
            "/tmp/bad\ndir",
        ]
        for bad in bad_targets:
            with self.subTest(target=bad):
                with self.assertRaises(JobStageError) as ctx:
                    validate_stage_target_dir(bad)
                self.assertEqual(ctx.exception.code, "INVALID_STAGE_TARGET_DIR")

    def test_validate_stage_id(self) -> None:
        valid = "0123456789abcdef" * 4
        self.assertEqual(validate_stage_id(valid), valid)
        self.assertTrue(STAGE_ID_RE.fullmatch(valid))
        for bad in ("", "abc", "A" * 64, "g" * 64, valid + "0", None, 123):
            with self.assertRaises(JobStageError) as ctx:
                validate_stage_id(bad)
            self.assertEqual(ctx.exception.code, "INVALID_STAGE_ID")


class TestDeterministicTarGzAndValidation(unittest.TestCase):
    def test_build_deterministic_tar_gz_same_hash_across_order_and_calls(self) -> None:
        raw_bin = b"\x00\x01\x02\xffbinary-weights"
        files_a = [
            {"path": "train.py", "content": "print('hello')\n", "mode": "0755"},
            {"path": "data/weights.bin", "contentBase64": base64.b64encode(raw_bin).decode("ascii")},
            {"path": "./cfg/run.json", "content": '{"lr": 0.001}\n', "mode": 0o4777},
        ]
        files_b = list(reversed(files_a))

        archive_a, manifest_a = build_deterministic_tar_gz(files_a)
        archive_b, manifest_b = build_deterministic_tar_gz(files_b)

        self.assertEqual(archive_a, archive_b)
        self.assertEqual(hashlib.sha256(archive_a).hexdigest(), hashlib.sha256(archive_b).hexdigest())
        self.assertEqual(manifest_a, manifest_b)
        self.assertEqual([m["path"] for m in manifest_a], ["cfg/run.json", "data/weights.bin", "train.py"])

        # Inspect member modes, deterministic metadata, and per-file sha256 + md5
        with tarfile.open(fileobj=io.BytesIO(archive_a), mode="r:gz") as tf:
            members = {m.name: m for m in tf.getmembers()}
            self.assertEqual(members["train.py"].mode, 0o755)
            self.assertEqual(members["data/weights.bin"].mode, 0o644)
            # Setuid (0o4000) and world-write (0o002) bits must be stripped
            self.assertEqual(members["cfg/run.json"].mode & 0o7002, 0)
            for m in members.values():
                self.assertEqual(m.mtime, 0)
                self.assertEqual(m.uid, 0)
                self.assertEqual(m.gid, 0)
            self.assertEqual(tf.extractfile("data/weights.bin").read(), raw_bin)
            for entry in manifest_a:
                unpacked = tf.extractfile(entry["path"]).read()
                self.assertEqual(entry["size"], len(unpacked))
                self.assertEqual(entry["sha256"], hashlib.sha256(unpacked).hexdigest())
                self.assertEqual(entry["md5"], hashlib.md5(unpacked).hexdigest())

    def test_per_file_md5_preserves_crlf_bytes_across_all_pack_and_inspect_paths(self) -> None:
        crlf_text = "line1\r\nline2\r\nline3\r\n"
        crlf_bytes = crlf_text.encode("utf-8")
        lf_bytes = b"line1\nline2\nline3\n"
        self.assertNotEqual(hashlib.md5(crlf_bytes).hexdigest(), hashlib.md5(lf_bytes).hexdigest())

        # 1. Inline build_deterministic_tar_gz + validate_and_inspect_tar_gz
        archive, manifest = build_deterministic_tar_gz(
            [{"path": "win_script.py", "content": crlf_text}]
        )
        self.assertEqual(len(manifest), 1)
        self.assertEqual(manifest[0]["size"], len(crlf_bytes))
        self.assertEqual(manifest[0]["sha256"], hashlib.sha256(crlf_bytes).hexdigest())
        self.assertEqual(manifest[0]["md5"], hashlib.md5(crlf_bytes).hexdigest())

        _sha, _sz, inspected = validate_and_inspect_tar_gz(archive)
        self.assertEqual(inspected, manifest)
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tf:
            self.assertEqual(tf.extractfile("win_script.py").read(), crlf_bytes)

        # 2. Local pack_local_path_to_tar_gz preserves exact on-disk CRLF bytes & md5
        with tempfile.TemporaryDirectory() as tmp:
            crlf_file = Path(tmp) / "crlf_data.txt"
            crlf_file.write_bytes(crlf_bytes)
            packed, packed_manifest = pack_local_path_to_tar_gz(crlf_file)
            self.assertEqual(packed_manifest[0]["path"], "crlf_data.txt")
            self.assertEqual(packed_manifest[0]["size"], len(crlf_bytes))
            self.assertEqual(packed_manifest[0]["sha256"], hashlib.sha256(crlf_bytes).hexdigest())
            self.assertEqual(packed_manifest[0]["md5"], hashlib.md5(crlf_bytes).hexdigest())
            _p_sha, _p_sz, verified = validate_and_inspect_tar_gz(packed)
            self.assertEqual(verified, packed_manifest)

    def test_build_deterministic_tar_gz_rejects_bad_inputs(self) -> None:
        with self.assertRaises(JobStageError) as ctx:
            build_deterministic_tar_gz([])
        self.assertEqual(ctx.exception.code, "EMPTY_STAGE")

        with self.assertRaises(JobStageError) as ctx:
            build_deterministic_tar_gz([
                {"path": "a.py", "content": "1"},
                {"path": "./a.py", "content": "2"},
            ])
        self.assertEqual(ctx.exception.code, "DUPLICATE_STAGE_PATH")

        # Both content and contentBase64
        with self.assertRaises(JobStageError) as ctx:
            build_deterministic_tar_gz([
                {"path": "a.py", "content": "x", "contentBase64": "eA=="},
            ])
        self.assertEqual(ctx.exception.code, "INVALID_STAGE_CONTENT")

        # Neither content nor contentBase64
        with self.assertRaises(JobStageError) as ctx:
            build_deterministic_tar_gz([{"path": "a.py"}])
        self.assertEqual(ctx.exception.code, "INVALID_STAGE_CONTENT")

        # Invalid base64
        with self.assertRaises(JobStageError) as ctx:
            build_deterministic_tar_gz([{"path": "a.bin", "contentBase64": "%%%not-b64%%%"}])
        self.assertEqual(ctx.exception.code, "INVALID_BASE64")

        # File count limit
        with self.assertRaises(JobStageError) as ctx:
            build_deterministic_tar_gz(
                [{"path": f"f{i}.txt", "content": "x"} for i in range(3)],
                max_files=2,
            )
        self.assertEqual(ctx.exception.code, "TOO_MANY_STAGE_FILES")
        self.assertEqual(ctx.exception.http_status, 413)

        # Unpacked size limit
        with self.assertRaises(JobStageError) as ctx:
            build_deterministic_tar_gz(
                [{"path": "big.txt", "content": "x" * 200}],
                max_unpacked_bytes=100,
            )
        self.assertEqual(ctx.exception.code, "STAGE_UNPACKED_TOO_LARGE")
        self.assertEqual(ctx.exception.http_status, 413)

    def test_validate_and_inspect_tar_gz_rejects_corrupt_links_tarslip_and_tarbomb(self) -> None:
        # Corrupt gzip
        with self.assertRaises(JobStageError) as ctx:
            validate_and_inspect_tar_gz(b"not-a-gzip-archive")
        self.assertEqual(ctx.exception.code, "INVALID_ARCHIVE")

        # Directory-only archive -> EMPTY_STAGE
        def _add_dir_only(tf: tarfile.TarFile) -> None:
            ti = tarfile.TarInfo("sub/")
            ti.type = tarfile.DIRTYPE
            tf.addfile(ti)

        dir_only = _make_raw_tar_gz(_add_dir_only)
        with self.assertRaises(JobStageError) as ctx:
            validate_and_inspect_tar_gz(dir_only)
        self.assertEqual(ctx.exception.code, "EMPTY_STAGE")

        # Symlink rejected
        def _add_sym(tf: tarfile.TarFile) -> None:
            ti = tarfile.TarInfo("link.txt")
            ti.type = tarfile.SYMTYPE
            ti.linkname = "/etc/passwd"
            tf.addfile(ti)

        with self.assertRaises(JobStageError) as ctx:
            validate_and_inspect_tar_gz(_make_raw_tar_gz(_add_sym))
        self.assertEqual(ctx.exception.code, "UNSAFE_ARCHIVE_MEMBER")

        # Hardlink rejected
        def _add_hardlink(tf: tarfile.TarFile) -> None:
            ti = tarfile.TarInfo("hard.txt")
            ti.type = tarfile.LNKTYPE
            ti.linkname = "/etc/shadow"
            tf.addfile(ti)

        with self.assertRaises(JobStageError) as ctx:
            validate_and_inspect_tar_gz(_make_raw_tar_gz(_add_hardlink))
        self.assertEqual(ctx.exception.code, "UNSAFE_ARCHIVE_MEMBER")

        # FIFO rejected
        def _add_fifo(tf: tarfile.TarFile) -> None:
            ti = tarfile.TarInfo("pipe")
            ti.type = tarfile.FIFOTYPE
            tf.addfile(ti)

        with self.assertRaises(JobStageError) as ctx:
            validate_and_inspect_tar_gz(_make_raw_tar_gz(_add_fifo))
        self.assertEqual(ctx.exception.code, "UNSAFE_ARCHIVE_MEMBER")

        # Tar Slip (../escape) rejected
        def _add_tarslip(tf: tarfile.TarFile) -> None:
            data = b"pwn"
            ti = tarfile.TarInfo("../escape.txt")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

        with self.assertRaises(JobStageError) as ctx:
            validate_and_inspect_tar_gz(_make_raw_tar_gz(_add_tarslip))
        self.assertEqual(ctx.exception.code, "INVALID_STAGE_PATH")

        # Absolute path rejected
        def _add_abs(tf: tarfile.TarFile) -> None:
            data = b"pwn"
            ti = tarfile.TarInfo("/etc/cron.d/pwn")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

        with self.assertRaises(JobStageError) as ctx:
            validate_and_inspect_tar_gz(_make_raw_tar_gz(_add_abs))
        self.assertEqual(ctx.exception.code, "INVALID_STAGE_PATH")

        # Tar bomb: 512 KiB of zeroes compresses to < 2 KiB, must fail unpacked limit
        def _add_bomb(tf: tarfile.TarFile) -> None:
            data = b"\x00" * (512 * 1024)
            ti = tarfile.TarInfo("zeros.bin")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

        bomb_bytes = _make_raw_tar_gz(_add_bomb)
        self.assertLess(len(bomb_bytes), 4096)
        with self.assertRaises(JobStageError) as ctx:
            validate_and_inspect_tar_gz(bomb_bytes, max_stage_bytes=1024 * 1024, max_unpacked_bytes=65536)
        self.assertEqual(ctx.exception.code, "STAGE_UNPACKED_TOO_LARGE")
        self.assertEqual(ctx.exception.http_status, 413)

        # Compressed stage size limit
        with self.assertRaises(JobStageError) as ctx:
            validate_and_inspect_tar_gz(bomb_bytes, max_stage_bytes=100)
        self.assertEqual(ctx.exception.code, "STAGE_TOO_LARGE")
        self.assertEqual(ctx.exception.http_status, 413)

    def test_pack_local_path_to_tar_gz_excludes_caches_ssh_and_escaping_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            outside = Path(tmp) / "secret.txt"
            outside.write_text("TOP_SECRET", encoding="utf-8")

            (root / "src").mkdir(parents=True)
            (root / "src" / "train.py").write_text("print('ok')\n", encoding="utf-8")
            (root / "README.md").write_text("# demo\n", encoding="utf-8")

            # Excluded directories & files
            for rel_dir in (".git", "__pycache__", ".venv", "node_modules", ".pytest_cache", ".mypy_cache", ".ssh"):
                d = root / rel_dir
                d.mkdir(parents=True, exist_ok=True)
                (d / "ignored.txt").write_text("skip-me", encoding="utf-8")

            # Try creating an escaping symlink (may require privileges on Windows)
            try:
                os.symlink(str(outside), str(root / "escape_link.txt"))
            except OSError:
                pass

            raw_1, manifest_1 = pack_local_path_to_tar_gz(root)
            raw_2, manifest_2 = pack_local_path_to_tar_gz(root)
            self.assertEqual(raw_1, raw_2)
            self.assertEqual(manifest_1, manifest_2)
            self.assertEqual([m["path"] for m in manifest_1], ["README.md", "src/train.py"])

            # Single file packing
            single_raw, single_manifest = pack_local_path_to_tar_gz(root / "src" / "train.py")
            self.assertEqual([m["path"] for m in single_manifest], ["train.py"])
            sha, size, verified = validate_and_inspect_tar_gz(single_raw)
            self.assertEqual(sha, hashlib.sha256(single_raw).hexdigest())
            self.assertEqual(size, len(single_raw))
            self.assertEqual(verified, single_manifest)

    def test_pack_local_path_respects_gitignore_and_opt_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            (root / "src" / "tmp_cache").mkdir(parents=True)
            (root / "checkpoints").mkdir(parents=True)
            (root / "build" / "artifacts").mkdir(parents=True)
            (root / ".git").mkdir(parents=True)

            (root / ".gitignore").write_text(
                "# comment line\n"
                "\n"
                "*.log\n"
                "!keep.log\n"
                "checkpoints/\n"
                "build/artifacts/*.bin\n"
                "**/tmp_cache/*.pt\n",
                encoding="utf-8",
            )
            (root / "src" / "train.py").write_text("print(1)\n", encoding="utf-8")
            (root / "src" / "tmp_cache" / "cached.pt").write_bytes(b"pt")
            (root / "debug.log").write_text("noise\n", encoding="utf-8")
            (root / "keep.log").write_text("important\n", encoding="utf-8")
            (root / "checkpoints" / "step1.ckpt").write_bytes(b"ckpt")
            (root / "build" / "artifacts" / "w.bin").write_bytes(b"bin")
            (root / "build" / "ok.txt").write_text("ok\n", encoding="utf-8")
            (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

            _raw_gi, manifest_gi = pack_local_path_to_tar_gz(root, respect_gitignore=True)
            paths_gi = [m["path"] for m in manifest_gi]
            self.assertIn("src/train.py", paths_gi)
            self.assertIn("keep.log", paths_gi)
            self.assertIn("build/ok.txt", paths_gi)
            self.assertNotIn("debug.log", paths_gi)
            self.assertNotIn("checkpoints/step1.ckpt", paths_gi)
            self.assertNotIn("build/artifacts/w.bin", paths_gi)
            self.assertNotIn("src/tmp_cache/cached.pt", paths_gi)
            self.assertNotIn(".git/HEAD", paths_gi)

            # Opt-out: respect_gitignore=False includes .gitignore targets, still excludes default `.git`
            _raw_no_gi, manifest_no_gi = pack_local_path_to_tar_gz(root, respect_gitignore=False)
            paths_no_gi = [m["path"] for m in manifest_no_gi]
            self.assertIn("debug.log", paths_no_gi)
            self.assertIn("checkpoints/step1.ckpt", paths_no_gi)
            self.assertIn("build/artifacts/w.bin", paths_no_gi)
            self.assertIn("src/tmp_cache/cached.pt", paths_no_gi)
            self.assertNotIn(".git/HEAD", paths_no_gi)


class TestJobStageStoreAndHmacTokens(unittest.TestCase):
    def test_store_stage_dedup_list_delete_expiry_and_no_host_path_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stage_dir = Path(tmp) / "stages"
            store = JobStageStore(stage_dir)
            try:
                rec1 = store.stage_files(
                    [
                        {"path": "run.sh", "content": "#!/bin/sh\necho hi\n", "mode": "0755"},
                        {"path": "cfg/a.json", "content": '{"k":1}\n'},
                    ],
                    created_by="alice",
                    label="exp-alpha",
                )
                self.assertFalse(rec1["deduplicated"])
                self.assertEqual(rec1["stageId"], rec1["sha256"])
                self.assertEqual(rec1["fileCount"], 2)
                self.assertEqual(rec1["label"], "exp-alpha")
                self.assertEqual(rec1["createdBy"], "alice")
                self.assertTrue(STAGE_ID_RE.fullmatch(rec1["stageId"]))

                # Public dict must NEVER leak host filesystem paths
                self.assertNotIn("blobPath", rec1)
                self.assertNotIn(str(stage_dir), json.dumps(rec1))

                # Re-staging same content (reversed order) deduplicates cleanly AND records Bob's own ownership/metadata (P1-5)
                rec2 = store.stage_files(
                    [
                        {"path": "./cfg/a.json", "content": '{"k":1}\n'},
                        {"path": "run.sh", "content": "#!/bin/sh\necho hi\n", "mode": 0o755},
                    ],
                    created_by="bob",
                    label="bob-own-label",
                )
                self.assertTrue(rec2["deduplicated"])
                self.assertEqual(rec2["stageId"], rec1["stageId"])
                self.assertEqual(rec2["createdBy"], "bob")
                self.assertEqual(rec2["label"], "bob-own-label")

                # Blob exists on disk and matches SHA-256
                blob = store.get_stage_blob_path(rec1["stageId"])
                self.assertIsNotNone(blob)
                assert blob is not None
                self.assertTrue(blob.is_file())
                self.assertEqual(hashlib.sha256(blob.read_bytes()).hexdigest(), rec1["stageId"])

                # get_stage returns metadata without leaking host path
                fetched = store.get_stage(rec1["stageId"])
                self.assertIsNotNone(fetched)
                assert fetched is not None
                self.assertEqual(fetched["stageId"], rec1["stageId"])
                self.assertNotIn("blobPath", fetched)

                # Stage second distinct archive via archive_file with expected_sha256 check
                raw_b, _ = build_deterministic_tar_gz([{"path": "b.py", "content": "x = 2\n"}])
                sha_b = hashlib.sha256(raw_b).hexdigest()
                tmp_tgz = Path(tmp) / "upload_b.tar.gz"
                tmp_tgz.write_bytes(raw_b)

                with self.assertRaises(JobStageError) as ctx:
                    store.stage_archive_file(tmp_tgz, created_by="bob", expected_sha256="0" * 64)
                self.assertEqual(ctx.exception.code, "SHA256_MISMATCH")

                rec_b = store.stage_archive_file(tmp_tgz, created_by="bob", label="exp-beta", expected_sha256=sha_b)
                self.assertFalse(rec_b["deduplicated"])
                self.assertEqual(rec_b["stageId"], sha_b)

                # list_stages filtering (multi-owner: Bob sees BOTH his deduplicated copy of rec1 AND sha_b!)
                all_stages = store.list_stages()
                self.assertEqual({s["stageId"] for s in all_stages}, {rec1["stageId"], sha_b})
                bob_stages = store.list_stages(created_by="bob")
                self.assertEqual({s["stageId"] for s in bob_stages}, {rec1["stageId"], sha_b})
                bob_rec1 = next(s for s in bob_stages if s["stageId"] == rec1["stageId"])
                self.assertEqual(bob_rec1["createdBy"], "bob")
                self.assertEqual(bob_rec1["label"], "bob-own-label")

                # delete_stage removes DB row + blob
                self.assertTrue(store.delete_stage(sha_b))
                self.assertFalse(store.delete_stage(sha_b))
                self.assertIsNone(store.get_stage(sha_b))
                self.assertIsNone(store.get_stage_blob_path(sha_b))

                # cleanup_expired sweeps expired stages using deterministic `now`
                future_now = rec1["expiresAt"] + 10
                removed = store.cleanup_expired(now=future_now)
                self.assertEqual(removed, 1)
                self.assertIsNone(store.get_stage(rec1["stageId"], include_expired=True))
                self.assertFalse(blob.exists())
            finally:
                store.close()

    def test_p1_5_multi_owner_isolation_p2_12_ttl_bounds_orphans_and_p2_13_pin_delete_409(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stage_dir = Path(tmp) / "stages"
            store = JobStageStore(stage_dir)
            try:
                files = [{"path": "train.py", "content": "print('shared')\n"}]
                rec_a = store.stage_files(files, created_by="alice", label="alice-secret-label")
                sid = rec_a["stageId"]
                self.assertEqual(rec_a["createdBy"], "alice")
                self.assertEqual(rec_a["label"], "alice-secret-label")

                # Bob uploads identical content -> sees his OWN createdBy/label, NEVER Alice's!
                rec_b = store.stage_files(files, created_by="bob", label="bob-label")
                self.assertTrue(rec_b["deduplicated"])
                self.assertEqual(rec_b["stageId"], sid)
                self.assertEqual(rec_b["createdBy"], "bob")
                self.assertEqual(rec_b["label"], "bob-label")

                # Non-owner Charlie gets None / False (zero existence oracle)
                self.assertIsNone(store.get_stage(sid, owner="charlie"))
                self.assertFalse(store.stage_exists(sid, owner="charlie"))
                self.assertFalse(store.delete_stage(sid, owner="charlie"))

                # Alice deletes her ownership -> Bob STILL has full access and blob remains!
                self.assertTrue(store.delete_stage(sid, owner="alice"))
                self.assertIsNone(store.get_stage(sid, owner="alice"))
                bob_view = store.get_stage(sid, owner="bob")
                self.assertIsNotNone(bob_view)
                assert bob_view is not None
                self.assertEqual(bob_view["createdBy"], "bob")
                self.assertEqual(bob_view["label"], "bob-label")
                self.assertIsNotNone(store.get_stage_blob_path(sid))

                # P2-13: Pin stage to an active job -> deleting last owner OR admin delete raises 409 STAGE_IN_USE!
                self.assertTrue(store.pin_stage_for_job(sid, "slurm-9001"))
                with self.assertRaises(JobStageError) as cm_bob_pin:
                    store.delete_stage(sid, owner="bob")
                self.assertEqual(cm_bob_pin.exception.code, "STAGE_IN_USE")
                self.assertEqual(cm_bob_pin.exception.http_status, 409)

                with self.assertRaises(JobStageError) as cm_adm_pin:
                    store.delete_stage(sid)
                self.assertEqual(cm_adm_pin.exception.code, "STAGE_IN_USE")
                self.assertEqual(cm_adm_pin.exception.http_status, 409)

                # Unpin job -> now Bob (last owner) can delete cleanly and blob is removed
                self.assertEqual(store.unpin_job("slurm-9001"), 1)
                self.assertTrue(store.delete_stage(sid, owner="bob"))
                self.assertIsNone(store.get_stage(sid))
                self.assertIsNone(store.get_stage_blob_path(sid))

                # P2-12: TTL strictly bounded to [60, 2592000]; overflow 10**19 rejected BEFORE writing blob
                for bad_ttl in (0, 59, -10, MAX_STAGE_TTL_S + 1, 10**19, True):
                    with self.subTest(bad_ttl=bad_ttl):
                        with self.assertRaises(JobStageError) as cm_ttl:
                            store.stage_files(files, created_by="alice", ttl_s=bad_ttl)  # type: ignore[arg-type]
                        self.assertEqual(cm_ttl.exception.code, "INVALID_TTL")
                        self.assertEqual(cm_ttl.exception.http_status, 400)
                self.assertEqual(list(store.blobs_dir.iterdir()), [])
                self.assertEqual(MIN_STAGE_TTL_S, 60)
                self.assertEqual(MAX_STAGE_TTL_S, 2592000)

                # P2-12: Orphan blob on disk without DB row is swept during cleanup_expired()
                orphan_id = "e" * 64
                orphan_blob = store.blobs_dir / f"{orphan_id}.tar.gz"
                orphan_blob.write_bytes(b"orphan-bytes")
                store.cleanup_expired()
                self.assertFalse(orphan_blob.exists())
            finally:
                store.close()

    def test_p1_7_pax_memory_bomb_p1_8_bad_header_differential_and_p2_14_setuid_repack(self) -> None:
        import tracemalloc

        # 1. P1-7: 64 MiB PAX comment bomb (~65 KiB compressed) must fail with STAGE_UNPACKED_TOO_LARGE & < 8 MiB RAM
        pax_buf = io.BytesIO()
        with gzip.GzipFile(filename="", mode="wb", fileobj=pax_buf, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
                ti = tarfile.TarInfo("ok.txt")
                ti.size = 2
                ti.pax_headers = {"comment": "A" * (64 * 1024 * 1024)}
                tf.addfile(ti, io.BytesIO(b"hi"))
        pax_bomb = pax_buf.getvalue()
        self.assertLess(len(pax_bomb), 128 * 1024)

        tracemalloc.start()
        try:
            with self.assertRaises(JobStageError) as cm_pax:
                validate_and_inspect_tar_gz(pax_bomb, max_unpacked_bytes=1024 * 1024)
            _cur, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(cm_pax.exception.code, "STAGE_UNPACKED_TOO_LARGE")
        self.assertEqual(cm_pax.exception.http_status, 413)
        self.assertLess(peak, 8 * 1024 * 1024, f"PAX bomb peak RAM too high: {peak / (1024 * 1024):.2f} MiB")

        # 2. P1-8: Bad-checksum header hiding trailing symlink/file MUST fail with INVALID_ARCHIVE
        b1 = io.BytesIO()
        with tarfile.open(fileobj=b1, mode="w") as tf:
            ti = tarfile.TarInfo("legit.py")
            ti.size = 7
            tf.addfile(ti, io.BytesIO(b"print()\n"[:7]))
        body1 = b1.getvalue()[:1024]  # exact header + 1 data block, no zero trailer
        bad_hdr = bytearray(512)
        bad_hdr[0:7] = b"bad.txt"
        bad_hdr[148:156] = b"0000000\x00"  # invalid checksum
        b2 = io.BytesIO()
        with tarfile.open(fileobj=b2, mode="w") as tf:
            ti_sym = tarfile.TarInfo("evil_link")
            ti_sym.type = tarfile.SYMTYPE
            ti_sym.linkname = "/etc/passwd"
            tf.addfile(ti_sym)
        crafted_bad_hdr = body1 + bytes(bad_hdr) + b2.getvalue()
        gz_bad = io.BytesIO()
        with gzip.GzipFile(filename="", mode="wb", fileobj=gz_bad, mtime=0) as gz:
            gz.write(crafted_bad_hdr)

        with self.assertRaises(JobStageError) as cm_bad_hdr:
            validate_and_inspect_tar_gz(gz_bad.getvalue())
        self.assertEqual(cm_bad_hdr.exception.code, "INVALID_ARCHIVE")

        # Also hidden member placed after two zero EOF blocks MUST fail with INVALID_ARCHIVE
        crafted_after_eof = body1 + (b"\x00" * 1024) + b2.getvalue()
        gz_after_eof = io.BytesIO()
        with gzip.GzipFile(filename="", mode="wb", fileobj=gz_after_eof, mtime=0) as gz:
            gz.write(crafted_after_eof)
        with self.assertRaises(JobStageError) as cm_after_eof:
            validate_and_inspect_tar_gz(gz_after_eof.getvalue())
        self.assertEqual(cm_after_eof.exception.code, "INVALID_ARCHIVE")

        # 3. P2-14: Raw uploaded archive with setuid/setgid/sticky/world-write bits is repacked cleanly
        def _add_suid(tf: tarfile.TarFile) -> None:
            data = b"#!/bin/sh\necho hi\n"
            ti = tarfile.TarInfo("run.sh")
            ti.size = len(data)
            ti.mode = 0o6777  # setuid + setgid + world-write
            ti.uid = 1234
            ti.gid = 5678
            ti.mtime = 1700000000
            tf.addfile(ti, io.BytesIO(data))

        suid_tgz = _make_raw_tar_gz(_add_suid)
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStageStore(Path(tmp) / "stages")
            try:
                rec = store.stage_archive_bytes(suid_tgz, created_by="alice", label="suid-clean")
                blob = store.get_stage_blob_path(rec["stageId"])
                self.assertIsNotNone(blob)
                assert blob is not None
                with tarfile.open(blob, mode="r:gz") as tf:
                    members = tf.getmembers()
                    self.assertEqual(len(members), 1)
                    self.assertEqual(members[0].name, "run.sh")
                    self.assertEqual(members[0].mode & 0o7002, 0)
                    self.assertEqual(members[0].mode, 0o775)
                    self.assertEqual(members[0].uid, 0)
                    self.assertEqual(members[0].gid, 0)
                    self.assertEqual(members[0].mtime, 0)
            finally:
                store.close()

    def test_p0_1_stage_download_server_strict_routes_and_bearer_only_auth(self) -> None:
        import http.client

        with tempfile.TemporaryDirectory() as tmp:
            store = JobStageStore(Path(tmp) / "stages")
            srv = StageDownloadServer(store, host="127.0.0.1", port=0)
            srv.start()
            try:
                self.assertEqual(srv.host, "127.0.0.1")
                self.assertGreater(srv.port, 0)
                self.assertEqual(srv.base_url, f"http://127.0.0.1:{srv.port}")

                rec = store.stage_files([{"path": "m.py", "content": "print('stage-only')\n"}], created_by="alice")
                sid = rec["stageId"]
                tok = store.issue_download_token(sid, ttl_s=600)
                expected_blob = store.get_stage_blob_path(sid).read_bytes()

                spoof_headers = {
                    "X-Forwarded-User": "evil",
                    "X-Forwarded-Groups": "admin",
                    "X-Auth-Request-User": "admin",
                    "X-Auth-Request-Groups": "admin",
                    "Remote-User": "root",
                }

                # Every non-download path MUST return 404 NOT_FOUND regardless of method or proxy headers
                for method, path in (
                    ("GET", "/"),
                    ("GET", "/api/me"),
                    ("GET", "/api/v1/hub/overview"),
                    ("GET", "/events"),
                    ("GET", "/api/plugins/jobs/stages"),
                    ("GET", f"/api/plugins/jobs/stages/{sid}"),
                    ("POST", "/mcp"),
                    ("GET", "/api/plugins/jobs/stages/not-a-sha/download"),
                ):
                    with self.subTest(method=method, path=path):
                        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5.0)
                        try:
                            conn.request(method, path, body=b"{}" if method == "POST" else None, headers=spoof_headers)
                            resp = conn.getresponse()
                            body = json.loads(resp.read())
                            self.assertEqual(resp.status, 404, body)
                            self.assertEqual(body["errorDetail"]["code"], "NOT_FOUND")
                        finally:
                            conn.close()

                # Missing token, query-string ?token=, and bad Bearer token MUST return 401
                for path, hdrs in (
                    (f"/api/plugins/jobs/stages/{sid}/download", spoof_headers),
                    (f"/api/plugins/jobs/stages/{sid}/download?token={tok}", spoof_headers),
                    (f"/api/plugins/jobs/stages/{sid}/download", {**spoof_headers, "Authorization": "Bearer wrong"}),
                    (
                        f"/api/plugins/jobs/stages/{sid}/download",
                        {**spoof_headers, "Authorization": f"Bearer {tok[:-1]}{'0' if tok[-1] != '0' else '1'}"},
                    ),
                ):
                    with self.subTest(unauth_path=path):
                        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5.0)
                        try:
                            conn.request("GET", path, headers=hdrs)
                            resp = conn.getresponse()
                            resp.read()
                            self.assertEqual(resp.status, 401)
                        finally:
                            conn.close()

                # Valid HMAC Bearer token succeeds on HEAD and GET with exact tarball & SHA-256 header
                for method in ("HEAD", "GET"):
                    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5.0)
                    try:
                        conn.request(
                            method,
                            f"/api/plugins/jobs/stages/{sid}/download",
                            headers={"Authorization": f"Bearer {tok}"},
                        )
                        resp = conn.getresponse()
                        data = resp.read()
                        self.assertEqual(resp.status, 200)
                        self.assertEqual(resp.getheader("X-REXP-Stage-Sha256"), sid)
                        if method == "HEAD":
                            self.assertEqual(data, b"")
                        else:
                            self.assertEqual(data, expected_blob)
                    finally:
                        conn.close()
            finally:
                srv.stop()
                store.close()

    def test_hmac_download_token_scope_tamper_expiry_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stage_dir = Path(tmp) / "stages"
            store = JobStageStore(stage_dir)
            try:
                rec = store.stage_files([{"path": "hello.txt", "content": "world"}], created_by="tester")
                sid = rec["stageId"]
                other_sid = ("f" if sid[0] != "f" else "0") + sid[1:]

                token = store.issue_download_token(sid, ttl_s=120)
                parts = token.split(".")
                self.assertEqual(len(parts), 3)
                self.assertEqual(parts[0], sid)
                self.assertTrue(parts[1].isdigit())
                self.assertEqual(len(parts[2]), 64)

                # Valid for exact stage_id
                self.assertTrue(store.verify_download_token(token, sid))
                # Wrong stage_id rejected
                self.assertFalse(store.verify_download_token(token, other_sid))
                # Tampered MAC rejected
                flipped_last = "0" if parts[2][-1] != "0" else "1"
                tampered_mac = f"{parts[0]}.{parts[1]}.{parts[2][:-1]}{flipped_last}"
                self.assertFalse(store.verify_download_token(tampered_mac, sid))
                # Tampered expiry rejected
                tampered_exp = f"{parts[0]}.{int(parts[1]) + 3600}.{parts[2]}"
                self.assertFalse(store.verify_download_token(tampered_exp, sid))
                # Malformed tokens rejected
                for bad in ("", "abc", f"{sid}.notnum.{parts[2]}", f"{sid}.{parts[1]}.short"):
                    self.assertFalse(store.verify_download_token(bad, sid))
                # Expired token rejected deterministically
                self.assertFalse(store.verify_download_token(token, sid, now=int(parts[1]) + 1))
            finally:
                store.close()

            # Re-open store from same dir: persisted `.stage_hmac_key` still verifies token
            raw_key = (stage_dir / ".stage_hmac_key").read_bytes()
            self.assertEqual(len(raw_key), 32)
            store2 = JobStageStore(stage_dir)
            try:
                self.assertTrue(store2.verify_download_token(token, sid))
            finally:
                store2.close()

            # Binary-safe key persistence across 25 random keys (catches Windows O_TEXT 0x0a -> 0x0d0a mangling)
            for idx in range(25):
                sub_dir = Path(tmp) / f"key_bin_{idx}"
                s1 = JobStageStore(sub_dir)
                try:
                    t1 = s1.issue_download_token(sid, ttl_s=120)
                finally:
                    s1.close()
                self.assertEqual(len((sub_dir / ".stage_hmac_key").read_bytes()), 32)
                s2 = JobStageStore(sub_dir)
                try:
                    self.assertTrue(s2.verify_download_token(t1, sid))
                finally:
                    s2.close()

    def test_same_fs_tmp_dir_and_concurrent_upload_toctou_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stage_dir = Path(tmp) / "stages"
            store_a = JobStageStore(stage_dir)
            store_b = JobStageStore(stage_dir)
            try:
                self.assertEqual(store_a.tmp_dir, stage_dir / ".tmp")
                self.assertTrue(store_a.tmp_dir.is_dir())

                raw_archive, _ = build_deterministic_tar_gz(
                    [{"path": "worker.py", "content": "print('race')\n"}]
                )
                expected_sha = hashlib.sha256(raw_archive).hexdigest()

                barrier = threading.Barrier(6)
                results: list[dict] = []
                errors: list[BaseException] = []
                res_lock = threading.Lock()

                def _upload(idx: int) -> None:
                    try:
                        barrier.wait(timeout=5.0)
                        target_store = store_a if idx % 2 == 0 else store_b
                        rec = target_store.stage_archive_bytes(
                            raw_archive,
                            created_by=f"user-{idx}",
                            label=f"race-{idx}",
                        )
                        with res_lock:
                            results.append(rec)
                    except BaseException as exc:
                        with res_lock:
                            errors.append(exc)

                threads = [threading.Thread(target=_upload, args=(i,)) for i in range(6)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=15.0)

                self.assertEqual(errors, [], msg=f"Concurrent uploads failed: {errors}")
                self.assertEqual(len(results), 6)
                self.assertTrue(all(r["stageId"] == expected_sha for r in results))
                # Exactly one first writer (deduplicated=False), remaining 5 deduplicated=True
                non_dedup = [r for r in results if not r["deduplicated"]]
                dedup = [r for r in results if r["deduplicated"]]
                self.assertEqual(len(non_dedup), 1)
                self.assertEqual(len(dedup), 5)

                # No stray temp files remain in `.tmp` or `blobs`
                self.assertEqual(list(store_a.tmp_dir.iterdir()), [])
                blob = store_a.get_stage_blob_path(expected_sha)
                self.assertIsNotNone(blob)
                assert blob is not None
                self.assertEqual(hashlib.sha256(blob.read_bytes()).hexdigest(), expected_sha)
            finally:
                store_a.close()
                store_b.close()

    def test_stage_exists_refresh_and_job_ref_pinning_protects_pending_jobs_from_gc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stage_dir = Path(tmp) / "stages"
            store = JobStageStore(stage_dir, default_ttl_s=120)
            try:
                rec = store.stage_files(
                    [{"path": "train.py", "content": "print('pinned')\n"}],
                    created_by="researcher",
                    ttl_s=120,
                )
                sid = rec["stageId"]
                orig_exp = rec["expiresAt"]

                # stage_exists returns False for invalid / unknown ids
                self.assertFalse(store.stage_exists("not-a-sha256"))
                self.assertFalse(store.stage_exists("0" * 64))

                # stage_exists returns True and refreshes expires_at on hit
                self.assertTrue(store.stage_exists(sid, extend_ttl_s=600))
                refreshed = store.get_stage(sid)
                self.assertIsNotNone(refreshed)
                assert refreshed is not None
                self.assertGreaterEqual(refreshed["expiresAt"], orig_exp + 400)

                # Pin stage to two pending jobs
                self.assertFalse(store.pin_stage_for_job("0" * 64, "slurm-999"))
                self.assertTrue(store.pin_stage_for_job(sid, "slurm-101"))
                self.assertTrue(store.pin_stage_for_job(sid, "slurm-102"))
                self.assertEqual(store.list_pinned_jobs(sid), ["slurm-101", "slurm-102"])

                # Past TTL, but slurm-101 is still active/pending -> GC MUST NOT delete stage!
                past_ttl = refreshed["expiresAt"] + 3600
                removed = store.cleanup_expired(now=past_ttl, active_job_ids={"slurm-101"})
                self.assertEqual(removed, 0)
                # Completed job slurm-102 ref was pruned while slurm-101 stays pinned
                self.assertEqual(store.list_pinned_jobs(sid), ["slurm-101"])
                # Pinned stage remains downloadable even after nominal expires_at (no 404 when job starts)
                self.assertIsNotNone(store.get_stage_blob_path(sid))
                self.assertIsNotNone(store.get_stage(sid))

                # When active_job_ids is None, fresh ref still protects stage within max_ref_retention_s
                removed_none = store.cleanup_expired(now=past_ttl, active_job_ids=None, max_ref_retention_s=86400 * 30)
                self.assertEqual(removed_none, 0)

                # Unpin job -> now expired stage is cleanly garbage-collected
                self.assertEqual(store.unpin_job("slurm-101"), 1)
                self.assertEqual(store.unpin_job("slurm-101"), 0)
                self.assertEqual(store.list_pinned_jobs(sid), [])

                removed_after_unpin = store.cleanup_expired(now=past_ttl, active_job_ids=set())
                self.assertEqual(removed_after_unpin, 1)
                self.assertIsNone(store.get_stage(sid, include_expired=True))
                self.assertIsNone(store.get_stage_blob_path(sid))
            finally:
                store.close()


class TestStagedJobBootstrapCommand(unittest.TestCase):
    def test_bootstrap_script_structure_and_posix_syntax(self) -> None:
        sid = "a" * 64
        script_auto = build_staged_job_command(user_command="echo hello_world", stage_id=sid)
        script_explicit = build_staged_job_command(
            user_command="sh ./run.sh",
            stage_id=sid,
            stage_target_dir="/root/autodl-tmp/custom-work",
        )

        # Must save/restore original umask around umask 077, private dir verification, mktemp -d workdir, private copy re-verify, curl -K -
        self.assertTrue(script_auto.startswith('_rexp_orig_umask="$(umask)"\numask 077\n'))
        self.assertIn('umask "$_rexp_orig_umask"', script_auto)
        self.assertIn("_rexp_verify_private_dir()", script_auto)
        self.assertIn('mkdir -m 0700 -p "$_rexp_cache_dir"', script_auto)
        self.assertIn('mktemp -d "${_rexp_work_base}/rexp-job-', script_auto)
        self.assertIn('_rexp_private_tgz="$(mktemp "${_rexp_work_dir}/.rexp-stage-unpack.XXXXXX")"', script_auto)
        self.assertIn('tar -xzf "$_rexp_private_tgz" -C "$_rexp_work_dir"', script_auto)
        self.assertIn("curl -fsSL", script_auto)
        self.assertIn("-K -", script_auto)
        self.assertIn("Authorization: Bearer", script_auto)
        self.assertNotIn("Authorization: Bearer $REXP_STAGE_TOKEN", script_auto)
        self.assertIn("unset REXP_STAGE_TOKEN", script_auto)
        self.assertIn('export REXP_STAGED_DIR="$_rexp_work_dir"', script_auto)
        self.assertIn("/root/autodl-tmp/rexp-users/", script_auto)
        self.assertIn("command -v flock", script_auto)
        self.assertIn('( flock 9 || exit 1; _rexp_ensure_cached ) 9>"$_rexp_lock_file"', script_auto)
        self.assertIn("unset -f _rexp_ensure_cached", script_auto)
        self.assertNotIn("python3", script_auto)
        self.assertIn("_rexp_work_dir=/root/autodl-tmp/custom-work", script_explicit)
        script_spaced = build_staged_job_command(
            user_command="sh ./run.sh",
            stage_id=sid,
            stage_target_dir="/root/autodl-tmp/my work",
        )
        self.assertIn("_rexp_work_dir='/root/autodl-tmp/my work'", script_spaced)

        # Reject invalid user_command
        with self.assertRaises(JobStageError):
            build_staged_job_command(user_command="   ", stage_id=sid)

        bash_bin = shutil.which("bash")
        if bash_bin:
            for name, script in (("auto", script_auto), ("explicit", script_explicit)):
                with self.subTest(variant=name):
                    proc = subprocess.run(
                        [bash_bin, "--posix", "-n"],
                        input=script,
                        text=True,
                        capture_output=True,
                        timeout=10,
                    )
                    self.assertEqual(proc.returncode, 0, msg=f"bash -n failed: {proc.stderr}")

    @unittest.skipUnless(os.name == "posix", "Live /bin/sh + curl + tar + sha256sum execution runs on POSIX")
    def test_bootstrap_end_to_end_pull_cache_hit_tamper_and_auth_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            store = JobStageStore(tmp_path / "stages")
            rec = store.stage_files(
                [
                    {"path": "run.sh", "content": "#!/bin/sh\ncat data/msg.txt\n", "mode": "0755"},
                    {"path": "data/msg.txt", "content": "STAGED_OK_42\n"},
                ],
                created_by="e2e",
            )
            stage_id = rec["stageId"]
            token = store.issue_download_token(stage_id, ttl_s=600)
            blob_bytes = store.get_stage_blob_path(stage_id).read_bytes()

            state = {"downloads": 0, "tamper": False, "last_auth": "", "delay_s": 0.0}
            state_lock = threading.Lock()

            class StageHandler(BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args) -> None:  # noqa: A002
                    return

                def do_GET(self) -> None:
                    expected_path = f"/api/plugins/jobs/stages/{stage_id}/download"
                    if self.path != expected_path:
                        self.send_response(404)
                        self.end_headers()
                        return
                    auth = self.headers.get("Authorization", "")
                    with state_lock:
                        state["last_auth"] = auth
                    if not auth.startswith("Bearer ") or not store.verify_download_token(auth[7:], stage_id):
                        self.send_response(401)
                        self.end_headers()
                        return
                    with state_lock:
                        delay = float(state["delay_s"])
                        state["downloads"] += 1
                        tamper = bool(state["tamper"])
                    if delay > 0:
                        time.sleep(delay)
                    payload = b"CORRUPTED_PAYLOAD" if tamper else blob_bytes
                    self.send_response(200)
                    self.send_header("Content-Type", "application/gzip")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

            server = ThreadingHTTPServer(("127.0.0.1", 0), StageHandler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            try:
                cache_tmp = tmp_path / "node_tmp"
                cache_tmp.mkdir()
                home_1 = cache_tmp / "home"
                home_1.mkdir()
                work_dir_1 = tmp_path / "work_1"
                script_1 = build_staged_job_command(
                    user_command='printf "TOKEN=%s|DIR=%s|MSG=%s\\n" "${REXP_STAGE_TOKEN:-UNSET}" "$REXP_STAGED_DIR" "$(sh ./run.sh)"',
                    stage_id=stage_id,
                    stage_target_dir=str(work_dir_1),
                )

                env_base = os.environ.copy()
                env_base["HOME"] = str(home_1)
                env_base["TMPDIR"] = str(cache_tmp)
                env_base["USER"] = "stageuser"
                env_base["REXP_STAGE_URLS"] = f"http://127.0.0.1:1, http://127.0.0.1:{port}/"
                env_base["REXP_STAGE_TOKEN"] = token
                env_base["REXP_STAGE_SHA256"] = stage_id

                # 1. Cold cache miss -> fallback from dead URL to live server, downloads once, verifies, extracts, unsets token
                res1 = subprocess.run(
                    ["/bin/sh", "-c", script_1],
                    env=env_base,
                    text=True,
                    capture_output=True,
                    timeout=30,
                )
                self.assertEqual(res1.returncode, 0, msg=f"stderr={res1.stderr}")
                self.assertEqual(state["downloads"], 1)
                self.assertEqual(state["last_auth"], f"Bearer {token}")
                self.assertIn(f"TOKEN=UNSET|DIR={work_dir_1}|MSG=STAGED_OK_42", res1.stdout)
                cache_dir_1 = home_1 / ".cache" / "rexp-stages"
                self.assertEqual(os.stat(cache_dir_1).st_mode & 0o777, 0o700)

                # 1b. Default auto workdir uses atomic 0700 mktemp -d (P0-3)
                script_auto_wd = build_staged_job_command(
                    user_command='printf "%s\\n" "$REXP_STAGED_DIR"',
                    stage_id=stage_id,
                )
                res_auto = subprocess.run(
                    ["/bin/sh", "-c", script_auto_wd],
                    env=env_base,
                    text=True,
                    capture_output=True,
                    timeout=30,
                )
                self.assertEqual(res_auto.returncode, 0, msg=f"stderr={res_auto.stderr}")
                created_wd = Path(res_auto.stdout.strip())
                self.assertTrue(created_wd.is_dir())
                self.assertEqual(os.stat(created_wd).st_mode & 0o777, 0o700)

                # 2. Warm cache hit -> zero network transfer (downloads stays 1) even if Hub URL is unreachable
                work_dir_2 = tmp_path / "work_2"
                script_2 = build_staged_job_command(
                    user_command="sh ./run.sh",
                    stage_id=stage_id,
                    stage_target_dir=str(work_dir_2),
                )
                env_cached = dict(env_base)
                env_cached["REXP_STAGE_URLS"] = "http://127.0.0.1:1"
                res2 = subprocess.run(
                    ["/bin/sh", "-c", script_2],
                    env=env_cached,
                    text=True,
                    capture_output=True,
                    timeout=30,
                )
                self.assertEqual(res2.returncode, 0, msg=f"stderr={res2.stderr}")
                self.assertEqual(state["downloads"], 1)
                self.assertEqual(res2.stdout.strip(), "STAGED_OK_42")

                # 3. Tampered archive -> SHA-256 mismatch -> fails closed exit 1, user command never executes
                tamper_tmp = tmp_path / "tamper_tmp"
                tamper_tmp.mkdir()
                (tamper_tmp / "home").mkdir()
                state["tamper"] = True
                env_tamper = dict(env_base)
                env_tamper["HOME"] = str(tamper_tmp / "home")
                env_tamper["TMPDIR"] = str(tamper_tmp)
                env_tamper["REXP_STAGE_URLS"] = f"http://127.0.0.1:{port}"
                script_tamper = build_staged_job_command(
                    user_command="echo SHOULD_NOT_RUN",
                    stage_id=stage_id,
                    stage_target_dir=str(tmp_path / "work_tamper"),
                )
                res3 = subprocess.run(
                    ["/bin/sh", "-c", script_tamper],
                    env=env_tamper,
                    text=True,
                    capture_output=True,
                    timeout=30,
                )
                self.assertNotEqual(res3.returncode, 0)
                self.assertNotIn("SHOULD_NOT_RUN", res3.stdout)
                self.assertIn("SHA-256 mismatch", res3.stderr)

                # 4. Unauthorized 401 -> fails closed exit 1
                state["tamper"] = False
                auth_tmp = tmp_path / "auth_tmp"
                auth_tmp.mkdir()
                (auth_tmp / "home").mkdir()
                env_bad_tok = dict(env_base)
                env_bad_tok["HOME"] = str(auth_tmp / "home")
                env_bad_tok["TMPDIR"] = str(auth_tmp)
                env_bad_tok["REXP_STAGE_URLS"] = f"http://127.0.0.1:{port}"
                env_bad_tok["REXP_STAGE_TOKEN"] = f"{stage_id}.9999999999.{'0' * 64}"
                res4 = subprocess.run(
                    ["/bin/sh", "-c", script_tamper],
                    env=env_bad_tok,
                    text=True,
                    capture_output=True,
                    timeout=30,
                )
                self.assertNotEqual(res4.returncode, 0)
                self.assertNotIn("SHOULD_NOT_RUN", res4.stdout)

                # 4b. P0-3 fail-closed: pre-created 0777 cache dir MUST abort before running user command!
                hijack_tmp = tmp_path / "hijack_tmp"
                hijack_tmp.mkdir()
                bad_cache = hijack_tmp / ".rexp-stage-cache-stageuser"
                bad_cache.mkdir()
                os.chmod(bad_cache, 0o777)
                env_hijack = dict(env_base)
                env_hijack["HOME"] = ""
                env_hijack["TMPDIR"] = str(hijack_tmp)
                env_hijack["REXP_STAGE_URLS"] = f"http://127.0.0.1:{port}"
                res_bad_mode = subprocess.run(
                    ["/bin/sh", "-c", script_tamper],
                    env=env_hijack,
                    text=True,
                    capture_output=True,
                    timeout=30,
                )
                self.assertNotEqual(res_bad_mode.returncode, 0)
                self.assertNotIn("SHOULD_NOT_RUN", res_bad_mode.stdout)
                self.assertIn("0700", res_bad_mode.stderr)

                # 4c. P0-3 fail-closed: symlinked lock path inside 0700 cache dir MUST abort!
                sym_tmp = tmp_path / "sym_tmp"
                sym_tmp.mkdir()
                sym_cache = sym_tmp / ".rexp-stage-cache-stageuser"
                sym_cache.mkdir(mode=0o700)
                os.chmod(sym_cache, 0o700)
                victim_file = sym_tmp / "victim.txt"
                victim_file.write_text("DO_NOT_TRUNCATE\n", encoding="utf-8")
                os.symlink(str(victim_file), str(sym_cache / f"{stage_id}.tar.gz.lock"))
                env_sym = dict(env_base)
                env_sym["HOME"] = ""
                env_sym["TMPDIR"] = str(sym_tmp)
                env_sym["REXP_STAGE_URLS"] = f"http://127.0.0.1:{port}"
                res_sym = subprocess.run(
                    ["/bin/sh", "-c", script_tamper],
                    env=env_sym,
                    text=True,
                    capture_output=True,
                    timeout=30,
                )
                self.assertNotEqual(res_sym.returncode, 0)
                self.assertNotIn("SHOULD_NOT_RUN", res_sym.stdout)
                self.assertEqual(victim_file.read_text(encoding="utf-8"), "DO_NOT_TRUNCATE\n")

                # 5. Concurrent cold start on same node: flock serializes downloads so 4 siblings perform only 1 HTTP fetch
                if shutil.which("flock"):
                    race_tmp = tmp_path / "race_tmp"
                    race_tmp.mkdir()
                    (race_tmp / "home").mkdir()
                    with state_lock:
                        before_downloads = state["downloads"]
                        state["delay_s"] = 0.25
                    try:
                        procs = []
                        for idx in range(4):
                            wdir = tmp_path / f"work_race_{idx}"
                            sc = build_staged_job_command(
                                user_command="sh ./run.sh",
                                stage_id=stage_id,
                                stage_target_dir=str(wdir),
                            )
                            env_r = dict(env_base)
                            env_r["HOME"] = str(race_tmp / "home")
                            env_r["TMPDIR"] = str(race_tmp)
                            env_r["REXP_STAGE_URLS"] = f"http://127.0.0.1:{port}"
                            procs.append(
                                subprocess.Popen(
                                    ["/bin/sh", "-c", sc],
                                    env=env_r,
                                    text=True,
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE,
                                )
                            )
                        for p in procs:
                            out, err = p.communicate(timeout=30)
                            self.assertEqual(p.returncode, 0, msg=f"stderr={err}")
                            self.assertEqual(out.strip(), "STAGED_OK_42")
                        with state_lock:
                            self.assertEqual(state["downloads"] - before_downloads, 1)
                    finally:
                        with state_lock:
                            state["delay_s"] = 0.0
            finally:
                server.shutdown()
                server.server_close()
                store.close()


class TestHubClientAndStdioMcpJobStaging(unittest.TestCase):
    """Real HTTP server + JobStageStore tests for HubClient staging methods & stdio MCP 27th tool."""

    def test_hub_client_and_stdio_mcp_stage_dedup_stream_list_delete_and_submit_job(self) -> None:
        import asyncio
        from rexp.hub.client import HubClient, HubClientError
        from rexp.hub.mcp import build_hub_mcp

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            store = JobStageStore(tmp_path / "stages")
            stats = {"post_binary": 0, "post_json": 0, "head_calls": 0, "last_submit": None}

            class StagingServerHandler(BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args) -> None:  # noqa: A002
                    return

                def _send_json(self, status: int, payload: dict) -> None:
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

                def do_HEAD(self) -> None:
                    stats["head_calls"] += 1
                    if self.headers.get("Authorization") != "Bearer secret-tok":
                        self.send_response(401)
                        self.end_headers()
                        return
                    if self.path.startswith("/api/plugins/jobs/stages/"):
                        sid = self.path.rsplit("/", 1)[-1]
                        if store.stage_exists(sid):
                            self.send_response(200)
                            self.send_header("X-REXP-Stage-Sha256", sid)
                            self.end_headers()
                            return
                    self.send_response(404)
                    self.end_headers()

                def do_GET(self) -> None:
                    if self.path == "/api/plugins/jobs/stages":
                        self._send_json(200, {"ok": True, "stages": store.list_stages()})
                        return
                    if self.path.startswith("/api/plugins/jobs/stages/"):
                        sid = self.path.rsplit("/", 1)[-1]
                        st = store.get_stage(sid)
                        if st is None:
                            self._send_json(404, {"error": "Stage not found"})
                            return
                        self._send_json(200, {"ok": True, "exists": True, "stage": st})
                        return
                    self._send_json(404, {"error": "Not found"})

                def do_POST(self) -> None:
                    clen = int(self.headers.get("Content-Length") or "0")
                    body = self.rfile.read(clen) if clen > 0 else b""
                    if self.path == "/api/plugins/jobs/stage":
                        ctype = (self.headers.get("Content-Type") or "").lower()
                        if ctype.startswith("application/gzip"):
                            stats["post_binary"] += 1
                            exp_sha = self.headers.get("X-REXP-Stage-Sha256") or ""
                            lbl = self.headers.get("X-REXP-Stage-Label") or ""
                            ttl_raw = self.headers.get("X-REXP-Stage-TTL")
                            rec = store.stage_archive_bytes(
                                body,
                                created_by="client-test",
                                label=lbl,
                                expected_sha256=exp_sha,
                                ttl_s=int(ttl_raw) if ttl_raw else None,
                            )
                            self._send_json(200, {"ok": True, **rec})
                            return
                        stats["post_json"] += 1
                        payload = json.loads(body.decode("utf-8"))
                        rec = store.stage_files(
                            payload.get("files") or [],
                            created_by="client-test",
                            label=str(payload.get("label") or ""),
                            ttl_s=payload.get("ttlSeconds"),
                        )
                        self._send_json(200, {"ok": True, **rec})
                        return
                    if self.path == "/api/plugins/jobs/submit":
                        payload = json.loads(body.decode("utf-8"))
                        stats["last_submit"] = payload
                        self._send_json(200, {"ok": True, "jobId": "slurm-4242", "stageId": payload.get("stageId")})
                        return
                    self._send_json(404, {"error": "Not found"})

                def do_DELETE(self) -> None:
                    if self.path.startswith("/api/plugins/jobs/stages/"):
                        sid = self.path.rsplit("/", 1)[-1]
                        deleted = store.delete_stage(sid)
                        self._send_json(200, {"ok": True, "stageId": sid, "deleted": deleted})
                        return
                    self._send_json(404, {"error": "Not found"})

            srv = ThreadingHTTPServer(("127.0.0.1", 0), StagingServerHandler)
            port = srv.server_address[1]
            base_url = f"http://127.0.0.1:{port}"
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                cli = HubClient(base_url=base_url, token="secret-tok")

                # 1. HEAD stage_exists (404 -> False, 401 -> raises HubClientError)
                self.assertFalse(cli.slurm_stage_exists("0" * 64))
                bad_auth_cli = HubClient(base_url=base_url, token="wrong")
                with self.assertRaises(HubClientError) as err401:
                    bad_auth_cli.slurm_stage_exists("0" * 64)
                self.assertEqual(err401.exception.status, 401)

                # 2. JSON slurm_stage_files
                res_json = cli.slurm_stage_files(
                    [{"path": "train.py", "content": "print('hi')\n"}],
                    label="json-exp",
                    ttl_seconds=3600,
                )
                self.assertTrue(res_json["ok"])
                self.assertFalse(res_json["deduplicated"])
                self.assertEqual(stats["post_json"], 1)
                self.assertTrue(cli.slurm_stage_exists(res_json["stageId"]))

                # 3. Binary streaming archive upload from Path + 0-byte dedup skip on second call
                raw_tgz, _ = build_deterministic_tar_gz([{"path": "run.sh", "content": "echo ok\n", "mode": "0755"}])
                tgz_sha = hashlib.sha256(raw_tgz).hexdigest()
                tgz_file = tmp_path / "bundle.tar.gz"
                tgz_file.write_bytes(raw_tgz)

                res_arch1 = cli.slurm_stage_archive(tgz_file, label="stream-exp", ttl_seconds=7200)
                self.assertEqual(res_arch1["stageId"], tgz_sha)
                self.assertFalse(res_arch1["deduplicated"])
                self.assertEqual(stats["post_binary"], 1)

                # Second call hits GET pre-check -> 0 bytes uploaded!
                res_arch2 = cli.slurm_stage_archive(tgz_file, label="stream-exp", check_exists_first=True)
                self.assertEqual(res_arch2["stageId"], tgz_sha)
                self.assertTrue(res_arch2["deduplicated"])
                self.assertEqual(stats["post_binary"], 1)

                # 4. slurm_stage_path (respects .gitignore + 0-byte dedup on repeat)
                proj_dir = tmp_path / "proj"
                proj_dir.mkdir()
                (proj_dir / ".gitignore").write_text("*.tmp\n", encoding="utf-8")
                (proj_dir / "main.py").write_text("x = 1\n", encoding="utf-8")
                (proj_dir / "ignore.tmp").write_text("noise\n", encoding="utf-8")

                res_path1 = cli.slurm_stage_path(proj_dir, label="proj-1")
                self.assertFalse(res_path1["deduplicated"])
                self.assertEqual(stats["post_binary"], 2)
                self.assertNotIn("ignore.tmp", [f["path"] for f in res_path1["files"]])

                res_path2 = cli.slurm_stage_path(proj_dir, label="proj-1")
                self.assertTrue(res_path2["deduplicated"])
                self.assertEqual(res_path2["stageId"], res_path1["stageId"])
                self.assertEqual(stats["post_binary"], 2)

                # 5. slurm_list_stages & slurm_delete_stage
                listed = cli.slurm_list_stages()
                self.assertEqual(len(listed["stages"]), 3)
                del_res = cli.slurm_delete_stage(tgz_sha)
                self.assertTrue(del_res["deleted"])
                self.assertFalse(cli.slurm_stage_exists(tgz_sha))

                # 6. slurm_submit_job passes stageId, stageTargetDir, inlineFiles
                sub = cli.slurm_submit_job(
                    name="staged-train",
                    command="python main.py",
                    partition="gpu",
                    gpu_count=1,
                    stage_id=res_path1["stageId"],
                    stage_target_dir="/root/autodl-tmp/work-1",
                    inline_files=[{"path": "extra.txt", "content": "ok"}],
                )
                self.assertEqual(sub["jobId"], "slurm-4242")
                self.assertEqual(stats["last_submit"]["stageId"], res_path1["stageId"])
                self.assertEqual(stats["last_submit"]["stageTargetDir"], "/root/autodl-tmp/work-1")
                self.assertEqual(stats["last_submit"]["inlineFiles"], [{"path": "extra.txt", "content": "ok"}])

                # 7. Stdio MCP registers 32 unified tools (including slurm_stage_files & container tools) & routes through HubClient
                stdio_unified = build_hub_mcp(base_url=base_url, include_legacy=False)
                unified_tools = asyncio.run(stdio_unified.list_tools())
                unified_names = {t.name for t in unified_tools}
                self.assertEqual(len(unified_names), 32)
                self.assertIn("slurm_stage_files", unified_names)

                def _call_mcp(tool_name: str, args: dict) -> dict:
                    res = asyncio.run(stdio_unified.call_tool(tool_name, args))
                    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict):
                        return res[1]
                    blocks = res[0] if isinstance(res, tuple) else res
                    return json.loads(blocks[0].text)

                mcp_staged = _call_mcp(
                    "slurm_stage_files",
                    {"files": [{"path": "mcp.py", "content": "print('mcp')\n"}], "label": "mcp-stage", "ttlSeconds": 900},
                )
                self.assertTrue(mcp_staged["ok"])
                mcp_sub = _call_mcp(
                    "slurm_submit_job",
                    {
                        "name": "mcp-staged-job",
                        "command": "python mcp.py",
                        "stage_id": mcp_staged["stageId"],
                        "stage_target_dir": "/root/autodl-tmp/mcp-work",
                        "inline_files": [{"path": "cfg.json", "content": "{}"}],
                    },
                )
                self.assertEqual(mcp_sub["jobId"], "slurm-4242")
                self.assertEqual(stats["last_submit"]["stageId"], mcp_staged["stageId"])
                self.assertEqual(stats["last_submit"]["stageTargetDir"], "/root/autodl-tmp/mcp-work")
                self.assertEqual(stats["last_submit"]["inlineFiles"], [{"path": "cfg.json", "content": "{}"}])
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=3.0)
                store.close()

    def test_p2_2_dedup_hit_backfills_md5_on_pre_m4_cached_stages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStageStore(Path(tmp) / "stages", default_ttl_s=600)
            try:
                content = "print('hello')\r\n"
                expected_md5 = hashlib.md5(content.encode("utf-8")).hexdigest()
                first = store.stage_files(
                    [{"path": "train.py", "content": content}],
                    created_by="alice",
                    label="pre-m4",
                )
                stage_id = first["stageId"]
                self.assertEqual(first["files"][0]["md5"], expected_md5)

                # Simulate a pre-M4 cached stage row whose files_json lacked `md5`
                legacy_files = [{"path": "train.py", "size": len(content.encode("utf-8")), "sha256": first["files"][0]["sha256"]}]
                store._conn.execute(
                    "UPDATE job_stages SET files_json = ? WHERE stage_id = ?",
                    (json.dumps(legacy_files, separators=(",", ":")), stage_id),
                )
                store._conn.commit()
                before = store.get_stage(stage_id, owner="alice")
                self.assertNotIn("md5", before["files"][0])

                # Branch 1 (fast-path dedup hit): re-staging identical files backfills `md5`!
                dedup1 = store.stage_files(
                    [{"path": "train.py", "content": content}],
                    created_by="alice",
                    label="post-m4",
                )
                self.assertTrue(dedup1["deduplicated"])
                self.assertEqual(dedup1["files"][0]["md5"], expected_md5)
                persisted1 = store.get_stage(stage_id, owner="alice")
                self.assertEqual(persisted1["files"][0]["md5"], expected_md5)

                # Branch 2 (raced INSERT OR IGNORE dedup hit when blob was missing during initial check):
                store._conn.execute(
                    "UPDATE job_stages SET files_json = ? WHERE stage_id = ?",
                    (json.dumps(legacy_files, separators=(",", ":")), stage_id),
                )
                store._conn.commit()
                blob_path = store._blob_path_for(stage_id)
                blob_path.unlink()

                dedup2 = store.stage_files(
                    [{"path": "train.py", "content": content}],
                    created_by="bob",
                    label="raced-post-m4",
                )
                self.assertTrue(dedup2["deduplicated"])
                self.assertEqual(dedup2["files"][0]["md5"], expected_md5)
                persisted2 = store.get_stage(stage_id, owner="bob")
                self.assertEqual(persisted2["files"][0]["md5"], expected_md5)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
