#!/usr/bin/env python3
"""Live real-hardware end-to-end verification suite for a deployed REXP Hub + Slurm + GPU cluster.

Unlike CI mock/unit tests (`tools/live_cluster_test.py` and `tests/`), this script runs against real
production or staging hardware (real Slurm 26.11 controller/slurmd, real NVIDIA/DCU GPUs, real NFS
mounts, real Enroot + Pyxis containers, real cloud providers, real `rexp-preemptd`) with zero
disruption to running user jobs.

Zero private IPs, usernames, or secrets are hardcoded in this file. Pass `--url` and auth via flags
or environment variables (`REXP_HUB_URL`, `REXP_API_KEY`, or `--hub-config` on the Hub host).

Example (on Hub host with forward-auth config):
  python tools/live_hardware_test.py --url http://127.0.0.1:8800 --hub-config /path/to/config.json --user <username> --report-out /tmp/hw-report.json

Example (remote via Bearer API key):
  REXP_API_KEY=rexp_... python tools/live_hardware_test.py --url https://hub.example.com --report-out /tmp/hw-report.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

_RFC1918_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)


class LiveHardwareRunner:
    def __init__(
        self,
        *,
        base_url: str,
        headers: dict[str, str],
        stage_listen_url: str | None = None,
        cpu_node: str | None = None,
        gpu_node: str | None = None,
        gpu_type: str | None = None,
        cloud_node: str | None = None,
        import_image: str = "python:3.12-slim",
        import_name: str = "python-3.12-slim",
        import_dir: str = "/mnt/zone-shared/images",
        skip_import: bool = False,
        check_local_systemd: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = dict(headers)
        self.stage_listen_url = stage_listen_url.rstrip("/") if stage_listen_url else None
        self.cpu_node = cpu_node
        self.gpu_node = gpu_node
        self.gpu_type = gpu_type
        self.cloud_node = cloud_node
        self.import_image = import_image
        self.import_name = import_name
        self.import_dir = import_dir
        self.skip_import = skip_import
        self.check_local_systemd = check_local_systemd
        self.report: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "checks": {},
            "allOk": False,
        }
        self._mcp_req_id = 0

    def http_req(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        extra_hdrs: dict[str, str] | None = None,
        timeout: float = 60.0,
        base_override: str | None = None,
    ) -> tuple[int, dict[str, str], Any, float]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        h = dict(self.headers)
        if data is not None:
            h["Content-Type"] = "application/json"
        if extra_hdrs:
            h.update(extra_hdrs)
        url = (base_override or self.base_url) + path
        req = urllib.request.Request(url, data=data, headers=h, method=method)
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
                dt = round((time.monotonic() - t0) * 1000.0, 1)
                try:
                    parsed: Any = json.loads(raw)
                except Exception:
                    parsed = raw
                return resp.status, dict(resp.headers), parsed, dt
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            dt = round((time.monotonic() - t0) * 1000.0, 1)
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = raw
            return exc.code, dict(exc.headers), parsed, dt

    def mcp_call(
        self,
        sess_id: str | None,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float = 90.0,
    ) -> tuple[int, str | None, Any, float]:
        self._mcp_req_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": self._mcp_req_id, "method": method}
        if params is not None:
            payload["params"] = params
        extra = {"Accept": "application/json, text/event-stream"}
        if sess_id:
            extra["Mcp-Session-Id"] = sess_id
        st, rh, body, dt = self.http_req("POST", "/mcp", payload, extra_hdrs=extra, timeout=timeout)
        if isinstance(body, str) and "data:" in body:
            for line in body.splitlines():
                if line.startswith("data:"):
                    try:
                        body = json.loads(line[5:].strip())
                        break
                    except Exception:
                        pass
        sid = rh.get("Mcp-Session-Id") or rh.get("mcp-session-id") or sess_id
        return st, sid, body, dt

    def wait_job(self, job_id: str, *, timeout_s: float = 180.0) -> tuple[str, dict[str, Any] | None]:
        # Prefer the real Hub /api/plugins/jobs/wait endpoint (also exercises wait feature!)
        st, _, res, _ = self.http_req(
            "POST",
            "/api/plugins/jobs/wait",
            {"jobIds": [str(job_id)], "mode": "all", "timeoutSeconds": min(int(timeout_s), 180)},
            timeout=min(timeout_s + 15.0, 200.0),
        )
        if st == 200 and isinstance(res, dict):
            jobs = res.get("completed") or res.get("jobs") or []
            for j in jobs:
                if isinstance(j, dict) and str(j.get("jobId") or j.get("id")) == str(job_id):
                    state = str(j.get("state") or "")
                    if state.upper() in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL"):
                        return state, j
        # Fallback poll if wait returned early
        deadline = time.time() + min(timeout_s, 90.0)
        last_state = ""
        while time.time() < deadline:
            _, _, lst, _ = self.http_req("GET", "/api/plugins/jobs/list")
            found = None
            for j in (lst.get("jobs") or []) if isinstance(lst, dict) else []:
                if str(j.get("jobId") or j.get("id")) == str(job_id):
                    found = j
                    break
            if found:
                last_state = str(found.get("state") or "")
                if last_state.upper() in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL"):
                    return last_state, found
            else:
                _, _, hist, _ = self.http_req("GET", "/api/plugins/jobs/history?limit=40")
                for j in (hist.get("jobs") or hist.get("history") or []) if isinstance(hist, dict) else []:
                    if str(j.get("jobId") or j.get("id")) == str(job_id):
                        last_state = str(j.get("state") or "")
                        if last_state.upper() in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL"):
                            return last_state, j
            time.sleep(2.0)
        return f"TIMEOUT({last_state})", None

    def read_job_log(self, job_id: str, lines: int = 40) -> tuple[int, str, dict[str, Any] | None]:
        st, _, body, _ = self.http_req("GET", f"/api/plugins/jobs/{urllib.parse.quote(str(job_id))}/logs?lines={lines}")
        if isinstance(body, dict):
            return st, str(body.get("content") or body.get("text") or ""), body
        return st, str(body), None

    def record(self, name: str, data: dict[str, Any]) -> None:
        self.report["checks"][name] = data
        status = "PASS" if data.get("ok") else "FAIL"
        summary = {k: v for k, v in data.items() if k not in ("log", "logTail", "raw")}
        print(f"[{status}] {name}: {json.dumps(summary, ensure_ascii=False)}", flush=True)
        if not data.get("ok"):
            for extra_k in ("log", "logTail", "error"):
                if data.get(extra_k):
                    print(f"       {extra_k}: {str(data[extra_k])[-350:]}", flush=True)

    def run_all(self) -> bool:
        created_tmp_dirs: list[str] = []
        try:
            return self._run_all_impl(created_tmp_dirs)
        finally:
            for td in created_tmp_dirs:
                try:
                    if td.startswith("/tmp/rexp_hw_"):
                        shutil.rmtree(td, ignore_errors=True)
                except OSError:
                    pass
            for leftover in glob.glob("/tmp/rexp_hw_*"):
                try:
                    if os.path.isdir(leftover) and not os.path.islink(leftover):
                        shutil.rmtree(leftover, ignore_errors=True)
                except OSError:
                    pass

    def _run_all_impl(self, created_tmp_dirs: list[str]) -> bool:
        # 1. Core Hub, Auth, Plugins, StageDownloadServer Isolation
        st_spa, _, spa_body, dt_spa = self.http_req("GET", "/")
        st_hz, _, hz_body, _ = self.http_req("GET", "/api/healthz")
        st_me, _, me_body, _ = self.http_req("GET", "/api/me")
        st_pl, _, pl_body, _ = self.http_req("GET", "/api/plugins")
        stage_iso_ok = True
        stage_iso_codes: dict[str, int] = {}
        if self.stage_listen_url:
            for iso_path in ("/api/me", "/mcp"):
                st_iso, _, _, _ = self.http_req("GET", iso_path, base_override=self.stage_listen_url, timeout=10.0)
                stage_iso_codes[iso_path] = st_iso
                if st_iso != 404:
                    stage_iso_ok = False
        self.record(
            "01_hub_core_and_isolation",
            {
                "ok": (
                    st_spa == 200
                    and "<html" in str(spa_body).lower()
                    and st_hz == 200
                    and st_me == 200
                    and st_pl == 200
                    and stage_iso_ok
                ),
                "spaStatus": st_spa,
                "spaMs": dt_spa,
                "healthzStatus": st_hz,
                "user": (me_body.get("user") or {}).get("id") if isinstance(me_body, dict) else None,
                "role": (me_body.get("user") or {}).get("role") if isinstance(me_body, dict) else None,
                "stageIsolation": stage_iso_codes or "skipped",
            },
        )

        # 2. Real GPU Telemetry & Excluded Faulty GPU Protection (with on-demand SSE wake-up if in standby!)
        st_ms, _, ms_body, _ = self.http_req("GET", "/api/plugins/monitor/status")
        st_sn, _, sn_body, dt_sn = self.http_req("GET", "/api/plugins/monitor/snapshot")
        mon_nodes = (sn_body.get("nodes") or []) if isinstance(sn_body, dict) else []

        def _is_mon_online(node: Any) -> bool:
            if not isinstance(node, dict):
                return False
            if node.get("online") is True:
                return True
            return str(node.get("status") or "").strip().lower() in ("running", "online", "idle", "ok")

        online_mon = [n for n in mon_nodes if _is_mon_online(n)]
        woke_on_demand = False
        if not online_mon:
            import threading

            def _open_sse() -> None:
                try:
                    req = urllib.request.Request(self.base_url + "/api/stream", headers=dict(self.headers))
                    with urllib.request.urlopen(req, timeout=8) as r:
                        deadline = time.time() + 5.0
                        while time.time() < deadline:
                            chunk = r.read(256)
                            if not chunk:
                                break
                except Exception:
                    pass

            t_sse = threading.Thread(target=_open_sse, daemon=True)
            t_sse.start()
            for _ in range(8):
                time.sleep(1.0)
                st_sn, _, sn_body, dt_sn = self.http_req("GET", "/api/plugins/monitor/snapshot")
                mon_nodes = (sn_body.get("nodes") or []) if isinstance(sn_body, dict) else []
                online_mon = [n for n in mon_nodes if _is_mon_online(n)]
                if online_mon:
                    woke_on_demand = True
                    break
            t_sse.join(timeout=2.0)
        gpu_total = sum(len(n.get("gpus") or []) for n in mon_nodes if isinstance(n, dict))
        excluded_gpus = [
            f"{n.get('id')}:gpu{g.get('index')}"
            for n in mon_nodes
            if isinstance(n, dict)
            for g in (n.get("gpus") or [])
            if isinstance(g, dict) and g.get("excluded")
        ]
        self.record(
            "02_gpu_monitor_telemetry",
            {
                "ok": st_ms == 200 and st_sn == 200 and len(online_mon) >= 1 and gpu_total >= 1,
                "nodesTotal": len(mon_nodes),
                "nodesOnline": len(online_mon),
                "wokeOnDemand": woke_on_demand,
                "gpusTotal": gpu_total,
                "excludedGpus": excluded_gpus,
                "snapshotMs": dt_sn,
            },
        )

        # 3. Slurm Discovery, Capabilities, Node Env Probes & Running Job Telemetry
        st_js, _, js_body, _ = self.http_req("GET", "/api/plugins/jobs/status")
        st_jn, _, jn_body, _ = self.http_req("GET", "/api/plugins/jobs/nodes")
        st_jc, _, jc_body, _ = self.http_req("GET", "/api/plugins/jobs/capabilities")
        st_jl, _, jl_body, _ = self.http_req("GET", "/api/plugins/jobs/list")
        slurm_nodes = (jn_body.get("nodes") or []) if isinstance(jn_body, dict) else []
        running_jobs = [
            j for j in ((jl_body.get("jobs") or []) if isinstance(jl_body, dict) else [])
            if str(j.get("state") or "").upper() == "RUNNING"
        ]
        raw_gpu_types = jc_body.get("gpuTypes") if isinstance(jc_body, dict) else None
        gpu_type_names: list[str] = []
        if isinstance(raw_gpu_types, dict):
            gpu_type_names = [str(k) for k in raw_gpu_types.keys()]
        elif isinstance(raw_gpu_types, list):
            for gt in raw_gpu_types:
                if isinstance(gt, str):
                    gpu_type_names.append(gt)
                elif isinstance(gt, dict) and (gt.get("name") or gt.get("type")):
                    gpu_type_names.append(str(gt.get("name") or gt.get("type")))
        faulty_gpu_types = [
            gt for gt in gpu_type_names
            if gt.lower().endswith(("_faulty", "_broken", "_disabled"))
        ]
        not_resp = [
            n.get("name") for n in slurm_nodes
            if isinstance(n, dict) and any(
                "NOT_RESPONDING" in str(s).upper() or str(s).endswith("*")
                for s in (n.get("state") if isinstance(n.get("state"), list) else [n.get("state")])
            )
        ]
        self.record(
            "03_slurm_discovery_and_capabilities",
            {
                "ok": st_js == 200 and st_jn == 200 and st_jc == 200 and st_jl == 200 and len(slurm_nodes) >= 1 and not faulty_gpu_types,
                "slurmNodes": len(slurm_nodes),
                "partitions": jc_body.get("partitions") if isinstance(jc_body, dict) else None,
                "gpuTypes": jc_body.get("gpuTypes") if isinstance(jc_body, dict) else None,
                "runningJobs": len(running_jobs),
                "notRespondingNodes": not_resp,
                "faultyTypesLeaked": faulty_gpu_types,
            },
        )

        # Auto-pick bare-metal container nodes & cloud node from live container discovery
        st_ct, _, body_ct, dt_ct = self.http_req("GET", "/api/plugins/jobs/containers?refresh=1", timeout=45.0)
        supported_nodes = list((body_ct.get("supportedNodes") or []) if isinstance(body_ct, dict) else [])
        unsupported_nodes = list((body_ct.get("unsupportedNodes") or []) if isinstance(body_ct, dict) else [])
        unknown_nodes = list((body_ct.get("unknownNodes") or []) if isinstance(body_ct, dict) else [])
        sqsh_expected = f"{self.import_dir.rstrip('/')}/{self.import_name}.sqsh"
        nodes_with_sqsh: list[str] = []
        if isinstance(body_ct, dict):
            for img in (body_ct.get("localImages") or []):
                if isinstance(img, dict) and img.get("path") == sqsh_expected:
                    for n_img in (img.get("nodes") or []):
                        if str(n_img) in supported_nodes and str(n_img) not in nodes_with_sqsh:
                            nodes_with_sqsh.append(str(n_img))
            for n_rec in (body_ct.get("nodes") or []):
                if isinstance(n_rec, dict) and n_rec.get("node") in supported_nodes:
                    n_imgs = [
                        i.get("path") for i in (n_rec.get("localImages") or []) if isinstance(i, dict)
                    ]
                    if sqsh_expected in n_imgs and str(n_rec["node"]) not in nodes_with_sqsh:
                        nodes_with_sqsh.append(str(n_rec["node"]))

        # Helper to find node's partition
        node_part_map: dict[str, str] = {}
        node_info_map: dict[str, dict[str, Any]] = {}
        for n in slurm_nodes:
            if isinstance(n, dict) and n.get("name"):
                name = str(n["name"])
                node_info_map[name] = n
                parts = n.get("partitions") or []
                if isinstance(parts, list) and parts:
                    node_part_map[name] = str(parts[0]).rstrip("*")
                elif n.get("partition"):
                    node_part_map[name] = str(n["partition"]).rstrip("*")

        slurm_node_names = list(node_info_map.keys())
        # Prefer a supported node that already sees the target shared .sqsh (or is in zone-a where import_dir lives)
        preferred_ct_nodes = list(nodes_with_sqsh)
        for n_sup in supported_nodes:
            if n_sup not in preferred_ct_nodes and node_part_map.get(n_sup) == "zone-a":
                preferred_ct_nodes.append(n_sup)
        for n_sup in supported_nodes:
            if n_sup not in preferred_ct_nodes:
                preferred_ct_nodes.append(n_sup)
        cpu_node = self.cpu_node or (
            preferred_ct_nodes[0] if preferred_ct_nodes else (slurm_node_names[0] if slurm_node_names else None)
        )
        gpu_node = self.gpu_node
        gpu_type = self.gpu_type
        if not gpu_node:
            # Prefer a container-supported node that has the image and free non-faulty GPUs
            ordered_gpu_cands = [n for n in preferred_ct_nodes if n != cpu_node] + (
                [cpu_node] if cpu_node and cpu_node in preferred_ct_nodes else []
            )
            for cand in ordered_gpu_cands:
                info = node_info_map.get(cand) or {}
                avail_map = info.get("availableGpuTypes") or {}
                if isinstance(avail_map, dict):
                    for gt, cnt in avail_map.items():
                        if not str(gt).lower().endswith(("_faulty", "_broken", "_disabled")) and int(cnt or 0) >= 1:
                            gpu_node = cand
                            gpu_type = str(gt)
                            break
                if gpu_node:
                    break
        cloud_node = self.cloud_node or next((n for n in unsupported_nodes if n.startswith("cloud-")), unsupported_nodes[0] if unsupported_nodes else None)

        # 4. Real Host Slurm Job + /wait + Cross-Node Log Read (incl. NFS / cloud running jobs if present)
        host_ok = False
        host_details: dict[str, Any] = {}
        if cpu_node:
            st_h, _, bh, _ = self.http_req(
                "POST",
                "/api/plugins/jobs/submit",
                {
                    "name": "hw_e2e_host_cpu",
                    "partition": node_part_map.get(cpu_node, "zone-a"),
                    "nodelist": [cpu_node],
                    "gpuCount": 0,
                    "cpus": 1,
                    "memMb": 512,
                    "timeLimit": "00:02:00",
                    "command": "echo HW_HOST_OK $(hostname) $(id -u)",
                },
            )
            hjid = bh.get("jobId") if isinstance(bh, dict) else None
            hstate, _ = self.wait_job(str(hjid), timeout_s=60.0) if hjid else ("SUBMIT_FAIL", None)
            lst_h, hlog, _ = self.read_job_log(str(hjid)) if hjid else (0, "", None)
            host_ok = st_h == 200 and str(hstate).upper() == "COMPLETED" and lst_h == 200 and "HW_HOST_OK" in hlog
            host_details = {"node": cpu_node, "jobId": hjid, "state": hstate, "logStatus": lst_h, "log": hlog.strip()[-200:]}
        # Also verify reading logs & live GPU SM/power telemetry of running jobs across discovered nodes
        live_log_checks: dict[str, Any] = {}
        seen_cats: set[str] = set()
        for rj in running_jobs:
            rjid = str(rj.get("jobId") or rj.get("id") or "")
            raw_nodes = rj.get("nodes") or rj.get("nodelist") or rj.get("node") or rj.get("batchHost") or ""
            rnode = ",".join(raw_nodes) if isinstance(raw_nodes, list) else str(raw_nodes)
            if not rnode or not rjid:
                continue
            cat = "cloud" if rnode.startswith("cloud-") else f"node:{rnode}"
            if cat not in seen_cats and len(seen_cats) < 4:
                seen_cats.add(cat)
                st_rl, _, rlb = self.read_job_log(rjid, lines=5)
                live_log_checks[cat] = {
                    "jobId": rjid,
                    "node": rnode,
                    "status": st_rl,
                    "path": (rlb or {}).get("path"),
                    "gpuSmPct": rj.get("gpuSmPct"),
                    "gpuPowerW": rj.get("gpuPowerW"),
                }
        live_logs_ok = all(v["status"] == 200 for v in live_log_checks.values())
        self.record(
            "04_slurm_host_job_wait_and_nfs_logs",
            {"ok": host_ok and live_logs_ok, **host_details, "liveRunningJobLogs": live_log_checks},
        )

        # 5. Real PENDING Job scontrol update (PATCH) + Owner Direct Cancel (DELETE)
        upd_ok = False
        upd_details: dict[str, Any] = {}
        if cpu_node:
            # Submit a job with impossible/huge memory or deferred begin? Use high CPU count on a node so it stays PENDING,
            # or use existing partition with node-pinned big mem that fits node? Even safer: submit a tiny sleep job,
            # update its timeLimit via PATCH, then cancel directly via DELETE!
            st_p, _, bp, _ = self.http_req(
                "POST",
                "/api/plugins/jobs/submit",
                {
                    "name": "hw_e2e_update_cancel",
                    "partition": node_part_map.get(cpu_node, "zone-a"),
                    "nodelist": [cpu_node],
                    "gpuCount": 0,
                    "cpus": 1,
                    "memMb": 256,
                    "timeLimit": "00:05:00",
                    "command": "sleep 30",
                },
            )
            pjid = bp.get("jobId") if isinstance(bp, dict) else None
            if st_p == 200 and pjid:
                st_patch, _, bpatch, _ = self.http_req("PATCH", f"/api/plugins/jobs/{pjid}", {"timeLimit": "00:04:00"})
                st_del, _, bdel, _ = self.http_req("DELETE", f"/api/plugins/jobs/{pjid}")
                # Note: PATCH succeeds (200) if still PENDING, or 400/409 if already started RUNNING (accept 200 or running transition, verify cancel 200!)
                patch_acceptable = st_patch == 200 or (isinstance(bpatch, dict) and "running" in json.dumps(bpatch).lower())
                upd_ok = st_del == 200 and patch_acceptable
                upd_details = {"jobId": pjid, "patchStatus": st_patch, "cancelStatus": st_del}
        self.record("05_slurm_update_and_owner_cancel", {"ok": upd_ok, **upd_details})

        # 5b. Forbidden extra_env guard (REXP_GATE_LIB, ENROOT_MOUNTS_DIR -> 400)
        env_guard_results: dict[str, int] = {}
        for bad_key, bad_val in (("REXP_GATE_LIB", "/tmp/evil.so"), ("ENROOT_MOUNTS_DIR", "/tmp/evil")):
            st_env, _, _, _ = self.http_req(
                "POST",
                "/api/plugins/jobs/submit",
                {
                    "name": "hw_e2e_forbidden_env",
                    "partition": node_part_map.get(cpu_node, "zone-a") if cpu_node else "zone-a",
                    "nodelist": [cpu_node] if cpu_node else [],
                    "gpuCount": 0,
                    "cpus": 1,
                    "memMb": 256,
                    "timeLimit": "00:01:00",
                    "extraEnv": {bad_key: bad_val},
                    "command": "echo should_never_run",
                },
            )
            env_guard_results[bad_key] = st_env
        self.record(
            "05b_forbidden_extra_env_guard",
            {
                "ok": all(code == 400 for code in env_guard_results.values()),
                "statuses": env_guard_results,
            },
        )

        # 6. Real slurm_stage_files (per-file MD5) + Deferred --chdir Execution + Cleanup
        stg_ok = False
        stg_details: dict[str, Any] = {}
        sample_script = "#!/usr/bin/env bash\nset -eu\necho HW_STAGE_OK $(pwd) $(md5sum run_stage.sh | awk '{print $1}')\n"
        expected_md5 = hashlib.md5(sample_script.encode("utf-8")).hexdigest()
        st_sf, _, bsf, _ = self.http_req(
            "POST",
            "/api/plugins/jobs/stage",
            {"files": [{"path": "run_stage.sh", "content": sample_script}]},
        )
        sid_host = bsf.get("stageId") if isinstance(bsf, dict) else None
        reported_md5 = None
        for fitem in (bsf.get("files") or []) if isinstance(bsf, dict) else []:
            if isinstance(fitem, dict) and fitem.get("path") == "run_stage.sh":
                reported_md5 = fitem.get("md5")
        if st_sf in (200, 201) and sid_host and cpu_node:
            sdir = f"/tmp/rexp_hw_stage_{int(time.time())}"
            created_tmp_dirs.append(sdir)
            st_ss, _, bss, _ = self.http_req(
                "POST",
                "/api/plugins/jobs/submit",
                {
                    "name": "hw_e2e_stage_host",
                    "partition": node_part_map.get(cpu_node, "zone-a"),
                    "nodelist": [cpu_node],
                    "gpuCount": 0,
                    "cpus": 1,
                    "memMb": 512,
                    "timeLimit": "00:02:00",
                    "stageId": sid_host,
                    "stageTargetDir": sdir,
                    "workdir": sdir,
                    "command": f"trap 'rm -rf {sdir}' EXIT; bash {sdir}/run_stage.sh",
                },
            )
            sjid = bss.get("jobId") if isinstance(bss, dict) else None
            sstate, _ = self.wait_job(str(sjid), timeout_s=60.0) if sjid else ("SUBMIT_FAIL", None)
            _, slog, _ = self.read_job_log(str(sjid)) if sjid else (0, "", None)
            st_del_stg, _, _, _ = self.http_req("DELETE", f"/api/plugins/jobs/stages/{sid_host}")
            stg_ok = (
                reported_md5 == expected_md5
                and str(sstate).upper() == "COMPLETED"
                and f"HW_STAGE_OK {sdir} {expected_md5}" in slog
                and st_del_stg in (200, 204)
            )
            stg_details = {
                "stageId": sid_host[:16] + "...",
                "md5Match": reported_md5 == expected_md5,
                "jobId": sjid,
                "state": sstate,
                "deleteStageStatus": st_del_stg,
                "log": slog.strip()[-200:],
            }
        self.record("06_slurm_stage_md5_and_deferred_chdir", {"ok": stg_ok, **stg_details})

        # 7a. Container Discovery
        self.record(
            "07a_container_discovery",
            {
                "ok": st_ct == 200 and len(supported_nodes) >= 1 and len(unknown_nodes) == 0,
                "ms": dt_ct,
                "supportedNodes": supported_nodes,
                "unsupportedNodes": unsupported_nodes,
                "unknownNodes": unknown_nodes,
                "imageDirs": body_ct.get("imageDirs") if isinstance(body_ct, dict) else None,
            },
        )

        # 7b. Unsupported Node Guard
        bad_ok = False
        bad_details: dict[str, Any] = {}
        if cloud_node:
            st_bad, _, bbad, _ = self.http_req(
                "POST",
                "/api/plugins/jobs/submit",
                {
                    "name": "hw_e2e_ct_unsupported",
                    "partition": node_part_map.get(cloud_node, "zone-cloud"),
                    "nodelist": [cloud_node],
                    "gpuCount": 0,
                    "cpus": 1,
                    "memMb": 512,
                    "timeLimit": "00:02:00",
                    "containerImage": self.import_image,
                    "command": "python3 --version",
                },
            )
            bad_code = (bbad.get("errorDetail") or {}).get("code") or bbad.get("code") if isinstance(bbad, dict) else None
            bad_ok = st_bad == 400 and bad_code == "CONTAINER_UNSUPPORTED_ON_NODE"
            bad_details = {"node": cloud_node, "status": st_bad, "code": bad_code}
        self.record("07b_container_unsupported_node_guard", {"ok": bad_ok, **bad_details})

        # 7c. Live Container Image Import -> shared .sqsh
        sqsh_path = f"{self.import_dir.rstrip('/')}/{self.import_name}.sqsh"
        local_imgs_before = [i.get("path") for i in ((body_ct.get("localImages") or []) if isinstance(body_ct, dict) else []) if isinstance(i, dict)]
        if self.skip_import and sqsh_path in local_imgs_before:
            self.record("07c_container_live_import", {"ok": True, "skipped": True, "path": sqsh_path})
        else:
            st_imp, _, bimp, _ = self.http_req(
                "POST",
                "/api/plugins/jobs/containers/import",
                {
                    "image": self.import_image,
                    "name": self.import_name,
                    "targetDir": self.import_dir,
                    "node": cpu_node,
                },
            )
            imp_jid = bimp.get("jobId") if isinstance(bimp, dict) else None
            out_path = (bimp.get("outputPath") or bimp.get("targetPath") or sqsh_path) if isinstance(bimp, dict) else sqsh_path
            imp_state, _ = self.wait_job(str(imp_jid), timeout_s=180.0) if imp_jid else ("SUBMIT_FAIL", None)
            _, imp_log, _ = self.read_job_log(str(imp_jid), lines=20) if imp_jid else (0, "", None)
            _, _, bct2, _ = self.http_req("GET", "/api/plugins/jobs/containers?refresh=1", timeout=45.0)
            imgs_after = [i.get("path") for i in ((bct2.get("localImages") or []) if isinstance(bct2, dict) else []) if isinstance(i, dict)]
            sqsh_path = out_path
            self.record(
                "07c_container_live_import",
                {
                    "ok": st_imp in (200, 201, 202) and str(imp_state).upper() == "COMPLETED" and out_path in imgs_after,
                    "httpStatus": st_imp,
                    "jobId": imp_jid,
                    "state": imp_state,
                    "outputPath": out_path,
                    "visibleInDiscovery": out_path in imgs_after,
                    "logTail": imp_log.strip()[-250:],
                },
            )

        # 7d. Bare-Metal CPU Container (--ntasks=1 single-execution + NVIDIA_VISIBLE_DEVICES=void isolation + zero LD_PRELOAD noise)
        ct_cpu_ok = False
        ct_cpu_details: dict[str, Any] = {}
        if cpu_node:
            st_c, _, bc, _ = self.http_req(
                "POST",
                "/api/plugins/jobs/submit",
                {
                    "name": "hw_e2e_ct_cpu",
                    "partition": node_part_map.get(cpu_node, "zone-a"),
                    "nodelist": [cpu_node],
                    "gpuCount": 0,
                    "cpus": 1,
                    "memMb": 1024,
                    "timeLimit": "00:03:00",
                    "containerImage": sqsh_path,
                    "command": "python3 -c 'import glob, os, sys; devs = sorted(glob.glob(\"/dev/nvidia[0-9]*\")); print(\"CT_CPU_OK\", sys.version.split()[0], os.getuid(), len(devs), \",\".join(devs))'",
                },
            )
            cjid = bc.get("jobId") if isinstance(bc, dict) else None
            cstate, _ = self.wait_job(str(cjid), timeout_s=90.0) if cjid else ("SUBMIT_FAIL", None)
            _, clog, _ = self.read_job_log(str(cjid), lines=30) if cjid else (0, "", None)
            hits = [l for l in clog.splitlines() if l.startswith("CT_CPU_OK ")]
            no_ld = "LD_PRELOAD" not in clog and "librexp_gpu_gate" not in clog and "TaskProlog failed" not in clog
            hit_tokens = hits[0].split() if len(hits) == 1 else []
            gpu_isolated = len(hit_tokens) >= 4 and hit_tokens[3] == "0"
            ct_cpu_ok = str(cstate).upper() == "COMPLETED" and len(hits) == 1 and gpu_isolated and no_ld
            ct_cpu_details = {
                "node": cpu_node,
                "jobId": cjid,
                "state": cstate,
                "taskLines": len(hits),
                "gpuIsolated": gpu_isolated,
                "noLdPreloadNoise": no_ld,
                "log": clog.strip()[-300:],
            }
        self.record("07d_container_cpu_ntasks1_and_gpu_isolation", {"ok": ct_cpu_ok, **ct_cpu_details})

        # 7e. Bare-Metal GPU Container + Cross-Node NFS .sqsh (single GPU passthrough + nvidia-smi inside generic python image!)
        ct_gpu_ok = False
        ct_gpu_details: dict[str, Any] = {}
        if gpu_node:
            submit_gpu: dict[str, Any] = {
                "name": "hw_e2e_ct_gpu_nfs",
                "partition": node_part_map.get(gpu_node, "zone-a"),
                "nodelist": [gpu_node],
                "gpuCount": 1,
                "cpus": 1,
                "memMb": 1024,
                "timeLimit": "00:03:00",
                "containerImage": sqsh_path,
                "command": "python3 -c 'import sys; print(\"CT_GPU_OK\", sys.version.split()[0])' && nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader",
            }
            if gpu_type:
                submit_gpu["gpuType"] = gpu_type
            st_g, _, bg, _ = self.http_req("POST", "/api/plugins/jobs/submit", submit_gpu)
            gjid = bg.get("jobId") if isinstance(bg, dict) else None
            gstate, _ = self.wait_job(str(gjid), timeout_s=90.0) if gjid else ("SUBMIT_FAIL", None)
            _, glog, _ = self.read_job_log(str(gjid), lines=30) if gjid else (0, "", None)
            ghits = [l for l in glog.splitlines() if l.startswith("CT_GPU_OK ")]
            smi_lines = [l for l in glog.splitlines() if "MiB" in l and "," in l]
            no_ld = "LD_PRELOAD" not in glog and "librexp_gpu_gate" not in glog and "TaskProlog failed" not in glog
            ct_gpu_ok = str(gstate).upper() == "COMPLETED" and len(ghits) == 1 and len(smi_lines) == 1 and no_ld
            ct_gpu_details = {
                "node": gpu_node,
                "gpuType": gpu_type,
                "jobId": gjid,
                "state": gstate,
                "taskLines": len(ghits),
                "visibleGpusInContainer": len(smi_lines),
                "gpuLine": smi_lines[0].strip() if smi_lines else None,
                "noLdPreloadNoise": no_ld,
                "log": glog.strip()[-300:],
            }
        self.record("07e_container_gpu_passthrough_and_nfs_sqsh", {"ok": ct_gpu_ok, **ct_gpu_details})

        # 8 & 7f. Real MCP Streamable HTTP (32 tools + camelCase Staged + Container combo + AI Skill leak check)
        st_in, sid, _, _ = self.mcp_call(
            None,
            "initialize",
            {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "rexp-live-hw-test", "version": "1.0"}},
        )
        _, sid, b_tl, _ = self.mcp_call(sid, "tools/list", {})
        tools = ((b_tl.get("result") or {}).get("tools") or []) if isinstance(b_tl, dict) else []
        tool_names = [t.get("name") for t in tools if isinstance(t, dict)]

        # Call slurm_stage_files + slurm_submit_job (camelCase) + containerImage via MCP
        _, sid, b_stg, _ = self.mcp_call(
            sid,
            "tools/call",
            {
                "name": "slurm_stage_files",
                "arguments": {
                    "files": [
                        {
                            "path": "run_ct.sh",
                            "content": "#!/usr/bin/env bash\nset -eu\npython3 -c 'import sys, os; print(\"MCP_STAGED_CT_OK\", sys.version.split()[0], os.getcwd())'\n",
                        }
                    ]
                },
            },
        )
        stg_txt = (((b_stg.get("result") or {}).get("content") or [{}])[0]).get("text", "") if isinstance(b_stg, dict) else ""
        stg_obj = json.loads(stg_txt) if stg_txt.startswith("{") else {}
        mcp_stage_id = stg_obj.get("stageId")
        mcp_stage_dir = f"/tmp/rexp_hw_mcp_stage_{int(time.time())}"
        created_tmp_dirs.append(mcp_stage_dir)
        sub_err: Any = None
        mjid: Any = None
        mstate = "SKIPPED"
        mlog = ""
        mhits: list[str] = []
        if cpu_node:
            _, sid, b_sub, _ = self.mcp_call(
                sid,
                "tools/call",
                {
                    "name": "slurm_submit_job",
                    "arguments": {
                        "name": "hw_e2e_mcp_staged_ct",
                        "partition": node_part_map.get(cpu_node, "zone-a"),
                        "nodelist": [cpu_node],
                        "gpuCount": 0,
                        "cpus": 1,
                        "memMb": 1024,
                        "timeLimit": "00:03:00",
                        "stageId": mcp_stage_id,
                        "stageTargetDir": mcp_stage_dir,
                        "workdir": mcp_stage_dir,
                        "containerImage": sqsh_path,
                        "command": f"trap 'rm -rf {mcp_stage_dir}/* 2>/dev/null || true' EXIT; bash {mcp_stage_dir}/run_ct.sh",
                    },
                },
            )
            sub_err = b_sub.get("error") if isinstance(b_sub, dict) else None
            sub_txt = (((b_sub.get("result") or {}).get("content") or [{}])[0]).get("text", "") if isinstance(b_sub, dict) else ""
            sub_obj = json.loads(sub_txt) if sub_txt.startswith("{") else {}
            mjid = sub_obj.get("jobId")
            mstate, _ = self.wait_job(str(mjid), timeout_s=90.0) if mjid else ("SUBMIT_FAIL", None)
            _, mlog, _ = self.read_job_log(str(mjid), lines=30) if mjid else (0, "", None)
            mhits = [l for l in mlog.splitlines() if l.startswith("MCP_STAGED_CT_OK ")]
        st_del_mcp_stg = 204
        if mcp_stage_id:
            st_del_mcp_stg, _, _, _ = self.http_req("DELETE", f"/api/plugins/jobs/stages/{mcp_stage_id}")
        st_del_mcp_sess = 204
        if sid:
            st_del_mcp_sess, _, _, _ = self.http_req("DELETE", "/mcp", extra_hdrs={"Mcp-Session-Id": sid})

        st_ac, _, bac, _ = self.http_req("GET", "/api/ai/config")
        st_as, _, bas, _ = self.http_req("GET", "/api/ai/skill")
        skill_leaks = _RFC1918_RE.findall(str(bas))
        self.record(
            "08_mcp_32_tools_camelcase_staged_container_and_ai_skill",
            {
                "ok": (
                    st_in == 200
                    and len(tool_names) >= 32
                    and "slurm_container_images" in tool_names
                    and "slurm_import_container_image" in tool_names
                    and sub_err is None
                    and str(mstate).upper() == "COMPLETED"
                    and len(mhits) == 1
                    and st_del_mcp_stg in (200, 204)
                    and st_del_mcp_sess in (200, 204)
                    and st_ac == 200
                    and st_as == 200
                    and not skill_leaks
                ),
                "toolsCount": len(tool_names),
                "mcpError": sub_err,
                "jobId": mjid,
                "state": mstate,
                "taskLines": len(mhits),
                "deleteStageStatus": st_del_mcp_stg,
                "deleteMcpSessionStatus": st_del_mcp_sess,
                "aiSkillPrivateIpLeaks": len(skill_leaks),
                "log": mlog.strip()[-300:],
            },
        )

        # 9. Cloud Providers (AutoDL/SCNet/Colab) + Live BW-1000 Hardware Job if Online
        st_cp, _, bcp, _ = self.http_req("GET", "/api/plugins/cloud/providers")
        st_ci, _, bci, dt_ci = self.http_req("GET", "/api/plugins/cloud/instances", timeout=35.0)
        st_ca, _, bca, _ = self.http_req("GET", "/api/plugins/cloud/slurm-attachments")
        st_co, _, bco, _ = self.http_req("GET", "/api/plugins/colab/status")
        insts = (bci.get("instances") or []) if isinstance(bci, dict) else []
        by_prov: dict[str, int] = {}
        for it in insts:
            if isinstance(it, dict):
                p = str(it.get("provider") or "unknown")
                by_prov[p] = by_prov.get(p, 0) + 1
        atts = (bca.get("attachments") or []) if isinstance(bca, dict) else []
        preempt_default_off = all(not bool(a.get("preemptionEnabled")) for a in atts if isinstance(a, dict))

        # Check if any bw1000-* node is ONLINE (idle/mixed) and run a real DCU hardware smoke on it!
        bw_online = None
        for n in slurm_nodes:
            if not isinstance(n, dict):
                continue
            nname = str(n.get("name") or "")
            if not nname.startswith("bw1000-"):
                continue
            raw_st = n.get("state")
            st_str = " ".join(raw_st) if isinstance(raw_st, list) else str(raw_st or "")
            if ("IDLE" in st_str.upper() or "MIXED" in st_str.upper()) and "NOT_RESPONDING" not in st_str.upper() and "*" not in st_str:
                bw_online = nname
                break
        bw_check: dict[str, Any] = {"onlineNode": bw_online, "ran": False, "ok": True}
        if bw_online:
            st_bw, _, bbw, _ = self.http_req(
                "POST",
                "/api/plugins/jobs/submit",
                {
                    "name": "hw_e2e_bw1000_dcu",
                    "partition": "zone-cloud",
                    "nodelist": [bw_online],
                    "gpuCount": 1,
                    "gpuType": "bw1000",
                    "cpus": 1,
                    "memMb": 1024,
                    "timeLimit": "00:02:00",
                    "command": "echo HW_BW1000_OK $(id -un) sudo=$(sudo -n id -u 2>/dev/null || echo no) kfd=$(test -e /dev/kfd && echo yes || echo no)",
                },
            )
            bw_jid = bbw.get("jobId") if isinstance(bbw, dict) else None
            bw_state, _ = self.wait_job(str(bw_jid), timeout_s=60.0) if bw_jid else ("SUBMIT_FAIL", None)
            _, bw_log, bw_lb = self.read_job_log(str(bw_jid), lines=20) if bw_jid else (0, "", None)
            no_ssh_warn = isinstance(bw_lb, dict) and "no ssh access" in str(bw_lb.get("warning") or "").lower()
            bw_log_ok = ("HW_BW1000_OK" in bw_log and "kfd=yes" in bw_log) or (no_ssh_warn and not bw_log.strip())
            bw_check = {
                "onlineNode": bw_online,
                "ran": True,
                "ok": str(bw_state).upper() == "COMPLETED" and bw_log_ok,
                "jobId": bw_jid,
                "state": bw_state,
                "log": bw_log.strip()[-200:],
            }
        self.record(
            "09_cloud_providers_colab_and_bw1000",
            {
                "ok": st_cp == 200 and st_ci == 200 and st_ca == 200 and st_co == 200 and preempt_default_off and bw_check["ok"],
                "instancesMs": dt_ci,
                "countsByProvider": by_prov,
                "slurmAttachments": len(atts),
                "cloudPreemptionDefaultOff": preempt_default_off,
                "bw1000Hardware": bw_check,
            },
        )

        # 10. Real Transparent Preemption Status (zero deadlocks, excluded GPUs stay DISABLED)
        st_pr, _, bpr, _ = self.http_req("GET", "/api/preemption/status")
        pr_payload = (bpr.get("data") if isinstance(bpr, dict) and isinstance(bpr.get("data"), dict) else bpr) if isinstance(bpr, dict) else {}
        raw_pr_nodes = pr_payload.get("nodes") if isinstance(pr_payload, dict) else []
        pr_node_list: list[dict[str, Any]] = []
        if isinstance(raw_pr_nodes, list):
            pr_node_list = [n for n in raw_pr_nodes if isinstance(n, dict)]
        elif isinstance(raw_pr_nodes, dict):
            pr_node_list = [{"nodeId": k, **v} for k, v in raw_pr_nodes.items() if isinstance(v, dict)]
        deadlocks: list[str] = []
        excluded_disabled_ok = True
        pr_node_names: list[str] = []
        for ndata in pr_node_list:
            nid = str(ndata.get("nodeId") or ndata.get("slurmNode") or "")
            if nid:
                pr_node_names.append(nid)
            for g in (ndata.get("gpus") or []):
                if not isinstance(g, dict):
                    continue
                reason = str(g.get("disabledReason") or g.get("reason") or "")
                gidx = g.get("index") if g.get("index") is not None else g.get("gpuIndex")
                if g.get("ownerJobId") and str(g.get("state") or "").upper() == "DISABLED":
                    deadlocks.append(f"{nid}:gpu{gidx}:{reason}")
                if "excluded_by_config" in reason and str(g.get("state") or "").upper() != "DISABLED":
                    excluded_disabled_ok = False
        self.record(
            "10_preemption_status_and_safety",
            {
                "ok": st_pr == 200 and len(pr_node_names) >= 1 and not deadlocks and excluded_disabled_ok,
                "nodes": sorted(pr_node_names),
                "deadlocks": deadlocks,
                "excludedStayDisabled": excluded_disabled_ok,
            },
        )

        # 11. Real Zone Storage & Node Health Diagnostics
        st_zs, _, bzs, _ = self.http_req("GET", "/api/plugins/zones/storage")
        zones_list = (bzs.get("zones") or []) if isinstance(bzs, dict) else []
        inode_bad = [z.get("zone") for z in zones_list if isinstance(z, dict) and z.get("inodeExhausted")]
        health_node = cpu_node or (slurm_node_names[0] if slurm_node_names else None)
        if health_node:
            st_hr, _, bhr, _ = self.http_req("GET", f"/api/plugins/health/report/{urllib.parse.quote(health_node)}")
        else:
            st_hr = 200
        self.record(
            "11_zones_storage_and_health",
            {
                "ok": st_zs == 200 and not inode_bad and st_hr == 200,
                "zonesCount": len(zones_list),
                "inodeExhausted": inode_bad,
                "healthNode": health_node,
                "healthReportStatus": st_hr,
            },
        )

        # 12. Optional Local Hub Systemd Hygiene (MALLOC_ARENA_MAX=2 + VmRSS)
        if self.check_local_systemd:
            try:
                pid = subprocess.check_output(
                    ["systemctl", "show", "-p", "MainPID", "--value", "rexp-hub.service"],
                    text=True,
                ).strip()
                with open(f"/proc/{pid}/environ", "rb") as ef:
                    env_items = ef.read().decode("utf-8", "replace").split("\0")
                has_arena = "MALLOC_ARENA_MAX=2" in env_items
                rss_kb = 0
                with open(f"/proc/{pid}/status", encoding="utf-8") as sf:
                    for line in sf:
                        if line.startswith("VmRSS:"):
                            rss_kb = int(line.split()[1])
                self.record(
                    "12_hub_runtime_memory_hygiene",
                    {
                        "ok": has_arena and rss_kb < 300 * 1024,
                        "pid": int(pid),
                        "MALLOC_ARENA_MAX_2": has_arena,
                        "vmRssMiB": round(rss_kb / 1024.0, 1),
                    },
                )
            except Exception as exc:
                self.record("12_hub_runtime_memory_hygiene", {"ok": False, "error": str(exc)})

        self.report["allOk"] = all(bool(v.get("ok")) for v in self.report["checks"].values())
        return bool(self.report["allOk"])


def _load_hub_config_file(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as cf:
        raw_text = cf.read()
    lower = path.lower()
    if lower.endswith((".yaml", ".yml")):
        import yaml

        parsed = yaml.safe_load(raw_text)
        return parsed if isinstance(parsed, dict) else {}
    try:
        parsed = json.loads(raw_text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        import yaml

        parsed = yaml.safe_load(raw_text)
        return parsed if isinstance(parsed, dict) else {}


def _discover_default_user(base_url: str, configured_user: str | None) -> str:
    clean = str(configured_user or "").strip()
    if clean:
        return clean
    env_u = str(os.environ.get("REXP_TEST_USER") or "").strip()
    if env_u:
        return env_u
    try:
        req = urllib.request.Request(base_url.rstrip("/") + "/api/me", method="GET")
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            body = json.loads(resp.read().decode("utf-8", "replace"))
            if isinstance(body, dict):
                uid = str(((body.get("user") or {}) if isinstance(body.get("user"), dict) else {}).get("id") or "").strip()
                if uid:
                    return uid
    except Exception:
        pass
    return str(os.environ.get("USER") or os.environ.get("USERNAME") or "admin").strip() or "admin"


def _load_headers(args: argparse.Namespace) -> dict[str, str]:
    api_key = args.api_key or os.environ.get("REXP_API_KEY") or ""
    if api_key:
        return {"Authorization": f"Bearer {api_key}"}
    if args.hub_config:
        cfg = _load_hub_config_file(args.hub_config)
        fa = ((cfg.get("plugins") or {}).get("auth") or {}).get("forward-auth") or {}
        admin_grp = (fa.get("adminGroups") or ["admin"])[0]
        eff_user = _discover_default_user(args.url, args.user)
        hdrs = {
            fa.get("userHeader", "remote-user"): eff_user,
            fa.get("groupsHeader", "remote-groups"): args.groups or admin_grp,
        }
        if fa.get("sharedSecret"):
            hdrs[fa.get("sharedSecretHeader", "X-REXP-Proxy-Secret")] = fa["sharedSecret"]
        return hdrs
    proxy_secret = os.environ.get("REXP_PROXY_SECRET") or ""
    if proxy_secret:
        eff_user = _discover_default_user(args.url, args.user)
        return {
            "remote-user": eff_user,
            "remote-groups": args.groups or "admin",
            "X-REXP-Proxy-Secret": proxy_secret,
        }
    return {}


def main() -> int:
    ap = argparse.ArgumentParser(description="Real-hardware E2E verification suite for a live REXP cluster")
    ap.add_argument("--url", default=os.environ.get("REXP_HUB_URL", "http://127.0.0.1:8800"))
    ap.add_argument("--stage-listen-url", default=None, help="Optional loopback StageDownloadServer URL to verify 404 isolation")
    ap.add_argument("--hub-config", default=None, help="Path to local Hub config.json or config.yaml for forward-auth headers")
    ap.add_argument("--api-key", default=None, help="Bearer API key (or set REXP_API_KEY)")
    ap.add_argument("--user", default=os.environ.get("REXP_TEST_USER", ""))
    ap.add_argument("--groups", default=None)
    ap.add_argument("--cpu-node", default=None)
    ap.add_argument("--gpu-node", default=None)
    ap.add_argument("--gpu-type", default=None)
    ap.add_argument("--cloud-node", default=None)
    ap.add_argument("--import-image", default="python:3.12-slim")
    ap.add_argument("--import-name", default="python-3.12-slim")
    ap.add_argument("--import-dir", default="/mnt/zone-shared/images")
    ap.add_argument("--skip-import", action="store_true")
    ap.add_argument("--check-local-systemd", action="store_true")
    ap.add_argument("--report-out", default=None)
    args = ap.parse_args()

    runner = LiveHardwareRunner(
        base_url=args.url,
        headers=_load_headers(args),
        stage_listen_url=args.stage_listen_url,
        cpu_node=args.cpu_node,
        gpu_node=args.gpu_node,
        gpu_type=args.gpu_type,
        cloud_node=args.cloud_node,
        import_image=args.import_image,
        import_name=args.import_name,
        import_dir=args.import_dir,
        skip_import=args.skip_import,
        check_local_systemd=args.check_local_systemd,
    )
    ok = runner.run_all()
    if args.report_out:
        with open(args.report_out, "w", encoding="utf-8") as f:
            json.dump(runner.report, f, indent=2, ensure_ascii=False)
    print(f"\n=== LIVE HARDWARE E2E SUMMARY: allOk={ok} ({sum(1 for v in runner.report['checks'].values() if v.get('ok'))}/{len(runner.report['checks'])} passed) ===")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
