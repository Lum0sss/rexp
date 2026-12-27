# REXP Hub HTTP API contract (for the new Web UI and its fetch-level mock)

This was derived from code only, read-only. I did not run a live Hub.

Sources:
- `rexp/hub/http_api.py`: `HubApi.dispatch` and the `Handler`
- `rexp/hub/service.py`, `store.py`, `placement.py`, `node_client.py`, `ssh_tunnel.py`, `notifications.py`
- Node side: `rexp/server/http_api.py`. The class is `NodeApi`, not `LabApi`.
- Node helpers: `services.py`, `lab.py`, `lab_queue.py`, `tuning.py`, `tune_queries.py`, `run_cleanup.py`, `lab_files.py`, `resource_snapshot.py`
- `rexp/core/state_store.py`, `rexp/core/states.py`, `rexp/core/tuning.py`
- Current UI: `rexp/hub/web/index.html`

Conventions:
- `?` after a key means the key may be absent.
- `|null` means the key is always present but may be null.
- Timestamps:
  - "ISO" means `now_iso()`, for example `"2026-12-21T08:15:02+00:00"` (UTC, seconds precision).
  - "epoch" means a float of Unix seconds, for example `1766305502.41`.

---

## A. General

### A.1 Base path and transport
- Every API path starts with `/api/v1/hub/`. There is no other prefix.
- Handlers exist only for `GET`, `POST` and `DELETE` (`do_GET`, `do_POST`, `do_DELETE`).
  - `PUT`, `PATCH`, `HEAD` and `OPTIONS` get the stdlib default **501 HTML** page, not JSON.
  - There are no CORS headers and no OPTIONS preflight. The UI must be same-origin.
- Query strings:
  - Parsed with `parse_qs(keep_blank_values=True)`.
  - A **duplicated query key causes 400** (`"Duplicate query parameters"`).
  - Every value arrives as a string.
- Request bodies:
  - Only POST bodies are read. They must be a JSON **object**, otherwise 400.
  - `Content-Length` is required. A `Transfer-Encoding` header is rejected.
  - The size limit is 65536 bytes. Paths ending in `/submit` allow 80 MiB.
  - An empty body is treated as `{}`.
- Responses:
  - Always `200` with `Content-Type: application/json; charset=utf-8`, `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`.
  - JSON is serialized with `ensure_ascii=False, allow_nan=False`.

### A.2 Auth
- Header: `Authorization: Bearer <token>`. The Hub reads `auth[7:]` only when the header starts with exactly `"Bearer "`. Any other form is treated as no token.
- Routes that need **no** token:
  - `GET /api/v1/hub/health`
  - `POST /api/v1/hub/auth/login`
  - `POST /api/v1/hub/auth/logout` (it accepts a missing or invalid token)
  - `POST /api/v1/hub/nodes/join` (authenticated by a one-time `join_token` in the body)
- Every other route calls `authenticate(token)` **before** any path matching.
  - An unknown path without a valid token therefore returns 401, not 404.
- Login (`POST /auth/login`, body `{username, password}`) returns:
  ```json
  {"token":"x8Qf...(token_urlsafe(40), ~54 chars)","username":"alice","role":"member","kind":"web",
   "created_at":"2026-12-21T08:15:02+00:00","expires_at":1766391302.41}
  ```
  - Bad credentials or a disabled user give `401 {"error":"Invalid username or password"}`.
- Session lifetime:
  - Admin: `ADMIN_SESSION_TTL_SECONDS = 1800` (30 min).
  - Member: `MEMBER_SESSION_TTL_SECONDS = 86400` (24 h).
  - Sessions are **never extended**, including by polling.
  - `expires_at` is epoch seconds. It is returned by both `/auth/login` and `/auth/me`.
  - The UI counts down `expires_at - Date.now()/1000` for admins. At 0 it calls `clearSession`.
- Token storage in the current UI: `sessionStorage['rexp_hub_token']`.
- MCP tokens:
  - Same table, `kind='mcp'`, **always role `member`**, even when an admin creates one.
  - They are used as a Bearer token in the same way.

### A.3 Error shape and status codes
All errors use the same shape: `{"error": "<message>"}`.

| Status | Source |
|---|---|
| 400 | `HubError(400)`; `ValueError`, `KeyError` or `TypeError`, e.g. bad int in a query, bad body, validation (`"Password must be at least 6 characters"`, `"Role must be member or admin"`, `"Node status must be active, maintenance, or disabled"`, `"Unsupported run action: x"`); node 400s forwarded |
| 401 | `"Session expired or invalid"`, `"User account is disabled"`, `"Invalid username or password"`, join-token errors. **A node's own 401 (`"Invalid node credential"`) is also forwarded as 401**, which makes the current UI log the user out (see C). |
| 403 | `"Administrator role is required for this operation"`; `PermissionError`, e.g. `/auth/password` with a wrong old password returns `403 "Current password is incorrect"`; node 403s such as `"Only your own experiments are accessible"` and `"UID mismatch on node ..."` |
| 404 | `"Hub endpoint not found"` (Hub dispatch); `"Endpoint not found"` (unsupported proxied POST subpath, or node 404); `FileNotFoundError` (`"Node 'x' not found"`, `"User 'x' not found"`, node `"Run or resource not found"`) |
| 405 | `"Method DELETE not allowed"` for a DELETE on a proxied node subpath |
| 409 | `"Node instance identity mismatch (expected ..., got ...)"` |
| 422 | `POST /hub/submit` with no eligible node: `"No eligible compute node found (n1: reason; ...)"` |
| 500 | `"Hub internal error; inspect service logs"` |
| 502 | `"Node unreachable: ..."`, `"Refused unexpected HTTP redirect ..."` |
| 503 | `"Node 'x' is disabled"` (any proxied call to a disabled node); `"Node 'x' is in maintenance mode and not accepting new submissions"` (`POST .../submit` only) |

How the current UI handles errors (`api()` in index.html):
- If `status === 401` and the path is not `/auth/login`, it calls `clearSession('登录会话已过期，请重新登录')` and throws.
- For any other non-2xx status, it throws `Error(data.error || 'HTTP ' + status)` and shows a toast.

### A.4 Static web serving: can the page load `/mock.js`?
- **No. Only `index.html` is served.**
- `handle_request` serves the file only when **`GET` and `unquote(path)` is exactly `/` or `/index.html`**.
  - The query string is ignored, so `/?mock=1` and `/index.html?x` both work.
  - The file is `rexp/hub/web/index.html`, re-read from disk on every request, with `Cache-Control: no-store`.
  - If the file is missing, the response is `404 {"error":"Web UI not installed"}`.
- Any other path, including `/mock.js`, `/favicon.ico` and `/web/app.css`, goes to API dispatch:
  - Without a token it returns `401 {"error":"Session expired or invalid"}`.
  - With a token it returns `404 {"error":"Hub endpoint not found"}`.
- There is no MIME handling and no static directory.
- The current index.html has **no external `<script src>` or `<link>`**. All CSS and JS are inline.
- Consequence: the new UI and any mock must be **inlined into the single index.html**, for example `<script>` blocks gated by `?mock=1`. Otherwise the Hub code would need to change.
- The session also cannot rely on HEAD requests, which return 501.

### A.5 Authorization model, summarized
- **Admin-only routes:**
  - `/users*`, `/audit`, `/settings/smtp`, `/join-tokens`
  - `POST /nodes` (register)
  - `DELETE /nodes/{id}`, `POST /nodes/{id}/status`, `/nodes/{id}/deploy` (GET and POST)
  - Proxied: `POST /nodes/{id}/scheduler`, `GET /nodes/{id}/accounts/resolve`, `GET /nodes/{id}/runs/{rid}/priority-plan`, and run actions `priority` and `expedite`.
- **Members can:**
  - Read everything else, including other people's runs. Reads are not owner-filtered unless `mine=1`.
  - Run `pause|resume|cancel|clean|retry|evaluate|analyze` and `POST tune/{rid}/policy` **only on their own runs**.
    - The Hub first does a GET `/api/v1/runs/{rid}` on the node with `owner_uid`/`owner_name` scope.
    - The node answers 403 `"Only your own experiments are accessible"` if the run is not theirs.
- Annotation:
  - Every run row the Hub returns from list endpoints and from `GET .../runs/{rid}` and `GET .../tune/{rid}` gets `is_owner` and `can_manage` added by `_annotate_run`.
  - `is_owner` compares `owner_uid` with the session's `server_uid` when both are non-null. Otherwise it compares `owner_name` with `server_username`.
  - `can_manage = is_admin || is_owner`.
- The `mine=1` flag (accepted values `1`, `true`, `yes`) makes the Hub resolve the user's identity on each node (`_resolve_member_scope`) and forward `owner_uid` and `owner_name`.
  - On a cloud-container node, only `owner_name` is forwarded.
  - Client-supplied `owner_uid`, `owner_name`, `mine` and `owner` are stripped before forwarding.
  - Resolution can fail with 403 per node. On aggregate endpoints the failure is reported in `errors`.

---

## B. Route catalogue

There are **31 Hub-local method+path routes** and **31 proxied method+path(+action) combinations**: 19 GET, 3 POST, and 1 POST that takes 9 actions. That makes 62 in total.

### B.0 Enumerations

- **Run status (`runs.status`, `ExperimentStatus`):**
  - `PENDING`, `WAITING_FOR_NODE`, `WAITING_FOR_RESOURCE`, `WAITING_FOR_SCHEDULE`
  - `RUNNING`, `PAUSING`, `PAUSED`, `RECOVERABLE`
  - `COMPLETED`, `FAILED`, `CANCELLED`
  - Queued means the first four. Active means `RUNNING`, `PAUSING`. Terminal means `COMPLETED`, `FAILED`, `CANCELLED`.
- **Run `status` query filter (node `run_page`):** `all` (default), `active` (not terminal), or any exact status.
- **Run kind (`run_kind`):** `experiment` or `tune`. The node `/runs` accepts `kind=all|experiment|tune`.
- **Scheduler status (`scheduler.status`, `PlatformStatus`):** `OFF`, `IDLE`, `RUNNING`, `STOPPING`, `SCHEDULE_BLOCKED`, `ERROR`.
  - Stale records are reported as `OFF`.
  - `accepting_work = alive && recorded_status in {RUNNING, IDLE, SCHEDULE_BLOCKED}`.
- **Trial status (tune):** `PENDING`, `RUNNING`, `PAUSING`, `PAUSED`, `TERMINATED` (= success), `ERROR`, `CANCELLED`.
  - The trial list filter also accepts `all` and `pareto`.
- **Tune lease status (internal, visible in queue rows only through `lease_id`):** `REQUESTED`, `GRANTED`, `RELEASING`, `RELEASED`.
- **Hub node status (`nodes.status`):** `active` (default on register), `maintenance`, `disabled`.
- **User role:** `member`, `admin`.
- **Notification channels:** `email`, `bark`, `webhook`. Events: `completed`, `failed`, `stalled`.
- **Accelerator backend (`resources.acceleratorBackend`):** `cuda`, `npu`, `musa`, `cpu`, or whatever `node_backend()` returns. The Hub treats a missing value as `cuda` for counting and as `cpu` for placement.
- **Priority:** an integer from -100 to 100. **A lower number is dispatched first.** The queue sort is `(not priority_target, priority, queue_order)`. The default is 0.

### B.1 Health and auth

#### `GET /api/v1/hub/health` (no auth)
```json
{"status":"ok","platform_version":"0.9.3","api_version":1}
```
UI: not used.

#### `POST /api/v1/hub/auth/login` (no auth)
- Body: `{"username": str, "password": str}`
- Response: the session object shown in A.2.
- UI: the login form. It stores `res.token`, then calls `/auth/me`.

#### `POST /api/v1/hub/auth/logout` (token optional)
- Body is ignored. Response: `{"ok": true}`. The session is revoked if the token is valid.
- UI: the logout button. It uses body `{}` and ignores errors.

#### `GET /api/v1/hub/auth/me` (member)
```json
{"username":"alice","server_username":"alice","server_uid":1003,"role":"member","expires_at":1766391302.41}
```
- `server_uid` is an `int|null`.
- `server_username` defaults to `username` when unset.
- UI uses this for:
  - Boot.
  - The role badge: `UID <server_uid>`, or `server_username` when there is no UID.
  - Admin-only and member-only visibility.
  - The countdown, from `expires_at`.

#### `POST /api/v1/hub/auth/password` (member, own account)
- Body: `{"old_password": str, "new_password": str}`. `new_password` must be at least 6 characters, otherwise 400.
- A wrong `old_password` returns **403** `"Current password is incorrect"`.
- Response: `{"ok": true, "username": "alice"}`
- UI: the "修改我的密码" modal.

#### `GET /api/v1/hub/auth/mcp-token` (member)
```json
{"username":"alice","has_token":true,"created_at":"2026-12-01T03:00:00+00:00","expires_at":1796000000.0}
```
- When there is no live token, the response is `{"username":"alice","has_token":false,"created_at":null,"expires_at":null}`.
- UI: the MCP setup modal. It reads `has_token` and `created_at`.

#### `POST /api/v1/hub/auth/mcp-token` (member)
- Create:
  - Body: `{"ttl_days": number}`. The default is 365 and the value is clamped to 1–3650.
  - Any earlier MCP tokens for the user are revoked.
  - Response (the plain token is shown only once):
  ```json
  {"token":"Zk3...","username":"alice","role":"member","kind":"mcp","created_at":"2026-12-21T08:20:00+00:00","expires_at":1797841200.0}
  ```
- Revoke:
  - Body: `{"action":"revoke"}`.
  - Response: `{"ok": true}`.
- UI: "一键生成个人 Token" sends `{ttl_days:365}` and reads `res.token`. "吊销" sends `{action:'revoke'}`.

#### `DELETE /api/v1/hub/auth/mcp-token` (member)
- Response: `{"ok": true}`, the same as a revoke.
- UI: not used. The UI revokes through POST.

### B.2 Notifications and SMTP

#### `GET /api/v1/hub/notifications/me` (member)
```json
{"username":"alice",
 "channels":{"email":{"enabled":true,"to_email":"{{EMAIL_wncwhk4h}}"},
             "bark":{"enabled":false,"server_url":"https://api.day.app","device_key":"abc"},
             "webhook":{"enabled":false,"webhook_url":""}},
 "events":{"completed":true,"failed":true,"stalled":true},
 "smtp_configured":false}
```
- `channels` is `{}` until something is saved. Its contents are whatever the client saved, echoed verbatim, including `device_key`.
- `events` defaults to all three `true`.
- UI: the 通知 tab. It reads `channels[k].enabled`, the field values, `events[k]` and `smtp_configured`.

#### `POST /api/v1/hub/notifications/me` (member)
- Body (both parts optional):
  - `{"channels": {"email"|"bark"|"webhook": {...}}, "events": {"completed"?: bool, "failed"?: bool, "stalled"?: bool}}`
- Channel configs are **merged per channel**: each named channel replaces its whole object.
- An unknown channel returns 400 `"Unsupported channel: x"`.
- Channel field names the backend reads:
  - `email`: `to_email`
  - `bark`: `server_url` (default `https://api.day.app`), `device_key`
  - `webhook`: `webhook_url`
  - Dispatch only uses channels with `enabled: true`.
- Response: the same as GET.
- UI: event pills send `{events: next}`. Each channel's save button sends `{channels: {[k]: cfg}}`.

#### `POST /api/v1/hub/notifications/test` (member)
- Body: `{"channel": "email"|"bark"|"webhook", "config"?: {...}}`. A non-empty `config` overrides the saved config.
- Response: `{"ok": true, "channel": "bark", "detail": <channel result>}`
  - email: `{"delivered_to": "..."}`
  - bark: Bark's JSON response
  - webhook: the parsed JSON, or `{"status": 200, "text": "..."}`
- A failure returns 400 with the message.
- UI: each channel's "测试" button.

#### `GET /api/v1/hub/settings/smtp` (admin)
```json
{"host":"smtp.qq.com","port":465,"use_ssl":true,"username":"{{EMAIL_ztcu1ekx}}","from_email":"","has_password":true}
```
UI: the SMTP form on the 通知 tab, admin only.

#### `POST /api/v1/hub/settings/smtp` (admin)
- Body: `{host?, port?, use_ssl?, username?, from_email?, password?}`.
  - Missing keys keep their existing values.
  - An empty or null `password` keeps the existing password.
- Response: the same as GET.
- UI: the SMTP form submit.

### B.3 Cluster overview

#### `GET /api/v1/hub/overview` (member)
Query parameters:
- `resources` (default `"1"`). With `"0"`, the Hub skips `/resources` and run polling, and `resources` is `null`.
- `fresh`: `1`, `true` or `yes` bypasses the cache.
  - Without it, the Hub may return the poller's cached snapshot.
  - The cache is valid for less than `max(3, poll_interval+2)`, which is 7 s by default.
  - The poller refreshes every 5 s.

Assembled shape:
```json
{
  "nodes": [
    {
      "node_id": "lab-a100",
      "api_url": "http://198.51.100.21:8787",
      "node_instance_id": "6f1c2c3e-....",
      "status": "active",
      "description": "A100 x4 cluster",
      "ssh_tunnel": null,
      "online": true,
      "info": {
        "api_version": 1, "platform_version": "0.9.3",
        "node_instance_id": "6f1c2c3e-....", "platform_root": "/srv/rexp-lab",
        "node_id": "lab-a100", "multi_user": true, "cloud_container": false,
        "scheduler_authority": "node", "daemon_mode": "single-daemon",
        "storage": { "local_root": "/srv/rexp-lab", "models_dir": "/srv/rexp-lab/models_store",
                     "datasets_dir": "/srv/rexp-lab/datasets_store",
                     "disk": {"total_gb": 1863.0, "used_gb": 912.4, "free_gb": 950.6, "used_percent": 49.0, "min_free_gb": 5.0, "low_space": false},
                     "shared_roots": [{"name":"nas","path":"/mnt/nas","exists":true,
                                       "disk":{"total_gb":20480.0,"used_gb":10000.0,"free_gb":10480.0,"used_percent":48.8,"min_free_gb":0.0,"low_space":false}}] },
        "environments": [{"name":"default","owner_uid":null,"description":""},
                         {"name":"alice-torch24","owner_uid":1003,"description":"torch 2.4"}],
        "capabilities": ["runs-page","tune-page","run-management","priority","system-accounts","owner-scoped-reads",
                         "dispatch-queue","priority-plan","external-occupancy","gpu-model-scheduling","embedded-scheduler",
                         "storage-roots","assets-readonly","remote-submit","environment-summary","run-results",
                         "remote-evaluate-analyze","shared-environments","member-workspaces"]
      },
      "scheduler": {"status":"RUNNING","recorded_status":"RUNNING","pid":41231,"alive":true,"stale":false,
                    "accepting_work":true,"auto_start":true},
      "runs_by_status": {"RUNNING":2,"PENDING":3,"COMPLETED":41,"FAILED":2},
      "storage": { "...same keys as info.storage...": "...", 
                   "user_usage": [{"owner":"alice","bytes":53687091200,"runs":12,"used_gb":50.0},
                                  {"owner":"bob","bytes":1048576,"runs":1,"used_gb":0.001}] },
      "resources": {
        "acceleratorBackend": "cuda",
        "gpus": [
          {"index":0,"uuid":"GPU-1a2b...","name":"NVIDIA A100-SXM4-80GB","utilization":97.0,
           "usedMemory":61.3,"totalMemory":80.0,"temperature":64.0,"fanPercent":null,
           "powerWatts":312.5,"powerLimitWatts":400.0,
           "activeRun":{"run_id":"run_118","project":"llm-sft","owner_name":"alice","status":"RUNNING",
                        "progress":4200.0,"total_samples":10000,"description":"lr=2e-5 baseline"},
           "zeroUtilSeconds":0,"stalled":false},
          {"index":1,"uuid":"GPU-3c4d...","name":"NVIDIA A100-SXM4-80GB","utilization":0.0,
           "usedMemory":22.1,"totalMemory":80.0,"temperature":41.0,"fanPercent":null,
           "powerWatts":63.0,"powerLimitWatts":400.0,
           "activeRun":null,"zeroUtilSeconds":2100.4,"stalled":true}
        ],
        "processes": [
          {"gpuIndex":1,"gpuUuid":"GPU-3c4d...","pid":99812,"processName":"python","usedMemory":21.9,"username":"bob"}
        ],
        "processError": null,
        "sampledAt": "2026-12-21T08:15:00+00:00",
        "storage": { "...same as node.storage (with user_usage)...": "..." }
      },
      "active_runs_count": 1,
      "error": null
    },
    {
      "node_id": "autodl-4090",
      "api_url": "http://127.0.0.1:40123",
      "node_instance_id": "9a0e....",
      "status": "maintenance",
      "description": "AutoDL 4090",
      "ssh_tunnel": {"managed":true,"target":"root@connect.westb.example.com","ssh_port":21595,
                     "local_port":40123,"remote_port":8787,"connected":false,"last_error":"Connection refused"},
      "online": false,
      "error": "Node unreachable: <urlopen error [Errno 111] Connection refused>"
    }
  ],
  "totals": {"nodes":2,"online_nodes":1,"gpus":2,"busy_gpus":2,"free_gpus":0,
             "by_gpu_model":{"NVIDIA A100-SXM4-80GB":{"total":2,"busy":2,"free":0}}},
  "polled_at": 1766305500.12
}
```

Notes:
- **Offline or disabled nodes** carry only the base keys plus `online: false` and `error`. They have **no** `info`, `scheduler`, `runs_by_status`, `storage`, `resources` or `active_runs_count` keys.
  - Disabled nodes have `error: "Node is disabled"`.
- With no nodes registered, the response is `{"nodes": [], "totals": {"nodes":0,"online_nodes":0,"gpus":0,"busy_gpus":0,"free_gpus":0,"by_gpu_model":{}}, "polled_at": ...}`.
- `scheduler`:
  - The node's `scheduler_info` merged with `{"auto_start": bool}`.
  - It does **not** include `embedded`, which only appears in `GET .../scheduler`.
  - `pid` is null unless the scheduler is alive.
- `storage` is `resources.storage`, which includes `user_usage` (sorted by bytes, descending). It falls back to `info.storage`, which has no `user_usage`, for example when `resources=0`.
  - Each `user_usage` item: `{owner, bytes, runs, used_gb}`.
- `disk` and `shared_roots[].disk` can be `null`. `shared_roots[].disk` is null when `exists` is false.
- GPU fields:
  - All backends have `index`, `uuid`, `name` and `totalMemory` (GiB).
  - CUDA adds `utilization` (%), `usedMemory` (GiB), `totalMemory`, `temperature`, `fanPercent`, `powerWatts` and `powerLimitWatts`. These come from nvidia-smi and any of them can be null.
  - MUSA adds the same set.
  - NPU adds `utilization`, `usedMemory`, `totalMemory`, `powerWatts` and `temperature`. It has no fan or power limit.
  - If probing fails or the node is CPU-only, there are no metric keys at all.
- The Hub adds three keys to each GPU:
  - `activeRun`: `{run_id, project, owner_name, status, progress, total_samples, description}` or `null`. It comes from the node's first 30 runs that have status `RUNNING`, mapped through each run's `allocated_gpu_ids`.
  - `zeroUtilSeconds`: a number rounded to 0.1, or `0`. It counts how long the card has been continuously at `utilization <= 0` **while occupied**. Occupied means an activeRun, a process on the card, or VRAM at or above the threshold.
  - `stalled`: `zeroUtilSeconds >= 1800`.
- Busy and free logic, used in `totals` and placement:
  - A card is busy if it has an `activeRun`, any process on that `gpuIndex`, or `usedMemory*1024 >= threshold`.
  - The threshold is 512 MiB. On NPU it is `max(4608, totalMiB*0.08)`.
- `processes[]`: `{gpuIndex, gpuUuid, pid, processName, usedMemory (GiB|null), username|null}`.
- `processError` is a string or null. It is set on CUDA only.
- `ssh_tunnel` is `null` unless the Hub manages an SSH tunnel for the node.

UI ("算力总览" tab):
- KPIs use `totals.*` and `by_gpu_model`.
- Each node card uses `node_id`, `online`, `status==='maintenance'`, `info.cloud_container`, `ssh_tunnel.{connected,target,ssh_port}`, `scheduler.status`, `info.platform_version`, `info.api_version`, `storage.disk.*`, `storage.shared_roots[].{name,path,disk.free_gb}`, `storage.user_usage[]`, `api_url`, `description` and `error`.
- Scheduler buttons use `scheduler.accepting_work` and `scheduler.auto_start`. The stop button passes `node_instance_id`.
- GPU cards use all the GPU and process fields above.
- The queue banner and wait-reason badges also read `nodes[].scheduler.status` and `resources`.
- Polled every 5 s while the tab is visible. Manual refresh uses `?fresh=1`.

#### `GET /api/v1/hub/nodes` (member; note: **no admin check**)
```json
{"nodes":[{"node_id":"lab-a100","api_url":"http://198.51.100.21:8787","node_instance_id":"6f1c...","status":"active",
           "description":"A100 x4","added_at":"2026-10-01T02:00:00+00:00","last_seen_at":"2026-12-21T08:15:00+00:00",
           "last_error":null,"last_info":{ "...last /api/v1/info payload..." : "..." }}]}
```
- The node token is never included.
- UI: not used.

### B.4 Runs, queue and tune lists (aggregate)

**Run row (`R`).** These are the node's raw `SELECT * FROM runs` columns, as listed in `RUNS_COLUMNS`. Every key is present and the values can be null.
```json
{
  "run_id":"run_118","project":"llm-sft","version":"v1","experiment_name":"sft-baseline",
  "description":"lr=2e-5 baseline","total_samples":10000,"status":"RUNNING","target_node":"auto",
  "environment":"alice-torch24","seed":42,
  "config_snapshot":"name: sft-baseline\ndescription: ...\nresources:\n  gpu_count: 1\n...",
  "resources":"{\"gpu_count\": 1, \"gpu_ids\": null, \"gpu_model\": \"A100\", \"accelerator_backend\": \"auto\", \"min_vram_gb\": 0.0, \"cpu_cores\": 4, \"ram_gb\": 32.0, \"estimated_minutes\": null}",
  "submitted_at":"2026-12-21T06:01:10+00:00","started_at":"2026-12-21T06:01:40+00:00","finished_at":null,
  "pid":41290,"exit_code":null,"error_message":null,"wait_reason":null,"git_commit":null,"prev_run_id":null,
  "progress":4200.0,"checkpoint_meta":null,"heartbeat_at":"2026-12-21T08:14:58+00:00",
  "python_executable":"/home/alice/.venvs/t24/bin/python","evaluation_results":null,
  "resume_requested":0,"resume_on_start":0,"priority":0,"owner_uid":1003,"owner_name":"alice",
  "yield_resume":0,"yield_target":null,"source_directory":"/srv/rexp-lab/runs/alice/llm-sft/v1/run_118/metadata/source",
  "run_dir":null,"allocated_gpu_ids":"[0]","allocated_device_uuids":"[\"GPU-1a2b...\"]","run_kind":"experiment",
  "queue_order":1187,"tune_yield":null,"research_topic":null,"study":null,"stage":null,
  "is_owner":true,"can_manage":true,
  "node_id":"lab-a100"
}
```
Notes on `R`:
- `resources`, `allocated_gpu_ids`, `allocated_device_uuids`, `checkpoint_meta` and `evaluation_results` are **JSON-encoded strings**, not arrays or objects.
  - For `run_kind=tune` rows, `allocated_gpu_ids` is rewritten to `json.dumps(sorted(devices of GRANTED/RELEASING trial leases))`, for example `"[0, 1]"`.
- `progress` is a float (REAL) or null. `total_samples` is an int or null. For tune rows it is the trial count, or null when unlimited.
- `run_id` has the form `run_\d+`, for example `run_007`. The node rejects anything else on `/runs/{id}` with 400 `"Invalid run ID"`.
- `is_owner` and `can_manage` are added by the Hub. `node_id` is added **only by the aggregate `/hub/runs` and `/hub/queue`**. The per-node proxy does not add it; the current UI adds it client-side.
- With owner scope (`mine=1`), `member_run` drops `yield_target` and trims `wait_reason` text such as `"; reserved by run_x"`.

#### `GET /api/v1/hub/runs` (member)
Query parameters:
- `status` (default `all`; forwarded, see the B.0 filter)
- `search` (forwarded)
- `owner` (Hub-side substring match on `owner_name`, case-insensitive)
- `limit_per_node` (default 20, clamped to 1–100; sent as `page_size` with `page=1`)
- `mine`

Node-side `search` matches every whitespace-separated term with `instr` against `description || run_id || project || owner_name`, lowercased.

Disabled nodes are skipped.
```json
{"runs":[R, R, ...],"errors":{"autodl-4090":"Node unreachable: ..."},"total":7}
```
- Rows are sorted by `submitted_at` descending across nodes.
- `total` is the number of rows returned, not the global total.
- There is no paging beyond `limit_per_node`.

UI ("实验" tab, all-nodes mode):
- Normal view: `?search&owner&status&limit_per_node=30[&mine=1]`.
- Queue view: also `?status=RUNNING&limit_per_node=25` for the running banner.
- Row fields read: `run_id`, `owner_name`, `is_owner`, `project`, `version`, `description`, `run_kind`, `status`, `progress`, `total_samples`, `priority`, `allocated_gpu_ids` (shown raw), `can_manage` and `node_id`.

#### `GET /api/v1/hub/queue` (member)
Query parameters:
- `search`: Hub-side, all terms must match `run_id project description owner_name`.
- `owner`
- `limit_per_node`: default 50, clamped to 1–100.
- `mine`

Queue row (`Q`) is `R` without `config_snapshot`, plus:
```json
{ "...R keys except config_snapshot...": "...",
  "queue_position": 1, "priority_run": false,
  "requested_gpu_count": 2, "requested_gpu_ids": null, "requested_gpu_model": "A100",
  "reserved_gpu_ids": [2,3], "reserved_gpu_count": 2,
  "is_owner": false, "can_manage": false, "node_id": "lab-a100" }
```
- Queue rows only have the queued statuses.
- `requested_*` come from the parsed `resources` JSON. For a tune parent row without a lease, `resources` is `{}`, so `requested_gpu_count` is `0` and the model is `null`.
- **Tune-trial lease rows** are rows from a RUNNING tune parent that has a `REQUESTED` lease. They are the parent `R` merged with these lease columns:
  - `lease_id`, `trial_id`, `pid`, `controller_pid`, `queue_order`, `resources` (lease JSON), `allocated_gpu_ids`, `allocated_device_uuids`, `wait_reason`, `created_at`
  - Overrides: `status: "WAITING_FOR_RESOURCE"`, `submitted_at = created_at`, `progress: null`, `total_samples: null`, and `priority = parent.priority + (tune_yield ? 1 : 0)`.
  - `run_id` is the **parent** run_id, so several rows can share one run_id. Use `lease_id` as the key.
- `queue_position`:
  - 1-based per node.
  - The aggregate is sorted by `(queue_position, node_id)`, so positions interleave across nodes.
- `priority_run` is true for the target of the active confirmed priority plan.

UI (queue view): `queue_position`, `priority_run`, `lease_id` (Trial badge), `requested_gpu_count`, `requested_gpu_model`, `reserved_gpu_ids`, `priority`, `wait_reason` (classified by substring: external, disk, environment|python, reserv, vram|memory, gpu|device|resource|free, window|schedule), `project`, `description`, `run_kind`.

#### `GET /api/v1/hub/tune` (member)
- Query: `owner`, `mine`.
- Response: `{"searches":[S,...],"errors":{},"total":n}`, sorted by `submitted_at` (falling back to `updated_at`) descending.
- Search summary (`S`) is `search_details(include_trials=False)` from `tune-summary.json`, plus the run fields:
```json
{
  "schema_version":1,"run_id":"run_121","description":"lr/wd sweep",
  "search":{"num_samples":40,"yield_to_normal":true,"metric_labels":{"val_acc":"验证准确率"},
            "parameter_labels":{"lr":"学习率"},"trial_description":"lr={lr}, wd={wd}",
            "ram_gb_per_trial":8,"max_concurrent_trials":4,"gpus_per_trial":1,"cpus_per_trial":4,
            "metrics":{"val_acc":"max","latency_ms":"min"},"search_algorithm":"optuna","scheduler":"fifo",
            "space":{"lr":{"type":"loguniform","values":null,"low":1e-5,"high":1e-3},
                     "wd":{"type":"choice","values":[0,0.01,0.1],"low":null,"high":null}},
            "time_budget_seconds":null,"max_failures":0,"asha_max_t":100,"asha_grace_period":1,"asha_reduction_factor":3.0},
  "pareto_trial_ids":["a1b2c_00003","a1b2c_00011"],
  "counts":{"PENDING":2,"RUNNING":4,"PAUSED":0,"TERMINATED":17,"ERROR":1},
  "total_trials":40,"updated_at":"2026-12-21T08:14:30+00:00",
  "trial_priority":1,
  "status":"RUNNING","project":"cv-cls","version":"v2","owner_uid":1004,"owner_name":"bob",
  "allocated_gpu_ids":[0,1,2,3],"waiting_trials":2,"environment":"default",
  "submitted_at":"2026-12-20T13:00:00+00:00","error_message":null,"wait_reason":null,
  "is_owner":false,"can_manage":false,"node_id":"lab-a100"
}
```
- `allocated_gpu_ids` here is a **real array**, not a string.
- `counts` keys come from the snapshot. `CANCELLED` may be missing or present.
- If the snapshot can't be read, `S` falls back to:
  - `{run_id, description, status, error_message:"Search snapshot unavailable: ...", owner_uid, owner_name, counts:{}, total_trials, search:null, is_owner, can_manage, node_id}`
  - This fallback has no `project`.
- UI ("参数搜索" tab): `counts.{TERMINATED,ERROR,CANCELLED,RUNNING,PENDING}`, `total_trials`, `is_owner`, `search.{search_algorithm,scheduler,yield_to_normal}`, `node_id`, `run_id`, `owner_name`, `project`, `description`, `status` and `waiting_trials`.

### B.5 Placement and auto-submit

#### `POST /api/v1/hub/placement/preview` (member)
Body fields:
- `config` (YAML text)
- `gpu_count`, `gpu_model`, `min_vram_gb` (default 0)
- `accelerator_backend` (default `"auto"`)
- `environment`
- `target_node`

When `config` is given, values are filled from its `resources`, `environment` and `target.node`. Explicitly passed values win. A fresh overview is always forced.
```json
{"selected_node":"lab-a100",
 "requirements":{"gpu_count":1,"gpu_model":"A100","min_vram_gb":0.0,"accelerator_backend":"auto","environment":"default","target_node":"auto"},
 "candidates":[{"node_id":"lab-a100","backend":"cuda","matching_gpus":4,"free_matching_gpus":1,"can_run_immediately":true,
                "scheduler_accepting":true,"queued_runs":3,"reason":"1/4 matching GPU(s) free now"}],
 "rejected":[{"node_id":"autodl-4090","reason":"node status is maintenance"}]}
```
- `candidates` is sorted best-first.
- For a CPU-only request, the candidate `reason` is `"CPU node (queued=N)"`.
- UI: not used.

#### `POST /api/v1/hub/submit` (member)
- Body (up to 80 MiB):
  - `{"project": str, "version"?: "v1", "config": "<yaml>", "archive_tar_gz": "<base64>"}`
  - or `files: {"relpath": "<base64>", ...}` instead of the archive.
  - Optional: `target_node`.
- The source must contain `experiment/experiment.py`, or `experiment/trainable.py` for a tune config.
- Response: the new run record as created by the node, plus `selected_node` and `placement` (the preview object above):
```json
{"run_id":"run_119","project":"llm-sft","version":"v1","owner_uid":1003,"owner_name":"alice","priority":0,"run_dir":null,
 "source_directory":"...","description":"...","experiment_name":"...","config_snapshot":"...","run_kind":"experiment",
 "status":"PENDING","target_node":"auto","seed":42,"environment":"default","resources":"{...}",
 "submitted_at":"...","total_samples":10000,"research_topic":null,"study":null,"stage":null,
 "selected_node":"lab-a100","placement":{"...":"..."}}
```
- With no eligible node, the response is 422.
- UI: not used. Submit currently happens through the CLI.

### B.6 Users, audit and join tokens (admin)

#### `GET /api/v1/hub/users`
```json
{"users":[{"username":"alice","role":"member","server_username":"alice","server_uid":1003,"enabled":true,"created_at":"2026-10-02T01:00:00+00:00"}]}
```
- Sorted by username.
- **Per-node UID bindings are not exposed by any route.** The `user_node_bindings` table is internal; see C.
- UI ("成员与审计" tab): `username`, `server_uid`, `server_username`, `role`.

#### `POST /api/v1/hub/users` (create; actually an **upsert**)
- Body: `{"username": str, "password": str, "role"?: "member"|"admin", "server_username"?: str|null, "server_uid"?: int|""|null}`
- Validation:
  - `username` must match `[A-Za-z0-9_.-]{1,64}`.
  - `server_username` must match `[a-z_][a-z0-9_-]{0,31}`. It defaults to `username`.
  - `server_uid` must be > 0.
  - The password must be at least 6 characters.
- If the username already exists, its role, server fields and password are overwritten.
- Response: the user object, i.e. `{username, role, server_username, server_uid, enabled, created_at}`.
- UI: the create-user form.

#### `POST /api/v1/hub/users/{username}` (update)
- Body (all optional):
  - `new_username`
  - `password`: falsy means unchanged.
  - `role`
  - `server_username`: empty means unchanged.
  - `server_uid`: an int sets it. The key present with value `null` or `""` **clears** it.
  - `enabled`: bool.
- Renaming migrates sessions, bindings and notifications. A role change updates that user's live web sessions.
- Response: the user object.
- UI: the edit-user modal. It sends `{new_username, server_uid: int|null, server_username, password: str|null, role}`.
  - Because the key is always sent, an empty UID box clears the UID.

#### `GET /api/v1/hub/audit`
- Query: `limit` (default 100, clamped to 1–500).
```json
{"entries":[{"id":812,"at":"2026-12-21T08:15:02+00:00","actor":"admin","role":"admin","action":"node.post.runs.run_118.actions.pause",
             "target_node":"lab-a100","target_run":"run_118","detail":{"body_keys":[]}}]}
```
- Ordered by id, descending.
- `detail` is the parsed JSON object, or the raw string, or null.
- Action values the code writes:
  - Auth: `auth.login`, `auth.logout`, `auth.password_change`, `auth.mcp_token.create`, `auth.mcp_token.revoke`
  - Users and settings: `user.upsert`, `user.update`, `settings.smtp.update`
  - Nodes: `node.register`, `node.join`, `node.join_token.create`, `node.status`, `node.remove`, `node.ssh_tunnel.update`, `node.remote_upgrade`, `node.remote_restart`, `node.submit`
  - Proxied POSTs: `node.post.<subpath parts joined by '.'>`, for example `node.post.scheduler` or `node.post.tune.run_121.policy`.
- UI: `?limit=40`. It reads `at`, `actor`, `role`, `action`, `target_node` and `target_run`.

#### `POST /api/v1/hub/join-tokens`
- Body:
  - `hub_url`: default `"http://<HUB_HOST>:8800"`.
  - `ttl_seconds`: default 900, clamped to 60–86400.
  - `node_id`: hint.
  - `node_host`: must not contain shell metacharacters.
  - `node_port`: 1–65535.
  - `auto_start`: bool.
  - `description`.
```json
{"join_token":"q7...","created_by":"admin","node_id_hint":"lab-h20","description":"H20 x8","expires_at":1766306400.0,"ttl_seconds":900.0,
 "hub_url":"http://198.51.100.2:8800","node_host":"198.51.100.31","node_port":null,
 "command":"sudo bash tools/lab-node/install-lab-node.sh --join http://198.51.100.2:8800 --join-token q7... --host 198.51.100.31 --allow-http --start-scheduler --enable-boot --node-id lab-h20 --description \"H20 x8\"",
 "steps":["1. 在新算力服务器上克隆或进入 REXP 仓库目录（确认硬件驱动就绪）。","2. 直接复制下方完整命令...","3. ...","4. ..."]}
```
UI ("新节点接入" tab, join form): it sends `{hub_url: location.origin, node_host, node_id|null, auto_start, description, ttl_seconds:900}` and reads `steps` and `command`.

### B.7 Nodes: register, join, status, delete, deploy (admin)

#### `POST /api/v1/hub/nodes` (register; admin)
- Body: `{api_url?, token?, node_id?, description?, connection_code?, ssh_command?, ssh_password?}`
  - `connection_code` has the form `rexp-node://<base64url JSON {v,api_url,token,node_id,description}>`. Explicitly passed fields win over the code.
  - With `ssh_command`, the Hub opens a managed SSH tunnel and rewrites `api_url` to `http(s)://127.0.0.1:<local_port>`.
  - The Hub probes the node's `/api/v1/info`.
  - `node_id` must match `[A-Za-z0-9_.-]{1,80}`.
- Response: the node record, plus `ssh_tunnel` when a tunnel was set up:
```json
{"node_id":"autodl-4090","api_url":"http://127.0.0.1:40123","node_instance_id":"9a0e...","status":"active","description":"AutoDL 4090",
 "added_at":"...","last_seen_at":"...","last_error":null,"last_info":{"...":"/api/v1/info payload"},
 "ssh_tunnel":{"managed":true,"target":"root@connect.westb.example.com","ssh_port":21595,"local_port":40123,"remote_port":8787,"connected":true,"last_error":null}}
```
- UI: the "单向接入" form. It sends `{connection_code, api_url, ssh_command, ssh_password, description}` and reads `res.node_id`.

#### `POST /api/v1/hub/nodes/join` (no session; join token)
- Body: `{"join_token", "api_url", "token", "node_id"?, "description"?}`
- Response: the node record.
- Called by the node install script. The UI does not use it.

#### `POST /api/v1/hub/nodes/{node_id}/status` (admin)
- Body: `{"status": "active"|"maintenance"|"disabled"}`
- Response: the node record without `ssh_tunnel`. The overview cache is cleared.
- What each status does:
  - `maintenance`: proxied reads and run actions still work. Only `POST .../submit` is refused with 503, and placement rejects the node.
  - `disabled`: every proxied call returns 503, the node is skipped in aggregates, and the overview reports it offline.
- UI: the 维护 / 恢复 button sends `{status:'maintenance'|'active'}`. There is no button for `disabled`.

#### `DELETE /api/v1/hub/nodes/{node_id}` (admin)
- Response: `{"removed": "lab-a100"}`. This also removes the managed tunnel and the user bindings.
- UI: the 移除 button.

#### `GET /api/v1/hub/nodes/{node_id}/deploy` (admin)
- Query (all optional):
  - `root_dir`: must match `^/[A-Za-z0-9_./-]{1,160}$` with no `..`, otherwise 400.
  - `cloud_container`: `1`, `true` or `yes`.
  - `auto_start`: `1`, `true` or `yes`.
  - When omitted, the current values are used: `last_info.platform_root` (default `/srv/rexp-lab`), `last_info.cloud_container`, and the cached overview's `scheduler.auto_start` (default true).
```json
{"node_id":"autodl-4090","description":"AutoDL 4090","root_dir":"/root/autodl-tmp/rexp-lab","current_root_dir":"/root/autodl-tmp/rexp-lab",
 "host":"127.0.0.1","port":8787,"cloud_container":true,"auto_start":true,"has_ssh_tunnel":true,
 "ssh_tunnel":{"enabled":true,"ssh_command":"ssh -p 21595 root@connect.westb.example.com","has_password":true,
               "connected":true,"last_error":null,"local_port":40123,"remote_port":8787},
 "upgrade_command":"/opt/rexp-lab/runtime/bin/rexp api upgrade",
 "restart_command":"/opt/rexp-lab/runtime/bin/rexp api restart"}
```
- Without a tunnel, `ssh_tunnel` is `{"enabled":false,"ssh_command":"","has_password":false,"connected":false,"last_error":null,"local_port":null,"remote_port":8787}`.
- Commands:
  - Non-cloud nodes get a `sudo ` prefix.
  - `upgrade_command` gets `--root X`, `--cloud-container|--multi-user` and `--autostart|--no-autostart` appended only when the value differs from the current one.
- UI: the node config modal ("配置 / 更新"). It reopens with `?root_dir&cloud_container=0|1&auto_start=0|1` while editing.
  - Fields read: `root_dir`, `current_root_dir`, `description`, `cloud_container`, `auto_start`, `host`, `port`, `has_ssh_tunnel`, `ssh_tunnel.{enabled,connected,local_port,remote_port,last_error,ssh_command,has_password}`, `upgrade_command` and `restart_command`.

#### `POST /api/v1/hub/nodes/{node_id}/deploy` (admin)
Four modes, selected by the body:
1. **Description only:** `{"description": "..."}` with no `remote_action`.
   - Saves the description, then returns `{"ok": true, "spec": <GET shape>}`.
   - `root_dir`, `cloud_container` and `auto_start` in the body only shape the returned spec. They are not persisted.
2. **Reconnect SSH:** `{"remote_action":"reconnect_ssh","ssh_command": str, "ssh_password"?: str, "clear_ssh_password"?: bool, "remote_port"?: int}`.
   - An empty `ssh_command` removes the tunnel.
   - A non-empty password replaces the stored one. An empty password keeps it.
   - Returns `{"ok": true, "spec": <GET shape, recomputed with defaults>}`.
   - Errors give 400 `"SSH 隧道重连失败: ..."`.
3. **Remote upgrade or restart:** `{"remote_action":"upgrade"|"restart", "root_dir"?, "cloud_container"?: bool, "auto_start"?: bool, "description"?}`.
   - Requires a Hub-managed SSH connection, otherwise 400.
   - Runs the script over SSH with a 120 s timeout.
   - Returns:
   ```json
   {"ok":true,"spec":{"...GET shape...":"..."},"execution":{"ok":true,"returncode":0,"stdout":"...(last 4000 chars)","stderr":"...(last 2000)"}}
   ```
   - A non-zero exit gives 400 `"远程执行失败: <tail>"`.
4. Any other `remote_action` gives 400 `"remote_action must be 'upgrade' or 'restart'"`.

UI:
- `saveNodeDescOnly` sends `{description}`.
- `saveAndReconnectSsh` sends `{remote_action:'reconnect_ssh', ssh_command, ssh_password, remote_port: spec.port}` and reads `res.spec`.
- `runNodeRemoteDeploy` sends `{remote_action, root_dir, cloud_container, auto_start, description}` and reads `res.execution.stdout` and `.stderr`, and `res.spec`.

### B.8 Proxied node routes: `/api/v1/hub/nodes/{node_id}/<subpath>`

The Hub forwards to `<api_url>/api/v1/<subpath>`, using the node token and an `X-REXP-Actor: role:username` header.
- `/status` and `/deploy` (six-segment paths) are Hub-local; see B.7.
- **GET:** any subpath is forwarded. Only the ones listed below exist on the node; anything else gives node 404 `"Endpoint not found"`.
- **POST:** only `submit`, `scheduler`, `tune/{rid}/policy` and `runs/{rid}/actions/{action}` are allowed. Every other POST gives a Hub 404 `"Endpoint not found"`.
- **DELETE:** returns 405.
- Response post-processing on GET:
  - If the payload has a list `runs`, every row gets `is_owner` and `can_manage`. An `owner` query param filters the rows by `owner_name` substring, and in that case `total` becomes the filtered count.
  - If the payload has a list `searches`, the rows are annotated and filtered the same way.
  - For `runs/{rid}` and `tune/{rid}` (two segments), the object itself is annotated.
- The `mine=1` scope applies when the first segment is `runs`, `queue`, `tune` or `status`.

**GET routes**

| Subpath | Role | Query | Response |
|---|---|---|---|
| `info` | member | – | `info` object as in the overview |
| `status` | member | `mine` | `{"schema_version":1,"platform_version","platform_root","node_id","auto_evaluate":bool,"scheduler":{...scheduler_info, "auto_start"},"node":{"node_id","hostname","os","cpu_cores","ram_gb","gpu_name","gpu_count","gpu_vram_mb","gpu_driver","gpu_devices":[...],"accelerator_backend","accelerator_probe_error","device_policy":{...}},"autostart":{"supported","installed","enabled","active","boot_ready","manager","platform_root","log_path","unit_name"?,"unit_path"?,"scope"?,"message"?},"runs_by_status":{"RUNNING":2,...}}`. With `mine`, `runs_by_status` is owner-scoped. |
| `resources` | member | – | raw `resources` as in the overview, **without** `activeRun`, `zeroUtilSeconds` or `stalled` (those are only added in `/hub/overview`) |
| `assets` | member | – | `{"models":[{...manifest, "kind":"model","name","path", "status"?, "size_bytes"?}],"datasets":[...],"storage":{...storage_info}}` |
| `accounts/resolve` | **admin** | `username` | `{"username","uid","gid"}`, or `{"username","uid","gid","cloud_container":true}` |
| `runs` | member | `page`=1, `page_size`=30 (1..100), `status`, `search`, `kind`=all/experiment/tune, `owner`, `mine` | `{"schema_version":1,"runs":[R...],"page":1,"page_size":30,"total":57}`. Rows carry `is_owner`/`can_manage` but **no `node_id`**. `total` is the node-side total for the query, or the filtered count when `owner` is given. |
| `queue` | member | `page`, `page_size`, `owner`, `mine` | `{"runs":[Q...],"page":1,"page_size":30,"total":5}`. There is no `schema_version` and no `node_id`. `search` is **not** supported here. |
| `tune` | member | `owner`, `mine` | `{"schema_version":1,"accelerator_backends":["cpu","cuda","npu","musa"],"searches":[S...]}`. There is no `node_id`. |
| `scheduler` | member | – | `{...scheduler_info, "auto_start": bool, "embedded"?: bool}` |
| `runs/{rid}` | member | `mine` | run detail `D`; see below |
| `runs/{rid}/priority-plan` | **admin** | – | plan `P`; see below |
| `runs/{rid}/storage` | member | – | cleanup preview `C` with `dry_run: true`; see below |
| `runs/{rid}/logs` | member | `lines` (1–1000, default 100) | `{"schema_version":1,"run_id","status","path","exists":bool,"text":"...last N lines of logs/experiment.log","stderr_text":"...last N lines of logs/runner.err"}` |
| `runs/{rid}/results` | member | – | `{"schema_version":1,"run_id","status","error_message","evaluation_results":obj\|null,"analysis_summaries":{"analysis/summary.json":{...}},"files":[{"path":"evaluation/metrics.json","category":"evaluation\|analysis\|artifacts","size":123}]}` |
| `runs/{rid}/file` | member | `path` (relative inside run dir; no `..` or symlinks), `max_bytes` (default 262144, clamped to 1024–524288) | `{"schema_version":1,"run_id","path","size","truncated":bool,"text"}`. Binary files give 400. For example, `path=metadata/provenance.json`, `metadata/config.yaml` or `metadata/environment.json` read the provenance files. |
| `tune/{rid}` | member | – | tune summary `S` (node form; no `node_id`; annotated), plus `"query_version":1` |
| `tune/{rid}/trials` | member | `page`=1, `page_size`=30 (1..100), `sort` (`default` \| `time:newest` \| `time:oldest` \| `metric:<objective>`), `status` (`all` \| `pareto` \| a trial status), `query` (≤500 chars), `active` (`'1'` means only RUNNING/PAUSING) | trial page `T`; see below |
| `tune/{rid}/charts` | member | `metric` (must be an objective key) | analytics `A`; see below |
| `tune/{rid}/trial/{trial_id}` | member | – | `{"schema_version":1,"run_id","trial":<full trial row>,"updated_at"}` |

There is **no** separate `metrics`, `provenance` or `config` endpoint:
- The config snapshot is `D.config_snapshot`, a YAML string.
- Evaluation metrics are in `results.evaluation_results`.
- Provenance can be read through `runs/{rid}/file?path=metadata/provenance.json`.
- The node service's `run_metrics` and `run_analysis_result` are not routed over HTTP.

**Run detail `D`** (`GET runs/{rid}`): `services.get_run`, annotated.
```json
{"schema_version":1, "...all R columns...": "...",
 "checkpoint":{"latest":{"file":"ckpt_000004200.pt","progress":4200,"saved_at":"2026-12-21T08:10:00+00:00","size":1834567,"tag":null},
               "can_resume":false,"resume_blocked_reason":"Only PAUSED/RECOVERABLE runs can be resumed","progress_since_checkpoint":0},
 "priority_run":false,
 "management":{"schema_version":1,"actions":{
     "pause":{"enabled":true,"reason":"Only RUNNING runs can be paused"},
     "resume":{"enabled":false,"reason":"Only PAUSED/RECOVERABLE runs can be resumed"},
     "cancel":{"enabled":true,"reason":null},
     "clean":{"enabled":false,"reason":"Only terminal runs can be cleaned"}},
   "process_alive":true},
 "scheduler":{"status":"RUNNING","recorded_status":"RUNNING","pid":41231,"alive":true,"stale":false,"accepting_work":true},
 "progress_unit":"samples",
 "storage_cleanup":[{"operation_id":"...","at":"...","state":"completed","run_id":"run_090","entries":[...],"cleared_directories":["checkpoints","artifacts"]}],
 "run_dir":"/srv/rexp-lab/runs/alice/llm-sft/v1/run_118",
 "log":"/srv/rexp-lab/runs/alice/llm-sft/v1/run_118/logs/experiment.log",
 "results":["/srv/.../artifacts","/srv/.../evaluation","/srv/.../analysis"],
 "is_owner":true,"can_manage":true}
```
- `checkpoint.latest` is null when there is no valid checkpoint.
- `progress_unit` is `"trials"` for tune runs.
- `run_dir` here is always the resolved path; it overrides the null `run_dir` column.
- `scheduler` here has no `auto_start`.
- UI drawer reads:
  - `run_kind`, `status`, `is_owner`, `owner_name`, `project`, `version`, `description`, `can_manage`
  - `checkpoint.can_resume`, `priority`, `progress`, `total_samples`, `error_message`, `wait_reason`
  - `environment`, `allocated_gpu_ids`, `submitted_at`, `started_at`, `finished_at`, `allocated_device_uuids`, `config_snapshot`
  - `checkpoint.exists`, `.valid` and `.progress`, which **do not exist**; see C.

**Priority plan `P`** (`GET runs/{rid}/priority-plan`; admin):
```json
{"target":"run_120","gpu_ids":[0,1],"gpu_uuids":["GPU-1a2b...","GPU-3c4d..."],"pause":[{"run_id":"run_118","pid":41290}],"affected":["run_118"]}
```
- Errors give 400. Examples: `"Another priority run is already active on this node"`, `"The node scheduler must accept work before scheduling a priority run"`, `"Select a queued GPU experiment"` (tune runs and non-queued runs), and `"Priority run requires at least one GPU or NPU"`.
- UI: the "优先让位" preview. It reads `gpu_ids` and `pause[].run_id`.

**Cleanup preview `C`** (`GET runs/{rid}/storage`):
```json
{"schema_version":1,"run_id":"run_090","run_dir":"/srv/...","dry_run":true,"eligible":true,"blocked_reason":null,
 "entries":[{"path":"checkpoints","exists":true,"bytes":8589934592,"disk_bytes_estimate":8590000000,"files":12},
            {"path":"artifacts","exists":true,"bytes":10485760,"disk_bytes_estimate":10490000,"files":40}],
 "bytes":8600420352,"disk_bytes_estimate":8600490000,
 "preserved":["run record","research scripts/configs","metadata","logs","evaluation","analysis","checkpoints/artifacts directory shells"],
 "warning":"All checkpoint and artifact contents are permanently deleted, ..."}
```
- UI: `previewClean` reads `reclaimable_bytes ?? total_bytes`. **Both keys are missing**; see C.

**Trial page `T`** (`GET tune/{rid}/trials`):
```json
{"schema_version":1,"run_id":"run_121","page":1,"page_size":25,"total":23,"updated_at":"...","active":false,
 "trials":[{"trial_id":"a1b2c_00003","number":3,"display_name":"尝试 0003","description":"lr=0.00031, wd=0.01",
            "status":"TERMINATED","submitted_at":"...","started_at":"...","execution_started_at":"...","finished_at":"...",
            "allocated_gpu_ids":[1],"visible_devices":"1","progress":5000,"total_samples":5000,"progress_unit":"samples",
            "wait_reason":null,"parameters":{},"history":[],"metrics":{"val_acc":0.913,"latency_ms":12.4}}]}
```
- List rows contain only the `LIST_FIELDS` keys that exist on the row.
  - `execution_started_at`, `visible_devices` and `allocated_gpu_ids` are present only if the trial runtime or lease supplied them.
  - `allocated_gpu_ids` is a real array, set only while the lease is GRANTED.
- `parameters` and `history` are always the empty placeholders `{}` and `[]`.
- `metrics` is limited to objective keys with finite values.
- UI (tune drawer):
  - Two calls: `active=1&page=1&page_size=50`, and `active=0&page&page_size=25&sort&status&query`.
  - Reads: `trials[].{trial_id, number, display_name, description, wait_reason, status, progress, total_samples, metrics, allocated_gpu_ids, finished_at, submitted_at}`, `total`, `page`, `page_size`.

**Analytics `A`** (`GET tune/{rid}/charts?metric=val_acc`): the summary keys of the search, from the full `tune.json` minus `trials`, plus:
```json
{"...search summary keys (search, counts, pareto_trial_ids, total_trials, status, project, ...)": "...",
 "trials":[{"...list row...":"", "parameters":{"lr":0.00031,"wd":0.01}}],
 "analytics":{"metric":"val_acc","successful":17,"sampled":17,
              "histogram":[{"low":0.81,"high":0.8191,"count":2}],
              "optimization":[{"x":1,"y":0.83,"best":0.83,"id":"a1b2c_00001","label":"尝试 0001"}],
              "best":{"...list row of best trial...":""}}}
```
- `histogram` has 12 bins, or 1 bin when all values are equal.
- `optimization` is sampled to at most 350 points.
- `trials` contains up to 300 sampled rows plus the 20 leaders, with `parameters` filled and `_rexp` removed.
- `best` can be null.
- An unknown metric gives 400.
- UI reads: `analytics.best.{metrics,display_name,trial_id}`, `analytics.optimization`, `analytics.successful`, `analytics.histogram`, and `trials[].{metrics,trial_id,display_name}` for the Pareto plot.

**Trial detail** (`GET tune/{rid}/trial/{trial_id}`): the `trial` object is the full presented row.
- Base keys: `trial_id`, `parameters` (includes `_rexp`), `history`, `submitted_at`, `started_at`, `metrics` (all numeric results), `status`, `updated_at`, `error`, `finished_at`, `duration_seconds`.
- Plus any keys from `runtime.json`.
- Plus the presentation keys `number`, `display_name`, `description`, `parameter_summary`.
- Plus the tracking keys `progress`, `total_samples`, `progress_unit`, `priority`, and `wait_reason`/`allocated_gpu_ids` when applicable.
- `history` items have the form `{"at": ISO, "iteration": n, "metrics": {<objective>: value}}`. They are capped at 128 per trial.
- UI ("Trial 详情" modal) reads `parameters`, `metrics`, `history[].training_iteration` and `history[][metric]` (**shape mismatch**; see C), plus `status`, `trial_id`, `duration_seconds`, `description`, `submitted_at`, `execution_started_at`, `finished_at` and `display_name`.

**Tune summary used by the UI** (`GET tune/{rid}`): reads `search.{metrics, metric_labels, search_algorithm, scheduler, max_concurrent_trials, gpus_per_trial, yield_to_normal}`, `trial_priority`, `counts`, `total_trials`, `waiting_trials` and `pareto_trial_ids`.

**POST routes**

| Subpath | Role | Body | Response |
|---|---|---|---|
| `submit` | member; refused in maintenance (503) | `{project, version?, config, archive_tar_gz \| files}`. The Hub overwrites `owner_uid`/`owner_name` from the resolved identity. | node run record (same as `/hub/submit` without `selected_node`/`placement`) |
| `scheduler` | **admin** | `{"action":"start"}` \| `{"action":"stop","confirmNodeId":"<node_instance_id>"}` \| `{"action":"autostart","enabled":bool}` | **start** (embedded): `{"requested":"start","pid":123,"mode":"embedded","message":"已在节点守护进程内启动本机调度器；手动暂停的实验保持暂停。"}`; if it is already running: `{...scheduler_info,"mode":"embedded"}` or bare `scheduler_info`. **stop**: `{...scheduler_info,"requested":"stop","mode":"embedded"\|"external","message":"节点将请求实验保存检查点；..."}`; a wrong `confirmNodeId` gives 400. **autostart**: `{...scheduler_info,"auto_start":bool,"boot_unit":str\|null,"requested":"autostart"}`; enabling it also starts the embedded scheduler. On an `api-only` node (no controller), start returns `{"requested":"start","pid","message"}` and autostart is unchanged. |
| `tune/{rid}/policy` | owner or admin | `{"yield_to_normal": bool}` (must be a real boolean, otherwise 400) | `{"run_id":"run_121","yield_to_normal":true,"trial_priority":1,"effective":"next_dispatch"}` |
| `runs/{rid}/actions/pause` | owner or admin | `{}` | `R` row + `"pause":{"requested":true,"cooperative":true}` (status becomes `PAUSING`). Only valid when RUNNING or PAUSING. |
| `runs/{rid}/actions/resume` | owner or admin | `{}` | `R` row (status becomes `PENDING`, `resume_requested:1`). Only PAUSED or RECOVERABLE with a valid checkpoint. |
| `runs/{rid}/actions/cancel` | owner or admin | `{"confirmRunId":"<rid>"}` (**required**, otherwise 400 `"Confirm the target run ID before this operation"`) | `R` row (status `CANCELLED`, `wait_reason:"cancelled by user"`) + `"cancellation":{"requested":true,"process_alive":bool}` |
| `runs/{rid}/actions/clean` | owner or admin | `{"confirmRunId":"<rid>"}` (required) | `C` with `dry_run:false` + `"cleared_directories":["checkpoints","artifacts"],"audit_log":"<path>"`. A non-terminal run gives 400. |
| `runs/{rid}/actions/retry` | owner or admin | `{}` | the new `R` row (new `run_id`, `prev_run_id`=old, `status:"PENDING"`) |
| `runs/{rid}/actions/evaluate` | owner or admin | `{"script"?: "<evaluator name>"}` (defaults to config `evaluation` list) | `{"<evaluator>": {...metrics dict}}`, also written to `evaluation/metrics.json` |
| `runs/{rid}/actions/analyze` | owner or admin | `{"script"?: "<analysis name>"}` | `{"<script>": <script return value>}` |
| `runs/{rid}/actions/priority` | **admin** | `{"priority": int -100..100}` | `{"run_id":"run_120","priority":-5,"effective":"next_dispatch"}` |
| `runs/{rid}/actions/expedite` | **admin** | `{"confirmation": P}`. This must equal a fresh preview **exactly**, otherwise 400 `"The GPU allocations changed. Review the updated plan before confirming"`. | `P` (the confirmed plan) |

Any other action:
- At the Hub, anything outside the 9 actions gives 400 `"Unsupported run action: x"`.
- The node also has `yield`, but it always errors, and the Hub blocks it anyway.

How the current UI calls these:
- `runAction`:
  - pause and resume send `{}`. cancel sends `{confirmRunId}`.
  - Shown when `can_manage` is true: pause if RUNNING; resume if PAUSED or RECOVERABLE (disabled when `checkpoint.can_resume===false`); cancel if PENDING, WAITING_*, RUNNING or PAUSING.
- `executeRetry`: sends `{}` and reads `created.run_id`.
- `executeClean`: sends `{confirmRunId}`.
- `editPriority`: sends `{priority}`. Admin only.
- Expedite:
  - Admin only.
  - Shown for queued non-tune runs.
  - GET `priority-plan`, then POST `{confirmation: plan}`.
- Scheduler buttons: `{action:'start'}`, `{action:'stop', confirmNodeId: n.node_instance_id}` and `{action:'autostart', enabled}`. Admin only. The UI then refreshes the overview with `fresh`.
- Tune yield toggle: `{yield_to_normal: bool}`. Shown when `can_manage` is true.
- The current UI never calls: `submit`, `evaluate`, `analyze`, `results`, `file`, `assets`, `info`, `status`, per-node `resources`, `GET scheduler`, per-node `tune` list, `accounts/resolve`, `/hub/placement/preview`, `/hub/submit`, `GET /hub/nodes`, `/hub/health`, or `DELETE /auth/mcp-token`.

### B.9 Full route index

Hub-local (31):

```
GET    /api/v1/hub/health                         public
POST   /api/v1/hub/auth/login                     public
POST   /api/v1/hub/auth/logout                    public(token optional)
POST   /api/v1/hub/nodes/join                     public(join_token)
GET    /api/v1/hub/auth/me                        member
POST   /api/v1/hub/auth/password                  member
GET    /api/v1/hub/auth/mcp-token                 member
POST   /api/v1/hub/auth/mcp-token                 member   ({ttl_days} | {action:"revoke"})
DELETE /api/v1/hub/auth/mcp-token                 member
GET    /api/v1/hub/notifications/me               member
POST   /api/v1/hub/notifications/me               member
POST   /api/v1/hub/notifications/test             member
GET    /api/v1/hub/settings/smtp                  admin
POST   /api/v1/hub/settings/smtp                  admin
GET    /api/v1/hub/overview                       member   ?resources=0 ?fresh=1
GET    /api/v1/hub/runs                           member   ?status ?search ?owner ?limit_per_node ?mine
GET    /api/v1/hub/queue                          member   ?search ?owner ?limit_per_node ?mine
GET    /api/v1/hub/tune                           member   ?owner ?mine
POST   /api/v1/hub/placement/preview              member
POST   /api/v1/hub/submit                         member
POST   /api/v1/hub/join-tokens                    admin
GET    /api/v1/hub/nodes                          member
POST   /api/v1/hub/nodes                          admin
GET    /api/v1/hub/users                          admin
POST   /api/v1/hub/users                          admin
POST   /api/v1/hub/users/{username}               admin
GET    /api/v1/hub/audit                          admin    ?limit
DELETE /api/v1/hub/nodes/{node_id}                admin
POST   /api/v1/hub/nodes/{node_id}/status         admin
GET    /api/v1/hub/nodes/{node_id}/deploy         admin    ?root_dir ?cloud_container ?auto_start
POST   /api/v1/hub/nodes/{node_id}/deploy         admin
```

Proxied under `/api/v1/hub/nodes/{node_id}/`:

```
GET  info | status | resources | assets | accounts/resolve(admin) | runs | queue | tune | scheduler
GET  runs/{rid} | runs/{rid}/priority-plan(admin) | runs/{rid}/storage | runs/{rid}/logs | runs/{rid}/results | runs/{rid}/file
GET  tune/{rid} | tune/{rid}/trials | tune/{rid}/charts | tune/{rid}/trial/{trial_id}
POST submit | scheduler(admin) | tune/{rid}/policy
POST runs/{rid}/actions/{pause|resume|cancel|clean|retry|evaluate|analyze|priority(admin)|expedite(admin)}
```

---

## C. Places where the current UI and the backend disagree, or the contract is uncertain

1. **`run.checkpoint.exists`, `.valid` and `.progress` are not in the backend response.**
   - The backend sends `checkpoint: {latest: {file, progress, saved_at, size, tag} | null, can_resume, resume_blocked_reason, progress_since_checkpoint}`.
   - Because of this, the current drawer always shows "无断点". Use `checkpoint.latest` (non-null means valid) and `checkpoint.latest.progress`.
2. **Clean preview size:** the UI reads `reclaimable_bytes ?? total_bytes`, but the backend returns `bytes` and `disk_bytes_estimate`. It also returns `eligible`, `blocked_reason` and `entries[]`, which the UI ignores. The current UI therefore always shows 0 B.
3. **Trial history chart:** the UI reads `history[i].training_iteration` and `history[i][metric]` as flat keys.
   - The backend `SearchSnapshot.record` writes `{at, iteration, metrics: {objective: value}}`.
   - As a result, the per-trial curve never renders.
   - The correct access is `h.iteration` and `h.metrics[metric]`.
   - `training_iteration` only exists inside the flat `trial.metrics`, which holds the last result.
4. **`trial.execution_started_at`:**
   - Listed in `LIST_FIELDS`, but no code I read sets it. It can only come from `artifacts/tune/<trial>/runtime.json`, which is written by the experiment-side runner.
   - Treat it as optional. The same applies to `visible_devices`.
5. **Type of `allocated_gpu_ids` differs by endpoint:**
   - Run rows from `/runs`, `/hub/runs`, queue rows and run detail: a **JSON string**, e.g. `"[0, 1]"`. The current UI prints it raw.
   - `activeRun` in the overview has no GPU ids at all. The Hub parses the string itself.
   - Tune summaries (`/tune`, `tune/{rid}`) and trial rows: a **real array**.
   - `allocated_device_uuids` and `resources` on runs are JSON strings too.
6. **Per-node UID bindings:**
   - `GET /hub/users` returns only the global `server_username` and `server_uid`.
   - The per-node `user_node_bindings` table (username, node_id, node_instance_id, uid, verified_at) is **not exposed by any route**. A "UID per node" UI column has no backend source.
7. **Node 401 forwarded as a Hub 401:**
   - If a node rejects the Hub's node token, the proxied call returns 401 `"Invalid node credential"`.
   - The current `api()` treats that as session expiry and logs the user out.
   - The new UI should check the message, or treat 401 only from Hub-local auth as logout. For a mock, model it as a distinct case.
8. **Scheduler statuses the UI does not label:**
   - `STOPPING`, `SCHEDULE_BLOCKED` and `ERROR` exist in `PlatformStatus` but have no `STATUS_LABELS` entry. The UI shows the raw value; `ERROR` gets the red badge.
   - Likewise the run status `WAITING_FOR_NODE` exists but is not labeled.
   - The UI queue banner counts only `RUNNING` and `IDLE` as dispatching. `SCHEDULE_BLOCKED` is also `accepting_work=true` in the backend.
9. **`counts.CANCELLED` in tune summaries:**
   - The UI adds `counts.CANCELLED`.
   - Snapshot `flush()` only writes `PENDING`, `RUNNING`, `PAUSED`, `TERMINATED` and `ERROR`.
   - `CANCELLED` appears only after reconciliation, or in the full-trial path (`charts`).
   - Default missing keys to 0.
10. **`S.search` can be null** when the snapshot read fails; the fallback row has no `project`.
    - The UI guards `search`, but prints `project || '—'`. This is fine, but the mock should include such a row.
11. **GPU metric keys depend on the backend:**
    - CPU-only nodes, failed probes and the generic fallback give only `{index, uuid, name, totalMemory}`.
    - The UI uses `?? '—'` for utilization and temperature, and `g.usedMemory ?? 0`.
    - NPU has no `fanPercent` or `powerLimitWatts`.
    - `processError` is never shown.
12. **Logs on multi-user nodes:**
    - When `lab_files.required()` is true (multi_user node and run with an `owner_uid`), logs, results, file reads, the checkpoint and cleanup run through a privileged subprocess (`lab_files.call`).
    - I did not trace every branch of `lab_files.main()`. The `logs` shape (`text`, `stderr_text`, etc.) is assumed to match the single-user path but is not confirmed.
13. **Per-node `runs` and `queue` responses have no `node_id`.** Only the `/hub/*` aggregates add it. The current UI patches it client-side; the mock should reproduce that difference.
14. **Queue trial-lease rows:**
    - Several rows can share a `run_id`.
    - Their `status` is forced to `WAITING_FOR_RESOURCE`, and `pid` is the trial process pid.
    - The UI uses `run_id` for the click-through, which opens the parent search. That is correct, but list keys must use `lease_id || run_id`.
15. **`/hub/runs` `total`** is the number of rows returned, not a global total. There is no cross-node pagination.
    - The per-node `runs` `total` is the true node-side total. It is replaced by the filtered count when the `owner` filter is used.
16. **MCP token role:**
    - An MCP token always authenticates as `role: "member"`, even for an admin.
    - With an MCP token, `/auth/me` returns `role: "member"` and `expires_at` about a year ahead.
    - The UI only uses web sessions, so this has no current effect.
17. **`POST /hub/users` is an upsert.** Creating a user that already exists silently resets the password and role. The UI's "创建" form does not warn about this.
18. **Members can see all runs** across nodes; reads are not owner-filtered unless `mine=1`.
    - The UI's "mine" view mode is the only scoping.
    - Admins can't select it; the UI forces `runs` mode for admins.
19. **Things the UI never reads:**
    - Run detail `management.actions.*.enabled` and `.reason`. These are machine-readable action availability; the UI hard-codes status lists instead.
    - `progress_unit`, `storage_cleanup` and `priority_run`.
    - The new UI may want them, since they exist.
