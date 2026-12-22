/* =====================================================================
 * REXP Hub mock — intercepts fetch('/api/v1/hub/...') when the page is
 * opened from file:// or with ?mock=1. Shapes follow api-contract.md
 * (derived from rexp/hub/http_api.py, service.py and rexp/server/*).
 * Delete this <script> block when the real Hub serves the page.
 * ===================================================================== */
(function () {
  const MOCK = location.protocol === 'file:' || /[?&]mock(=|&|$)/.test(location.search);
  if (!MOCK) return;
  window.__REXP_MOCK__ = true;

  /* ---------- helpers ---------- */
  const T0 = Date.now();
  const iso = (t) => new Date(t).toISOString().replace(/\.\d+Z$/, '+00:00');
  const ago = (min) => iso(T0 - min * 60000);
  const uuid = () => 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, (c) => { const r = Math.random() * 16 | 0; return (c === 'x' ? r : (r & 3 | 8)).toString(16); });
  const tok = (n = 40) => Array.from({ length: n }, () => 'ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789-_'[Math.random() * 58 | 0]).join('');
  const clone = (x) => JSON.parse(JSON.stringify(x));
  let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  class HttpErr extends Error { constructor(status, msg) { super(msg); this.status = status; } }
  const QUEUED = ['PENDING', 'WAITING_FOR_NODE', 'WAITING_FOR_RESOURCE', 'WAITING_FOR_SCHEDULE'];
  const TERMINAL = ['COMPLETED', 'FAILED', 'CANCELLED'];

  /* ---------- users / sessions ---------- */
  const USERS = {
    labadmin: { role: 'admin', server_username: 'labadmin', server_uid: null },
    chenyu: { role: 'member', server_username: 'chenyu', server_uid: 1003 },
    zhaoqi: { role: 'member', server_username: 'zhaoqi', server_uid: 1004 },
    sunmei: { role: 'member', server_username: 'sunmei', server_uid: 1005 },
    heyun: { role: 'member', server_username: 'heyun', server_uid: 1006 },
    liuhao: { role: 'member', server_username: 'liuhao', server_uid: 1007 },
    zhoujie: { role: 'member', server_username: 'zhoujie', server_uid: 1008 },
  };
  Object.entries(USERS).forEach(([k, u], i) => Object.assign(u, { username: k, enabled: true, created_at: ago(60 * 24 * (80 - i * 6)), password: 'demo123' }));
  const SESS = {};
  const MCP = {}; // username -> {created_at, expires_at}
  const NOTIFY = { chenyu: { channels: { email: { enabled: false, to_email: '' }, bark: { enabled: false, server_url: 'https://api.day.app', device_key: '' } }, events: { completed: true, failed: true, stalled: true } } };
  let SMTP = { host: 'smtp.qq.com', port: 465, use_ssl: true, username: 'rexp-notify', from_email: '', password: 'x' };
  const AUDIT = [];
  let auditId = 900;
  const audit = (s, action, extra = {}) => AUDIT.unshift({ id: ++auditId, at: iso(Date.now()), actor: s ? s.username : 'system', role: s ? s.role : 'system', action, target_node: extra.node || null, target_run: extra.run || null, detail: extra.detail || null });
  [['labadmin', 'admin', 'node.status', 'node-3090-03', null, { status: 'maintenance' }, 95], ['chenyu', 'member', 'node.post.runs.run_013.actions.pause', 'a800-01', 'run_013', { body_keys: [] }, 210],
   ['labadmin', 'admin', 'user.upsert', null, null, { username: 'zhoujie' }, 1440], ['labadmin', 'admin', 'node.join', '4090-02', null, null, 4000], ['sunmei', 'member', 'auth.mcp_token.create', null, null, null, 600],
   ['labadmin', 'admin', 'node.post.runs.run_032.actions.priority', 'a800-01', 'run_032', { body_keys: ['priority'] }, 300]].forEach(([a, r, act, n, run, d, m]) =>
    AUDIT.push({ id: auditId--, at: ago(m), actor: a, role: r, action: act, target_node: n === 'node-3090-03' ? '3090-03' : n, target_run: run, detail: d }));
  AUDIT.sort((a, b) => b.at.localeCompare(a.at));
  auditId = 1000;

  /* ---------- nodes ---------- */
  const NODES = [
    { node_id: 'a800-01', api_url: 'http://10.100.100.21:8787', description: '8×A800 主训练机', backend: 'cuda', gpuName: 'NVIDIA A800 80GB PCIe', mem: 80, n: 8, pl: 300,
      sched: { status: 'RUNNING', auto_start: true }, disk: { total_gb: 3600, free_gb: 1210.4, min_free_gb: 50 }, root: '/srv/rexp-lab', cloud: false, added: 120 },
    { node_id: '4090-02', api_url: 'http://10.100.100.22:8787', description: '8×RTX 4090', backend: 'cuda', gpuName: 'NVIDIA GeForce RTX 4090', mem: 23.99, n: 8, pl: 450,
      sched: { status: 'RUNNING', auto_start: true }, disk: { total_gb: 1800, free_gb: 640.2, min_free_gb: 50 }, root: '/srv/rexp-lab', cloud: false, added: 90 },
    { node_id: '3090-03', api_url: 'http://10.100.100.23:8787', description: '4×3090 老机器，周五换电源', backend: 'cuda', gpuName: 'NVIDIA GeForce RTX 3090', mem: 24, n: 4, pl: 350, status: 'maintenance',
      sched: { status: 'RUNNING', auto_start: true }, disk: { total_gb: 900, free_gb: 310.7, min_free_gb: 50 }, root: '/srv/rexp-lab', cloud: false, added: 300 },
    { node_id: 'ascend-04', api_url: 'http://10.100.100.24:8787', description: '昇腾 910B 推理/微调', backend: 'npu', gpuName: 'Ascend 910B', mem: 64, n: 8, pl: 400,
      sched: { status: 'RUNNING', auto_start: true }, disk: { total_gb: 1800, free_gb: 38.2, min_free_gb: 50 }, root: '/srv/rexp-lab', cloud: false, added: 60 },
    { node_id: 'cloud-h100', api_url: 'http://127.0.0.1:40123', description: '云租 2×H100（按小时计费）', backend: 'cuda', gpuName: 'NVIDIA H100 80GB HBM3', mem: 80, n: 2, pl: 700,
      sched: { status: 'IDLE', auto_start: true }, disk: { total_gb: 500, free_gb: 410, min_free_gb: 20 }, root: '/root/autodl-tmp/rexp-lab', cloud: true, added: 20,
      offline: true, ssh: { managed: true, target: 'root@connect.westb.example.com', ssh_port: 21595, local_port: 40123, remote_port: 8787, connected: false, last_error: 'Connection refused' }, sshCmd: 'ssh -p 21595 root@connect.westb.example.com' },
  ];
  NODES.forEach((n) => Object.assign(n, { node_instance_id: uuid(), status: n.status || 'active', version: '0.2.9', ext: [], runs: [], qorder: 1000, plan: null, lastSeen: Date.now() }));
  const node = (id) => NODES.find((n) => n.node_id === id);
  NODES[1].ext.push({ gpuIndex: 2, pid: 88123, processName: 'python', usedMemory: 21.1, username: 'zhangwei', since: ago(370) });
  NODES[0].ext.push({ gpuIndex: 2, pid: 91544, processName: 'python', usedMemory: 6.3, username: 'zhangwei', since: ago(25) }); // squats on a card the platform already allocated

  /* ---------- runs ---------- */
  const yaml = (r) => [
    `name: ${r.experiment_name}`, `description: ${r.description}`, `project: ${r.project}`, `version: ${r.version}`,
    `environment: ${r.environment}`, `seed: ${r.seed}`, r.total_samples ? `total_samples: ${r.total_samples}` : null,
    'resources:', `  gpu_count: ${r._need}`, `  gpu_model: ${r._model ? JSON.stringify(r._model) : 'null'}`, '  accelerator_backend: auto', '  min_vram_gb: 0', `  cpu_cores: ${4 * Math.max(1, r._need)}`, `  ram_gb: ${32 * Math.max(1, r._need)}`,
    'checkpoint:', `  enabled: ${r._ckptEnabled}`, '  interval_samples: 200', r.run_kind === 'tune' ? 'tune:\n  num_samples: 64\n  max_concurrent_trials: 2\n  gpus_per_trial: 1\n  search_algorithm: optuna\n  metrics:\n    val_acc: max\n    latency_ms: min' : null,
  ].filter((x) => x !== null).join('\n') + '\n';

  function mkRun(nid, o) {
    const n = node(nid);
    const r = {
      run_id: o.id, project: o.project, version: o.version || 'v1', experiment_name: o.exp || `${o.project}-${o.version || 'v1'}`,
      description: o.desc, total_samples: o.total ?? null, status: o.status, target_node: o.target || 'auto',
      environment: o.env || `u${USERS[o.owner].server_uid}_torch25`, seed: 42, config_snapshot: '', resources: '',
      submitted_at: ago(o.sub), started_at: o.start != null ? ago(o.start) : null, finished_at: o.fin != null ? ago(o.fin) : null,
      pid: o.status === 'RUNNING' ? 40000 + (rnd() * 20000 | 0) : null, exit_code: o.status === 'COMPLETED' ? 0 : o.status === 'FAILED' ? 1 : null,
      error_message: o.err || null, wait_reason: null, git_commit: o.git || 'a1c9e2f', prev_run_id: o.prev || null,
      progress: o.p ?? null, checkpoint_meta: null, heartbeat_at: o.status === 'RUNNING' ? ago(0.05) : null,
      python_executable: `/home/${o.owner}/envs/torch25/bin/python`, evaluation_results: o.evalr ? JSON.stringify(o.evalr) : null,
      resume_requested: 0, resume_on_start: 0, priority: o.prio || 0, owner_uid: USERS[o.owner].server_uid, owner_name: o.owner,
      yield_resume: 0, yield_target: null, source_directory: `${n.root}/runs/${o.owner}/${o.project}/${o.version || 'v1'}/${o.id}/metadata/source`,
      run_dir: null, allocated_gpu_ids: o.gpus ? JSON.stringify(o.gpus) : null, allocated_device_uuids: null, run_kind: o.kind || 'experiment',
      queue_order: ++n.qorder, tune_yield: o.kind === 'tune' ? 1 : null, research_topic: o.topic || null, study: null, stage: null,
      _need: o.need ?? (o.gpus ? o.gpus.length : 1), _model: o.model || null, _ckptEnabled: o.ckptOff ? false : true,
      _ckpt: o.ckpt != null ? { file: `ckpt_${String(Math.floor((o.ckptP ?? o.p ?? 0))).padStart(9, '0')}.pt`, progress: o.ckptP ?? o.p, saved_at: ago(o.ckpt), size: 1834567 * Math.max(1, o.gpus ? o.gpus.length : 1), tag: null } : null,
      _mem: o.mem || 0, _util: o.util ?? 0, _stall: o.stall || 0,
    };
    r.resources = JSON.stringify({ gpu_count: r._need, gpu_ids: null, gpu_model: r._model, accelerator_backend: 'auto', min_vram_gb: 0, cpu_cores: 4 * Math.max(1, r._need), ram_gb: 32 * Math.max(1, r._need), estimated_minutes: null });
    if (r._ckpt) r.checkpoint_meta = JSON.stringify(r._ckpt);
    if (o.gpus && n.backend === 'cuda') r.allocated_device_uuids = JSON.stringify(o.gpus.map((g) => `GPU-${nid.slice(0, 4)}-${g}`));
    r.config_snapshot = yaml(r);
    n.runs.push(r);
    return r;
  }
  // a800-01
  mkRun('a800-01', { id: 'run_009', owner: 'chenyu', project: 'llada-kv', version: 'v2', desc: 'KV 陈旧度 · 32 步基线', status: 'COMPLETED', gpus: [0, 1, 2, 3], p: 10000, total: 10000, sub: 60 * 120, start: 60 * 119, fin: 60 * 70, ckpt: 60 * 70, evalr: { kv_error: { kv_error: 0.0213, kv_steps_saved: 64 } } });
  mkRun('a800-01', { id: 'run_010', owner: 'zhaoqi', project: 'vit-prune', desc: 'ViT 剪枝 30% · lr 3e-4', status: 'FAILED', gpus: [4], p: 12, total: 120, sub: 60 * 60, start: 60 * 59, fin: 60 * 58, err: 'CUDA out of memory. Tried to allocate 2.50 GiB (GPU 0; 79.15 GiB total capacity; 76.02 GiB already allocated)', ckptOff: true });
  mkRun('a800-01', { id: 'run_011', owner: 'sunmei', project: 'rag-eval', version: 'v2', desc: 'RAG 评测 · 短文档', status: 'CANCELLED', gpus: null, p: 0, total: 2000, sub: 60 * 30, start: null, fin: 60 * 29, need: 1 });
  mkRun('a800-01', { id: 'run_013', owner: 'chenyu', project: 'llada-kv', version: 'v3', desc: 'KV 陈旧度 · 消融 B（暂停待续）', status: 'PAUSED', gpus: null, p: 3100, total: 10000, sub: 60 * 26, start: 60 * 25, fin: 210, ckpt: 212, ckptP: 3100, need: 2, model: 'A800' });
  mkRun('a800-01', { id: 'run_014', owner: 'chenyu', project: 'llada-kv', version: 'v3', desc: 'KV 陈旧度 · 64 步全量', status: 'RUNNING', gpus: [0, 1, 2, 3], p: 6200, total: 10000, sub: 54 * 60 + 17, start: 54 * 60 + 15, ckpt: 10, ckptP: 6100, mem: 71.2, util: 95, model: 'A800', topic: 'kv-cache' });
  mkRun('a800-01', { id: 'run_031', owner: 'zhaoqi', project: 'vit-prune', desc: 'ViT 结构化剪枝 30%', status: 'RUNNING', gpus: [4], p: 41, total: 120, sub: 572, start: 570, ckpt: 28, ckptP: 40, mem: 38.5, util: 88 });
  mkRun('a800-01', { id: 'run_007', owner: 'sunmei', project: 'rag-eval', version: 'v2', desc: 'RAG 检索评测 · 长文档', status: 'RUNNING', gpus: [5], p: 300, total: 2000, sub: 265, start: 260, mem: 52.0, util: 0, stall: 47 * 60, ckptOff: true });
  mkRun('a800-01', { id: 'run_032', owner: 'liuhao', project: 'moe-sft', desc: 'MoE SFT · 4 卡 DDP', status: 'PENDING', p: 0, total: 8000, sub: 325, need: 4, model: 'A800' });
  mkRun('a800-01', { id: 'run_033', owner: 'zhoujie', project: 'sam-ft', version: 'v2', desc: 'SAM 微调 · 单卡', status: 'PENDING', p: 0, total: 3000, sub: 110, need: 1 });
  mkRun('a800-01', { id: 'run_034', owner: 'chenyu', project: 'llada-kv', version: 'v3', desc: 'KV 陈旧度 · 消融 A（去掉刷新）', status: 'PENDING', p: 0, total: 4000, sub: 35, need: 1, model: 'A800' });
  mkRun('a800-01', { id: 'run_035', owner: 'sunmei', project: 'rag-eval', version: 'v2', desc: 'RAG 评测 · 双卡并行检索', status: 'PENDING', p: 0, total: 2000, sub: 18, need: 2 });
  mkRun('a800-01', { id: 'run_036', owner: 'heyun', project: 'detr-ddp', version: 'v2', desc: 'DETR 大分辨率消融', status: 'PENDING', p: 0, total: 50, sub: 9, need: 1 });
  // 4090-02
  mkRun('4090-02', { id: 'run_004', owner: 'heyun', project: 'detr-ddp', desc: 'DETR 基线 · 单卡', status: 'COMPLETED', gpus: [0], p: 50, total: 50, sub: 60 * 80, start: 60 * 80, fin: 60 * 52, ckpt: 60 * 52, evalr: { coco: { mAP: 0.421, AP50: 0.623 } } });
  mkRun('4090-02', { id: 'run_005', owner: 'heyun', project: 'detr-ddp', version: 'v2', desc: 'DETR 双卡 DDP', status: 'RUNNING', gpus: [0, 1], p: 18, total: 50, sub: 60 * 19 + 32, start: 60 * 19 + 30, ckpt: 50, ckptP: 18, mem: 20.2, util: 91 });
  mkRun('4090-02', { id: 'run_012', owner: 'chenyu', project: 'llada-kv', version: 'v3', desc: 'KV 小模型冒烟', status: 'FAILED', gpus: [6], p: 0, total: 64, sub: 60 * 9, start: 60 * 9, fin: 60 * 9 - 2, err: "ModuleNotFoundError: No module named 'flash_attn'", ckptOff: true });
  mkRun('4090-02', { id: 'run_015', owner: 'chenyu', project: 'llada-kv', version: 'v3', desc: '超参搜索 · 刷新间隔 × 学习率', status: 'RUNNING', gpus: [4, 5], p: 23, total: 64, sub: 452, start: 450, kind: 'tune', mem: 9.7, util: 63 });
  mkRun('4090-02', { id: 'run_027', owner: 'heyun', project: 'detr-ddp', version: 'v2', desc: 'DETR 多尺度（节点重启中断）', status: 'RECOVERABLE', gpus: null, p: 31, total: 50, sub: 60 * 40, start: 60 * 40, fin: 60 * 30, ckpt: 60 * 30, ckptP: 30, need: 2 });
  mkRun('4090-02', { id: 'run_029', owner: 'zhaoqi', project: 'vit-prune', desc: 'ViT 剪枝 50% 对照', status: 'RUNNING', gpus: [3], p: 97, total: 120, sub: 60 * 26 + 35, start: 60 * 26 + 30, ckpt: 20, ckptP: 96, mem: 15.2, util: 83 });
  // 3090-03
  mkRun('3090-03', { id: 'run_001', owner: 'liuhao', project: 'moe-sft', desc: 'MoE SFT 小规模试跑', status: 'RUNNING', gpus: [0], p: 5, total: 12, sub: 60 * 21 + 40, start: 60 * 21 + 30, ckpt: 150, ckptP: 5, mem: 18.0, util: 85 });
  mkRun('3090-03', { id: 'run_003', owner: 'zhaoqi', project: 'vit-prune', version: 'v2', desc: '剪枝率 × 蒸馏温度 网格', status: 'COMPLETED', gpus: [1, 2, 3], p: 36, total: 36, sub: 60 * 50, start: 60 * 50, fin: 60 * 41, kind: 'tune' });
  // ascend-04
  mkRun('ascend-04', { id: 'run_002', owner: 'sunmei', project: 'qwen-npu', desc: 'Qwen 昇腾冒烟', status: 'COMPLETED', gpus: [0], p: 100, total: 100, sub: 60 * 48, start: 60 * 48, fin: 60 * 47, ckpt: 60 * 47 });
  mkRun('ascend-04', { id: 'run_003', owner: 'sunmei', project: 'qwen-npu', desc: 'Qwen 昇腾 4 卡微调', status: 'RUNNING', gpus: [0, 1, 2, 3], p: 1500, total: 4000, sub: 60 * 17 + 40, start: 60 * 17 + 30, ckpt: 30, ckptP: 1480, mem: 41.0, util: 72 });
  mkRun('ascend-04', { id: 'run_004', owner: 'zhoujie', project: 'qwen-npu', desc: 'Qwen 昇腾推理评测', status: 'PENDING', p: 0, total: 500, sub: 180, need: 2, model: '910B' });

  /* ---------- tune searches ---------- */
  const TUNES = {};
  function mkTune(nid, rid, o) {
    const trials = [];
    const lr = (i) => Math.exp(Math.log(1e-5) + rnd() * (Math.log(1e-3) - Math.log(1e-5)));
    for (let i = 1; i <= o.made; i++) {
      const p = { lr: lr(i), refresh_every: [1, 2, 4, 8][rnd() * 4 | 0], kv_ratio: +(0.1 + rnd() * 0.8).toFixed(3) };
      const q = 1 - Math.abs(Math.log10(p.lr) + 3.8) * 0.12 - Math.abs(p.kv_ratio - 0.55) * 0.18 - (p.refresh_every === 8 ? 0.05 : 0);
      const acc = +(0.70 + q * 0.22 + (rnd() - 0.5) * 0.03).toFixed(4);
      const lat = +(8 + 32 / p.refresh_every + p.kv_ratio * 9 + rnd() * 3).toFixed(2);
      let status = 'TERMINATED';
      if (i > o.made - o.running - o.pending) status = 'RUNNING';
      if (i > o.made - o.pending) status = 'PENDING';
      if (o.errAt && o.errAt.includes(i)) status = 'ERROR';
      const subM = o.startMin - i * (o.startMin / (o.made + 2));
      const iters = status === 'TERMINATED' ? 20 : status === 'RUNNING' ? 6 + (rnd() * 8 | 0) : 0;
      const history = Array.from({ length: iters }, (_, k) => ({ at: ago(subM - k * 3), iteration: k + 1, metrics: { val_acc: +(acc - (iters - k - 1) * 0.006 * (1 + rnd() * 0.3)).toFixed(4), latency_ms: +(lat + (iters - k) * 0.1).toFixed(2) } }));
      trials.push({ trial_id: `${o.prefix}_${String(i).padStart(5, '0')}`, number: i, display_name: `尝试 ${String(i).padStart(4, '0')}`,
        description: `lr=${p.lr.toExponential(2)}, refresh=${p.refresh_every}, kv=${p.kv_ratio}`, status,
        submitted_at: ago(subM), started_at: status === 'PENDING' ? null : ago(subM - 1), finished_at: ['TERMINATED', 'ERROR'].includes(status) ? ago(subM - 62) : null,
        allocated_gpu_ids: status === 'RUNNING' ? [o.gpus[(i) % o.gpus.length]] : undefined, progress: status === 'TERMINATED' ? 20 : iters, total_samples: 20, progress_unit: 'samples',
        wait_reason: status === 'PENDING' ? 'search concurrency/resource pool limit' : null, parameters: p, history,
        metrics: status === 'PENDING' || status === 'ERROR' ? {} : { val_acc: history.length ? history[history.length - 1].metrics.val_acc : acc, latency_ms: lat },
        error: status === 'ERROR' ? 'RuntimeError: NaN loss at iteration 4' : null, duration_seconds: status === 'TERMINATED' ? 3700 : null });
    }
    const done = trials.filter((t) => t.metrics.val_acc != null && t.status === 'TERMINATED');
    const pareto = done.filter((a) => !done.some((b) => b !== a && b.metrics.val_acc >= a.metrics.val_acc && b.metrics.latency_ms <= a.metrics.latency_ms && (b.metrics.val_acc > a.metrics.val_acc || b.metrics.latency_ms < a.metrics.latency_ms))).map((t) => t.trial_id);
    TUNES[nid + '/' + rid] = { trials, pareto, search: o.search, updated_at: ago(0.3) };
  }
  const SEARCH_CFG = (n, maxc) => ({ num_samples: n, yield_to_normal: true, metric_labels: { val_acc: '验证准确率', latency_ms: '单步延迟' }, parameter_labels: { lr: '学习率', refresh_every: '刷新间隔', kv_ratio: 'KV 保留比例' },
    trial_description: 'lr={lr}, refresh={refresh_every}, kv={kv_ratio}', ram_gb_per_trial: 16, max_concurrent_trials: maxc, gpus_per_trial: 1, cpus_per_trial: 4,
    metrics: { val_acc: 'max', latency_ms: 'min' }, search_algorithm: 'optuna', scheduler: 'asha',
    space: { lr: { type: 'loguniform', values: null, low: 1e-5, high: 1e-3 }, refresh_every: { type: 'choice', values: [1, 2, 4, 8], low: null, high: null }, kv_ratio: { type: 'uniform', values: null, low: 0.1, high: 0.9 } },
    time_budget_seconds: null, max_failures: 3, asha_max_t: 20, asha_grace_period: 2, asha_reduction_factor: 3.0 });
  mkTune('4090-02', 'run_015', { prefix: 'b71e2', made: 27, running: 2, pending: 2, errAt: [9], startMin: 450, gpus: [4, 5], search: SEARCH_CFG(64, 2) });
  mkTune('3090-03', 'run_003', { prefix: '0c4fa', made: 36, running: 0, pending: 0, errAt: [], startMin: 60 * 50, gpus: [1, 2, 3], search: Object.assign(SEARCH_CFG(36, 3), { yield_to_normal: false, search_algorithm: 'random', scheduler: 'fifo' }) });

  /* ---------- live GPU model ---------- */
  function cards(n) {
    const out = [];
    for (let i = 0; i < n.n; i++) {
      const run = n.runs.find((r) => ['RUNNING', 'PAUSING'].includes(r.status) && JSON.parse(r.allocated_gpu_ids || '[]').includes(i));
      const ext = n.ext.find((p) => p.gpuIndex === i);
      let util = 0, used = n.backend === 'npu' ? 3.1 : 0.42, temp = 31 + (i % 3), pw = n.backend === 'npu' ? 90 : 22 + i;
      if (run) {
        const live = run._stall ? 0 : Math.max(0, Math.min(100, run._util + (Math.random() * 8 - 4)));
        util = Math.round(live); used = Math.min(n.mem, run._mem + (ext ? ext.usedMemory : 0)); temp = run._stall ? 38 : 56 + Math.round(live / 6); pw = run._stall ? 62 : Math.round(n.pl * (0.35 + live / 160));
      } else if (ext) { util = 74 + Math.round(Math.random() * 6); used = ext.usedMemory + 0.2; temp = 68; pw = Math.round(n.pl * 0.75); }
      const g = { index: i, uuid: `GPU-${n.node_id.slice(0, 4)}-${i}`, name: n.gpuName, utilization: util, usedMemory: +used.toFixed(1), totalMemory: n.mem, temperature: temp, powerWatts: pw };
      if (n.backend === 'cuda') Object.assign(g, { fanPercent: null, powerLimitWatts: n.pl });
      out.push({ g, run, ext });
    }
    return out;
  }
  const thresholdMb = (n) => n.backend === 'npu' ? Math.max(4608, n.mem * 1024 * 0.08) : 512;
  const accepting = (n) => ['RUNNING', 'IDLE', 'SCHEDULE_BLOCKED'].includes(n.sched.status);
  function runsByStatus(n) { const m = {}; n.runs.forEach((r) => { m[r.status] = (m[r.status] || 0) + 1; }); return m; }
  function usage(n) {
    const m = {};
    n.runs.forEach((r) => { const u = m[r.owner_name] || (m[r.owner_name] = { owner: r.owner_name, bytes: 0, runs: 0 }); u.runs++; u.bytes += (r.status === 'PENDING' ? 1 : (r.progress || 1) * 2.1e7 * Math.max(1, r._need)); });
    return Object.values(m).map((u) => ({ ...u, bytes: Math.round(u.bytes), used_gb: +(u.bytes / 2 ** 30).toFixed(3) })).sort((a, b) => b.bytes - a.bytes);
  }
  function storage(n, withUsage) {
    const used = n.disk.total_gb - n.disk.free_gb;
    const s = { local_root: n.root, models_dir: n.root + '/models_store', datasets_dir: n.root + '/datasets_store',
      disk: { total_gb: n.disk.total_gb, used_gb: +used.toFixed(1), free_gb: n.disk.free_gb, used_percent: +(used / n.disk.total_gb * 100).toFixed(1), min_free_gb: n.disk.min_free_gb, low_space: n.disk.free_gb < n.disk.min_free_gb },
      shared_roots: n.cloud ? [] : [{ name: 'nas', path: '/mnt/nas', exists: true, disk: { total_gb: 20480, used_gb: 12280, free_gb: 8200, used_percent: 60, min_free_gb: 0, low_space: false } }] };
    if (withUsage) s.user_usage = usage(n);
    return s;
  }
  function info(n) {
    return { api_version: 1, platform_version: n.version, node_instance_id: n.node_instance_id, platform_root: n.root, node_id: n.node_id, multi_user: !n.cloud, cloud_container: n.cloud,
      scheduler_authority: 'node', daemon_mode: 'single-daemon', storage: storage(n, false),
      environments: [{ name: 'default', owner_uid: null, description: '' }, ...Object.values(USERS).filter((u) => u.server_uid).map((u) => ({ name: `u${u.server_uid}_torch25`, owner_uid: u.server_uid, description: 'PyTorch 2.5' }))],
      capabilities: ['runs-page', 'tune-page', 'run-management', 'priority', 'system-accounts', 'owner-scoped-reads', 'dispatch-queue', 'priority-plan', 'external-occupancy', 'gpu-model-scheduling', 'embedded-scheduler', 'storage-roots', 'remote-submit', 'run-results'] };
  }
  function schedInfo(n) {
    const alive = n.sched.status !== 'OFF';
    return { status: n.sched.status, recorded_status: n.sched.status, pid: alive ? 41231 : null, alive, stale: false, accepting_work: alive && accepting(n) };
  }
  const offlineBase = (n) => ({ node_id: n.node_id, api_url: n.api_url, node_instance_id: n.node_instance_id, status: n.status, description: n.description, ssh_tunnel: n.ssh ? clone(n.ssh) : null });

  function overview() {
    tick();
    const out = []; const totals = { nodes: NODES.length, online_nodes: 0, gpus: 0, busy_gpus: 0, free_gpus: 0, by_gpu_model: {} };
    for (const n of NODES) {
      if (n.offline || n.status === 'disabled') { out.push({ ...offlineBase(n), online: false, error: n.status === 'disabled' ? 'Node is disabled' : 'Node unreachable: <urlopen error [Errno 111] Connection refused>' }); continue; }
      totals.online_nodes++;
      const cs = cards(n);
      const gpus = cs.map(({ g, run, ext }) => {
        const busy = !!run || !!ext || g.usedMemory * 1024 >= thresholdMb(n);
        const zero = busy && g.utilization <= 0 ? (run && run._stall ? run._stall + (Date.now() - T0) / 1000 : 0) : 0;
        const m = totals.by_gpu_model[n.gpuName] || (totals.by_gpu_model[n.gpuName] = { total: 0, busy: 0, free: 0 });
        m.total++; totals.gpus++; if (busy) { m.busy++; totals.busy_gpus++; } else { m.free++; totals.free_gpus++; }
        const newest = [...n.runs].sort((a, b) => b.submitted_at.localeCompare(a.submitted_at)).slice(0, 30);
        const shown = run && run.status === 'RUNNING' && newest.includes(run);
        return { ...g, activeRun: shown ? { run_id: run.run_id, project: run.project, owner_name: run.owner_name, status: run.status, progress: run.progress, total_samples: run.total_samples, description: run.description } : null,
          zeroUtilSeconds: +zero.toFixed(1), stalled: zero >= 1800 };
      });
      const st = storage(n, true);
      out.push({ ...offlineBase(n), online: true, info: info(n), scheduler: { ...schedInfo(n), auto_start: n.sched.auto_start }, runs_by_status: runsByStatus(n), storage: st,
        resources: { acceleratorBackend: n.backend, gpus, processes: [
            // nvidia-smi lists every compute process, the platform's own runners included
            ...cs.filter(({ run }) => run).map(({ g, run }) => ({ gpuIndex: g.index, gpuUuid: g.uuid, pid: run.pid || 4242, processName: 'python', usedMemory: run._mem, username: n.cloud ? 'root' : run.owner_name })),
            ...n.ext.map((p) => ({ gpuIndex: p.gpuIndex, gpuUuid: `GPU-${n.node_id.slice(0, 4)}-${p.gpuIndex}`, pid: p.pid, processName: p.processName, usedMemory: p.usedMemory, username: p.username }))],
          processError: null, sampledAt: iso(Date.now()), storage: st },
        active_runs_count: n.runs.filter((r) => r.status === 'RUNNING').length, error: null });
    }
    return { nodes: out, totals, polled_at: Date.now() / 1000 };
  }

  /* ---------- dispatch simulation (port of scheduler._dispatch / _check_can_start) ---------- */
  function trialLeases(n) {
    const out = [];
    for (const r of n.runs.filter((x) => x.run_kind === 'tune' && x.status === 'RUNNING')) {
      const t = TUNES[n.node_id + '/' + r.run_id]; if (!t) continue;
      t.trials.filter((x) => x.status === 'PENDING').forEach((x, i) => out.push({ ...r, lease_id: `lease_${r.run_id}_${x.number}`, trial_id: x.trial_id, status: 'WAITING_FOR_RESOURCE',
        submitted_at: x.submitted_at, created_at: x.submitted_at, progress: null, total_samples: null, priority: r.priority + (r.tune_yield ? 1 : 0),
        queue_order: 5000 + i, resources: JSON.stringify({ gpu_count: 1 }), allocated_gpu_ids: null, wait_reason: 'search concurrency/resource pool limit', _need: 1, _model: null, _lease: true }));
    }
    return out;
  }
  function plan(n) {
    const target = n.plan ? n.plan.target : null;
    const cand = [...n.runs.filter((r) => QUEUED.includes(r.status)), ...trialLeases(n)];
    cand.sort((a, b) => ((a.run_id === target && !a._lease) ? 0 : 1) - ((b.run_id === target && !b._lease) ? 0 : 1) || a.priority - b.priority || a.queue_order - b.queue_order);
    const cs = cards(n);
    const occupied = {}; cs.forEach(({ g, run }) => { if (run) occupied[g.index] = run.run_id; });
    const external = {}; cs.forEach(({ g, ext }) => { if (ext && !occupied[g.index]) external[g.index] = ext; });
    const claimed = new Set(n.plan ? n.plan.gpu_ids : []); const rows = []; let alloc = null;
    for (const r of cand) {
      const isTarget = !r._lease && r.run_id === target;
      let reason = null, ids = [];
      const free = cs.filter(({ g }) => (isTarget ? n.plan.gpu_ids.includes(g.index) : true) && occupied[g.index] == null && !external[g.index] && (isTarget || !claimed.has(g.index)))
        .filter(({ g }) => !r._model || new RegExp(`(?<![a-z0-9])${r._model.toLowerCase()}(?![a-z0-9])`).test(g.name.toLowerCase())).map(({ g }) => g.index);
      const capable = cs.filter(({ g }) => !r._model || new RegExp(`(?<![a-z0-9])${r._model.toLowerCase()}(?![a-z0-9])`).test(g.name.toLowerCase()));
      if (n.disk.free_gb < n.disk.min_free_gb) reason = `low disk space on node: ${n.disk.free_gb.toFixed(1)} GiB free < ${n.disk.min_free_gb} GiB safety threshold; clean old checkpoints/artifacts`;
      else if (capable.length < r._need) reason = `device model mismatch: need ${r._need} GPU(s) matching '${r._model}'; found ${capable.length}`;
      else if (r._lease) reason = 'search concurrency/resource pool limit';
      else if (free.length >= r._need) { ids = free.slice(0, r._need); if (!alloc) { alloc = { r, ids }; ids.forEach((i) => claimed.add(i)); } }
      else {
        const label = n.backend === 'npu' ? 'NPU' : 'GPU';
        const busy = Object.entries(occupied).filter(([i]) => capable.some(({ g }) => g.index == i)).map(([i, rid]) => `${label} ${i}: ${rid}`);
        if (cs.some(({ g }) => claimed.has(g.index) && occupied[g.index] == null)) busy.push('higher-ranked queue reservations');
        const ex = Object.entries(external).map(([i, e]) => `${label} ${i} (${e.username} pid ${e.pid} ${e.usedMemory}G)`);
        reason = `need ${r._need} free ${label}(s); ` + [busy.length ? 'reserved by ' + busy.join(', ') : null, ex.length ? 'externally occupied: ' + ex.join(', ') : null].filter(Boolean).join('; ');
        if (r._need > 1 && free.length) { ids = free; free.forEach((i) => claimed.add(i)); }
        else ids = [];
      }
      rows.push({ r, reason, reserved: reason ? ids : [], fits: !reason });
    }
    return { rows, alloc };
  }
  let lastTick = 0;
  function tick() {
    if (Date.now() - lastTick < 2500) return; lastTick = Date.now();
    for (const n of NODES) {
      n.runs.filter((r) => r.status === 'PAUSING' && (r.yield_target || r._userPause)).forEach((r) => { r.status = 'PAUSED'; r.finished_at = iso(Date.now()); r.pid = null; r._ckpt = r._ckpt || { file: 'ckpt.pt', progress: r.progress, saved_at: iso(Date.now()), size: 1e6, tag: null }; r.checkpoint_meta = JSON.stringify(r._ckpt); r.allocated_gpu_ids = null; });
      if (n.offline || !accepting(n) || n.disk.free_gb < n.disk.min_free_gb) continue;
      const { alloc } = plan(n);
      if (alloc) {
        const r = alloc.r; r.status = 'RUNNING'; r.started_at = iso(Date.now()); r.allocated_gpu_ids = JSON.stringify(alloc.ids); r.pid = 50000 + (Math.random() * 9999 | 0);
        r._mem = n.mem * 0.55; r._util = 80; r.wait_reason = null; r.heartbeat_at = iso(Date.now());
        if (n.plan && n.plan.target === r.run_id) n.plan = null;
      }
    }
  }
  function queueRows(n) {
    tick();
    const { rows } = plan(n);
    return rows.map(({ r, reason, reserved }, i) => {
      const { config_snapshot, ...rest } = r;
      const res = JSON.parse(r.resources || '{}');
      return strip({ ...rest, status: r._lease ? 'WAITING_FOR_RESOURCE' : (reason ? 'WAITING_FOR_RESOURCE' : 'PENDING'), wait_reason: reason, queue_position: i + 1, priority_run: !!(n.plan && n.plan.target === r.run_id && !r._lease),
        requested_gpu_count: res.gpu_count || 0, requested_gpu_ids: null, requested_gpu_model: res.gpu_model || null, reserved_gpu_ids: reserved, reserved_gpu_count: reserved.length });
    });
  }
  const strip = (r) => { const o = {}; for (const k in r) if (k[0] !== '_') o[k] = r[k]; return o; };

  /* ---------- annotate / scope ---------- */
  function annotate(s, row) {
    const u = USERS[s.username];
    const is_owner = (row.owner_uid != null && u.server_uid != null) ? row.owner_uid === u.server_uid : row.owner_name === u.server_username;
    return { ...row, is_owner, can_manage: s.role === 'admin' || is_owner };
  }
  const runRow = (s, n, r) => annotate(s, strip(r));
  function filterRuns(list, q) {
    let out = list;
    const st = q.status || 'all';
    if (st === 'active') out = out.filter((r) => !TERMINAL.includes(r.status));
    else if (st !== 'all') out = out.filter((r) => r.status === st);
    if (q.search) { const terms = q.search.toLowerCase().split(/\s+/).filter(Boolean); out = out.filter((r) => terms.every((t) => `${r.description || ''}${r.run_id}${r.project}${r.owner_name}`.toLowerCase().includes(t))); }
    if (q.kind && q.kind !== 'all') out = out.filter((r) => r.run_kind === q.kind);
    return out;
  }
  const mineFilter = (s, list, q) => ['1', 'true', 'yes'].includes(String(q.mine || '').toLowerCase()) ? list.filter((r) => r.owner_name === USERS[s.username].server_username) : list;
  const ownerFilter = (list, q) => q.owner ? list.filter((r) => (r.owner_name || '').toLowerCase().includes(q.owner.toLowerCase())) : list;

  /* ---------- tune shapes ---------- */
  function tuneSummary(s, n, r) {
    const t = TUNES[n.node_id + '/' + r.run_id];
    const counts = {}; t.trials.forEach((x) => { counts[x.status] = (counts[x.status] || 0) + 1; });
    ['PENDING', 'RUNNING', 'PAUSED', 'TERMINATED', 'ERROR'].forEach((k) => { counts[k] = counts[k] || 0; });
    return annotate(s, { schema_version: 1, run_id: r.run_id, description: r.description, search: clone(t.search), pareto_trial_ids: t.pareto, counts, total_trials: t.search.num_samples, updated_at: t.updated_at,
      trial_priority: r.priority + (t.search.yield_to_normal ? 1 : 0), status: r.status, project: r.project, version: r.version, owner_uid: r.owner_uid, owner_name: r.owner_name,
      allocated_gpu_ids: t.trials.filter((x) => x.status === 'RUNNING').map((x) => x.allocated_gpu_ids[0]).sort(), waiting_trials: counts.PENDING, environment: r.environment,
      submitted_at: r.submitted_at, error_message: r.error_message, wait_reason: r.wait_reason });
  }
  const LIST_FIELDS = ['trial_id', 'number', 'display_name', 'description', 'status', 'submitted_at', 'started_at', 'finished_at', 'allocated_gpu_ids', 'progress', 'total_samples', 'progress_unit', 'wait_reason', 'metrics'];
  const listRow = (x) => { const o = {}; LIST_FIELDS.forEach((k) => { if (x[k] !== undefined) o[k] = clone(x[k]); }); o.parameters = {}; o.history = []; return o; };

  /* ---------- run detail ---------- */
  function detail(s, n, r) {
    const acts = {
      pause: { enabled: r.status === 'RUNNING', reason: r.status === 'RUNNING' ? null : 'Only RUNNING runs can be paused' },
      resume: { enabled: ['PAUSED', 'RECOVERABLE'].includes(r.status) && !!r._ckpt, reason: ['PAUSED', 'RECOVERABLE'].includes(r.status) ? (r._ckpt ? null : 'No valid checkpoint') : 'Only PAUSED/RECOVERABLE runs can be resumed' },
      cancel: { enabled: !TERMINAL.includes(r.status), reason: TERMINAL.includes(r.status) ? 'Run already finished' : null },
      clean: { enabled: TERMINAL.includes(r.status), reason: TERMINAL.includes(r.status) ? null : 'Only terminal runs can be cleaned' },
    };
    const runDir = `${n.root}/runs/${r.owner_name}/${r.project}/${r.version}/${r.run_id}`;
    return annotate(s, { schema_version: 1, ...strip(r),
      checkpoint: { latest: r._ckpt ? clone(r._ckpt) : null, can_resume: acts.resume.enabled, resume_blocked_reason: acts.resume.reason, progress_since_checkpoint: r._ckpt ? Math.max(0, (r.progress || 0) - (r._ckpt.progress || 0)) : (r.progress || 0) },
      priority_run: !!(n.plan && n.plan.target === r.run_id), management: { schema_version: 1, actions: acts, process_alive: r.status === 'RUNNING' },
      scheduler: schedInfo(n), progress_unit: r.run_kind === 'tune' ? 'trials' : 'samples', storage_cleanup: [], run_dir: runDir, log: runDir + '/logs/experiment.log', results: [runDir + '/artifacts', runDir + '/evaluation', runDir + '/analysis'] });
  }
  function logs(r, lines) {
    const out = [];
    const t = (min) => new Date(Date.now() - min * 60000).toTimeString().slice(0, 8);
    out.push(`${t(600)} INFO runner start run=${r.run_id} env=${r.environment} visible=${(JSON.parse(r.allocated_gpu_ids || '[]')).join(',') || '-'}`);
    out.push(`${t(599)} INFO loading dataset shards (12) from /mnt/nas/datasets/${r.project}`);
    if (r.status === 'FAILED') { out.push(`${t(3)} INFO step 12 loss=1.9020`); out.push(`${t(2)} ERROR ${r.error_message}`); out.push(`${t(2)} ERROR runner exited with code 1`); }
    else if (r._stall) { out.push(`${t(55)} INFO step ${r.progress} loss=0.4121`); out.push(`${t(54)} INFO building retriever index shard 7/12 ...`); for (let k = 0; k < 9; k++) out.push(`${t(49 - k * 5)} WARN dataloader worker 3 timeout (300s), retrying`); }
    else { const p = r.progress || 0; for (let k = 8; k >= 0; k--) out.push(`${t(k * 2 + 1)} INFO step ${Math.max(0, Math.round(p - k * 10))} loss=${(0.9 - p / (r.total_samples || 1) * 0.4 + k * 0.002).toFixed(4)} lr=2.0e-4`); if (r._ckpt) out.push(`${t(10)} INFO checkpoint saved ${r._ckpt.file} sha256=9f1c…e2a0`); }
    return out.slice(-lines).join('\n');
  }

  /* ---------- placement (port of hub/placement.evaluate_placement) ---------- */
  function placement(s, body) {
    const ov = overview();
    const need = parseInt(body.gpu_count || 0, 10); const model = body.gpu_model || null; const vram = +body.min_vram_gb || 0; const be = body.accelerator_backend || 'auto';
    const eligible = [], rejected = [];
    for (const n of ov.nodes) {
      if (body.target_node && body.target_node !== 'auto' && n.node_id !== body.target_node) continue;
      if (n.status !== 'active') { rejected.push({ node_id: n.node_id, reason: `node status is ${n.status}` }); continue; }
      if (!n.online) { rejected.push({ node_id: n.node_id, reason: n.error || 'node is offline' }); continue; }
      const backend = n.resources.acceleratorBackend || 'cpu'; let matching = n.resources.gpus; let free = 0;
      const busy = new Set(n.resources.processes.map((p) => p.gpuIndex));
      if (need > 0) {
        if (be !== 'auto' && backend !== be) { rejected.push({ node_id: n.node_id, reason: `backend is ${backend}, need ${be}` }); continue; }
        if (model) matching = matching.filter((g) => new RegExp(`(?<![a-z0-9])${model.toLowerCase()}(?![a-z0-9])`).test(g.name.toLowerCase()));
        if (vram > 0) matching = matching.filter((g) => g.totalMemory >= vram);
        if (matching.length < need) { rejected.push({ node_id: n.node_id, reason: `need ${need} GPU(s)${model ? ` matching '${model}'` : ''}${vram ? ` with >= ${vram} GiB VRAM` : ''}, node has ${matching.length}` }); continue; }
        const thr = backend === 'npu' ? (g) => Math.max(4608, g.totalMemory * 1024 * 0.08) : () => 512;
        free = matching.filter((g) => !g.activeRun && !busy.has(g.index) && !(g.usedMemory * 1024 >= thr(g))).length;
      }
      const q = ['PENDING', 'WAITING_FOR_RESOURCE', 'WAITING_FOR_SCHEDULE'].reduce((a, k) => a + (n.runs_by_status[k] || 0), 0);
      const now = need === 0 || free >= need;
      eligible.push({ node_id: n.node_id, backend, matching_gpus: matching.length, free_matching_gpus: free, can_run_immediately: now, scheduler_accepting: !!n.scheduler.accepting_work, queued_runs: q,
        reason: need > 0 ? `${free}/${matching.length} matching GPU(s) free now` : `CPU node (queued=${q})` });
    }
    eligible.sort((a, b) => {
      const ka = a.can_run_immediately ? [0, a.scheduler_accepting ? 0 : 1, Math.max(0, a.free_matching_gpus - need), a.queued_runs, a.node_id] : [1, a.scheduler_accepting ? 0 : 1, a.queued_runs, -a.matching_gpus, a.node_id];
      const kb = b.can_run_immediately ? [0, b.scheduler_accepting ? 0 : 1, Math.max(0, b.free_matching_gpus - need), b.queued_runs, b.node_id] : [1, b.scheduler_accepting ? 0 : 1, b.queued_runs, -b.matching_gpus, b.node_id];
      for (let i = 0; i < ka.length; i++) if (ka[i] !== kb[i]) return ka[i] < kb[i] ? -1 : 1; return 0;
    });
    return { selected_node: eligible[0] ? eligible[0].node_id : null, requirements: { gpu_count: need, gpu_model: model, min_vram_gb: vram, accelerator_backend: be, environment: body.environment || 'default', target_node: body.target_node || 'auto' }, candidates: eligible, rejected };
  }

  /* ---------- priority plan (port of lab_queue._preview) ---------- */
  function priorityPlan(n, r) {
    if (n.plan) throw new HttpErr(400, 'Another priority run is already active on this node');
    if (!accepting(n)) throw new HttpErr(400, 'The node scheduler must accept work before scheduling a priority run');
    if (!QUEUED.includes(r.status) || r.run_kind === 'tune') throw new HttpErr(400, 'Select a queued GPU experiment');
    if (!r._need) throw new HttpErr(400, 'Priority run requires at least one GPU or NPU');
    const cs = cards(n); const occ = {}; cs.forEach(({ g, run }) => { if (run) occ[g.index] = run; });
    const ext = new Set(cs.filter(({ g, ext }) => ext && !occ[g.index]).map(({ g }) => g.index));
    const blockers = {}, unavailable = new Set();
    Object.values(occ).forEach((h) => { if (h.status === 'PAUSING') return; if (h.status === 'RUNNING' && (h.run_kind === 'tune' || h._ckptEnabled)) blockers[h.run_id] = h.pid; else unavailable.add(h.run_id); });
    const cap = cs.filter(({ g }) => !r._model || new RegExp(`(?<![a-z0-9])${r._model.toLowerCase()}(?![a-z0-9])`).test(g.name.toLowerCase()));
    const eligible = cap.filter(({ g }) => !(occ[g.index] && unavailable.has(occ[g.index].run_id)) && !ext.has(g.index)).sort((a, b) => (occ[a.g.index] ? 1 : 0) - (occ[b.g.index] ? 1 : 0) || a.g.index - b.g.index);
    if (eligible.length < r._need) {
      if (ext.size) throw new HttpErr(400, `Some devices are occupied by external processes and cannot be preempted: ${[...ext].map((i) => `GPU ${i}`).join(', ')}`);
      throw new HttpErr(400, 'Some occupied devices cannot be safely released; wait for their experiments to finish');
    }
    const sel = eligible.slice(0, r._need).map(({ g }) => g.index).sort((a, b) => a - b);
    const affected = [...new Set(sel.filter((i) => occ[i]).map((i) => occ[i].run_id))].sort();
    return { target: r.run_id, gpu_ids: sel, gpu_uuids: sel.map((i) => `GPU-${n.node_id.slice(0, 4)}-${i}`), pause: affected.filter((id) => blockers[id]).map((id) => ({ run_id: id, pid: blockers[id] })), affected };
  }

  /* ---------- router ---------- */
  const isAdmin = (s) => s.role === 'admin';
  const needAdmin = (s) => { if (!isAdmin(s)) throw new HttpErr(403, 'Administrator role is required for this operation'); };
  function me(s) { const u = USERS[s.username]; return { username: u.username, server_username: u.server_username, server_uid: u.server_uid, role: s.role, expires_at: s.expires_at }; }
  function userObj(u) { return { username: u.username, role: u.role, server_username: u.server_username, server_uid: u.server_uid, enabled: u.enabled, created_at: u.created_at }; }
  function nodeRecord(n) { return { node_id: n.node_id, api_url: n.api_url, node_instance_id: n.node_instance_id, status: n.status, description: n.description, added_at: ago(60 * 24 * n.added), last_seen_at: n.offline ? ago(12) : iso(Date.now()), last_error: n.offline ? 'Connection refused' : null, last_info: info(n) }; }
  function deploySpec(n, q = {}) {
    const root = q.root_dir || n.root; const cloud = q.cloud_container != null ? ['1', 'true', 'yes', true].includes(q.cloud_container) : n.cloud; const auto = q.auto_start != null ? ['1', 'true', 'yes', true].includes(q.auto_start) : n.sched.auto_start;
    const pre = cloud ? '' : 'sudo '; const extra = [root !== n.root ? `--root ${root}` : '', cloud !== n.cloud ? (cloud ? '--cloud-container' : '--multi-user') : '', auto !== n.sched.auto_start ? (auto ? '--autostart' : '--no-autostart') : ''].filter(Boolean).join(' ');
    return { node_id: n.node_id, description: n.description, root_dir: root, current_root_dir: n.root, host: n.ssh ? '127.0.0.1' : n.api_url.split('//')[1].split(':')[0], port: 8787, cloud_container: cloud, auto_start: auto, has_ssh_tunnel: !!n.ssh,
      ssh_tunnel: n.ssh ? { enabled: true, ssh_command: n.sshCmd, has_password: true, connected: n.ssh.connected, last_error: n.ssh.last_error, local_port: n.ssh.local_port, remote_port: 8787 } : { enabled: false, ssh_command: '', has_password: false, connected: false, last_error: null, local_port: null, remote_port: 8787 },
      upgrade_command: `${pre}/opt/rexp-lab/runtime/bin/rexp api upgrade${extra ? ' ' + extra : ''}`, restart_command: `${pre}/opt/rexp-lab/runtime/bin/rexp api restart` };
  }

  async function route(method, path, q, body, token) {
    const p = path.replace(/^\/api\/v1\/hub/, '');
    if (p === '/health' && method === 'GET') return { status: 'ok', platform_version: '0.2.9', api_version: 1 };
    if (p === '/auth/login' && method === 'POST') {
      const u = USERS[body.username];
      if (!u || !u.enabled || !body.password) throw new HttpErr(401, 'Invalid username or password');
      const t = tok(); const ttl = u.role === 'admin' ? 1800 : 86400;
      SESS[t] = { username: u.username, role: u.role, kind: 'web', created_at: iso(Date.now()), expires_at: Date.now() / 1000 + ttl };
      audit(SESS[t], 'auth.login');
      return { token: t, ...SESS[t] };
    }
    if (p === '/auth/logout' && method === 'POST') { delete SESS[token]; return { ok: true }; }
    const s = SESS[token];
    if (!s || s.expires_at < Date.now() / 1000) throw new HttpErr(401, 'Session expired or invalid');
    let m;
    if (p === '/auth/me') return me(s);
    if (p === '/auth/password' && method === 'POST') {
      if (!body.new_password || body.new_password.length < 6) throw new HttpErr(400, 'Password must be at least 6 characters');
      if (!body.old_password) throw new HttpErr(403, 'Current password is incorrect');
      audit(s, 'auth.password_change'); return { ok: true, username: s.username };
    }
    if (p === '/auth/mcp-token') {
      if (method === 'GET') { const t = MCP[s.username]; return { username: s.username, has_token: !!t, created_at: t ? t.created_at : null, expires_at: t ? t.expires_at : null }; }
      if ((method === 'POST' && body.action === 'revoke') || method === 'DELETE') { delete MCP[s.username]; audit(s, 'auth.mcp_token.revoke'); return { ok: true }; }
      if (method === 'POST') { const days = Math.min(3650, Math.max(1, +body.ttl_days || 365)); const t = { created_at: iso(Date.now()), expires_at: Date.now() / 1000 + days * 86400 }; MCP[s.username] = t; audit(s, 'auth.mcp_token.create'); return { token: tok(), username: s.username, role: 'member', kind: 'mcp', ...t }; }
    }
    if (p === '/notifications/me') {
      const cur = NOTIFY[s.username] || (NOTIFY[s.username] = { channels: {}, events: { completed: true, failed: true, stalled: true } });
      if (method === 'POST') {
        if (body.channels) for (const [k, v] of Object.entries(body.channels)) { if (!['email', 'bark', 'webhook'].includes(k)) throw new HttpErr(400, `Unsupported channel: ${k}`); cur.channels[k] = v; }
        if (body.events) Object.assign(cur.events, body.events);
      }
      return { username: s.username, channels: clone(cur.channels), events: clone(cur.events), smtp_configured: !!(SMTP.host && SMTP.username && SMTP.password) };
    }
    if (p === '/notifications/test' && method === 'POST') {
      const cfg = (body.config && Object.keys(body.config).length) ? body.config : ((NOTIFY[s.username] || {}).channels || {})[body.channel];
      if (!cfg) throw new HttpErr(400, `Channel ${body.channel} is not configured`);
      if (body.channel === 'email') { if (!cfg.to_email) throw new HttpErr(400, 'to_email is required'); return { ok: true, channel: 'email', detail: { delivered_to: cfg.to_email } }; }
      if (body.channel === 'bark') { if (!cfg.device_key) throw new HttpErr(400, 'device_key is required'); return { ok: true, channel: 'bark', detail: { code: 200, message: 'success' } }; }
      if (!cfg.webhook_url) throw new HttpErr(400, 'webhook_url is required'); return { ok: true, channel: 'webhook', detail: { status: 200, text: 'ok' } };
    }
    if (p === '/settings/smtp') { needAdmin(s); if (method === 'POST') { const { password, ...rest } = body; Object.assign(SMTP, rest); if (password) SMTP.password = password; audit(s, 'settings.smtp.update'); } const { password, ...pub } = SMTP; return { ...pub, has_password: !!password }; }
    if (p === '/overview') return overview();
    if (p === '/runs' && method === 'GET') {
      const lim = Math.min(100, Math.max(1, parseInt(q.limit_per_node || 20, 10))); const out = []; const errors = {};
      for (const n of NODES) { if (n.status === 'disabled') continue; if (n.offline) { errors[n.node_id] = 'Node unreachable: <urlopen error [Errno 111] Connection refused>'; continue; }
        let list = filterRuns([...n.runs].sort((a, b) => b.submitted_at.localeCompare(a.submitted_at)), q); list = mineFilter(s, list, q); list = list.slice(0, lim);
        out.push(...list.map((r) => ({ ...runRow(s, n, r), node_id: n.node_id }))); }
      const rows = ownerFilter(out, q).sort((a, b) => b.submitted_at.localeCompare(a.submitted_at));
      return { runs: rows, errors, total: rows.length };
    }
    if (p === '/queue' && method === 'GET') {
      const out = []; const errors = {};
      for (const n of NODES) { if (n.status === 'disabled') continue; if (n.offline) { errors[n.node_id] = 'Node unreachable: <urlopen error [Errno 111] Connection refused>'; continue; }
        out.push(...mineFilter(s, queueRows(n), q).map((r) => ({ ...annotate(s, r), node_id: n.node_id }))); }
      let rows = ownerFilter(out, q);
      if (q.search) { const terms = q.search.toLowerCase().split(/\s+/); rows = rows.filter((r) => terms.every((t) => `${r.run_id} ${r.project} ${r.description} ${r.owner_name}`.toLowerCase().includes(t))); }
      rows.sort((a, b) => a.queue_position - b.queue_position || a.node_id.localeCompare(b.node_id));
      return { runs: rows, errors, total: rows.length };
    }
    if (p === '/tune' && method === 'GET') {
      const out = []; const errors = {};
      for (const n of NODES) { if (n.status === 'disabled') continue; if (n.offline) { errors[n.node_id] = 'Node unreachable'; continue; } n.runs.filter((r) => r.run_kind === 'tune').forEach((r) => out.push({ ...tuneSummary(s, n, r), node_id: n.node_id })); }
      const rows = ownerFilter(mineFilter(s, out, q), q).sort((a, b) => b.submitted_at.localeCompare(a.submitted_at));
      return { searches: rows, errors, total: rows.length };
    }
    if (p === '/placement/preview' && method === 'POST') return placement(s, body);
    if (p === '/users') { needAdmin(s); if (method === 'GET') return { users: Object.values(USERS).sort((a, b) => a.username.localeCompare(b.username)).map(userObj) };
      if (method === 'POST') { if (!/^[A-Za-z0-9_.-]{1,64}$/.test(body.username || '')) throw new HttpErr(400, 'Invalid username'); if (!body.password || body.password.length < 6) throw new HttpErr(400, 'Password must be at least 6 characters');
        const su = body.server_username || body.username; if (!/^[a-z_][a-z0-9_-]{0,31}$/.test(su)) throw new HttpErr(400, 'Server username must be a valid Linux account name');
        const u = USERS[body.username] || (USERS[body.username] = { username: body.username, created_at: iso(Date.now()), enabled: true });
        Object.assign(u, { role: body.role || 'member', server_username: body.server_username || body.username, server_uid: body.server_uid === '' ? null : (body.server_uid ?? null) }); audit(s, 'user.upsert', { detail: { username: u.username } }); return userObj(u); } }
    if ((m = p.match(/^\/users\/([^/]+)$/)) && method === 'POST') { needAdmin(s); const u = USERS[decodeURIComponent(m[1])]; if (!u) throw new HttpErr(404, `User '${m[1]}' not found`);
      if (body.role) u.role = body.role; if (body.server_username) u.server_username = body.server_username; if ('server_uid' in body) u.server_uid = body.server_uid === '' || body.server_uid == null ? null : +body.server_uid; if (typeof body.enabled === 'boolean') u.enabled = body.enabled;
      if (body.new_username && body.new_username !== u.username) { delete USERS[u.username]; u.username = body.new_username; USERS[u.username] = u; }
      audit(s, 'user.update', { detail: { username: u.username } }); return userObj(u); }
    if (p === '/audit') { needAdmin(s); const lim = Math.min(500, Math.max(1, parseInt(q.limit || 100, 10))); return { entries: AUDIT.slice(0, lim) }; }
    if (p === '/join-tokens' && method === 'POST') { needAdmin(s);
      if (/[;&|`$<>\\'" ]/.test(body.node_host || '')) throw new HttpErr(400, 'node_host contains unsupported characters');
      const t = tok(32); const ttl = Math.min(86400, Math.max(60, +body.ttl_seconds || 900)); const hub = body.hub_url || 'http://<HUB_HOST>:8800';
      const cmd = ['sudo bash tools/lab-node/install-lab-node.sh', `--join ${hub}`, `--join-token ${t}`, body.node_host ? `--host ${body.node_host}` : '', '--allow-http', body.auto_start ? '--start-scheduler --enable-boot' : '', body.node_id ? `--node-id ${body.node_id}` : '', body.description ? `--description "${body.description}"` : ''].filter(Boolean).join(' ');
      audit(s, 'node.join_token.create');
      return { join_token: t, created_by: s.username, node_id_hint: body.node_id || null, description: body.description || '', expires_at: Date.now() / 1000 + ttl, ttl_seconds: ttl, hub_url: hub, node_host: body.node_host || null, node_port: body.node_port || null, command: cmd,
        steps: ['1. 在新算力服务器上克隆或进入 REXP 仓库目录（确认硬件驱动就绪）。', '2. 直接复制下方完整命令，以 root 身份执行。', '3. 安装脚本会创建隔离运行环境、启动节点守护进程并回调 Hub 完成注册。', '4. 回到本页刷新，新节点出现在集群视图中即接入成功。'] }; }
    if (p === '/nodes') { if (method === 'GET') return { nodes: NODES.map(nodeRecord) };
      if (method === 'POST') { needAdmin(s); let spec = {}; if (body.connection_code) { if (!/^rexp-node:\/\//.test(body.connection_code)) throw new HttpErr(400, 'Invalid connection code'); spec = { node_id: 'new-node-' + (NODES.length + 1), api_url: 'http://10.100.100.30:8787' }; }
        const id = body.node_id || spec.node_id || 'node-' + (NODES.length + 1); if (node(id)) throw new HttpErr(400, `Node '${id}' already registered`);
        const n = { node_id: id, api_url: body.api_url || spec.api_url || 'http://127.0.0.1:40200', description: body.description || '', backend: 'cuda', gpuName: 'NVIDIA GeForce RTX 4090', mem: 23.99, n: 1, pl: 450, sched: { status: 'IDLE', auto_start: false }, disk: { total_gb: 200, free_gb: 180, min_free_gb: 20 }, root: '/root/autodl-tmp/rexp-lab', cloud: true, added: 0, node_instance_id: uuid(), status: 'active', version: '0.2.9', ext: [], runs: [], qorder: 0, plan: null };
        if (body.ssh_command) { n.ssh = { managed: true, target: body.ssh_command.replace(/^ssh\s+(-p\s+\d+\s+)?/, ''), ssh_port: +(body.ssh_command.match(/-p\s+(\d+)/) || [0, 22])[1], local_port: 40200, remote_port: 8787, connected: true, last_error: null }; n.sshCmd = body.ssh_command; }
        NODES.push(n); audit(s, 'node.register', { node: id }); return { ...nodeRecord(n), ssh_tunnel: n.ssh || undefined }; } }
    if ((m = p.match(/^\/nodes\/([^/]+)$/)) && method === 'DELETE') { needAdmin(s); const i = NODES.findIndex((n) => n.node_id === m[1]); if (i < 0) throw new HttpErr(404, `Node '${m[1]}' not found`); NODES.splice(i, 1); audit(s, 'node.remove', { node: m[1] }); return { removed: m[1] }; }
    if ((m = p.match(/^\/nodes\/([^/]+)\/status$/)) && method === 'POST') { needAdmin(s); const n = node(m[1]); if (!n) throw new HttpErr(404, `Node '${m[1]}' not found`); if (!['active', 'maintenance', 'disabled'].includes(body.status)) throw new HttpErr(400, 'Node status must be active, maintenance, or disabled'); n.status = body.status; audit(s, 'node.status', { node: n.node_id, detail: { status: body.status } }); return nodeRecord(n); }
    if ((m = p.match(/^\/nodes\/([^/]+)\/deploy$/))) { needAdmin(s); const n = node(m[1]); if (!n) throw new HttpErr(404, `Node '${m[1]}' not found`);
      if (method === 'GET') return deploySpec(n, q);
      if (!body.remote_action) { if (body.description != null) n.description = body.description; return { ok: true, spec: deploySpec(n, body) }; }
      if (body.remote_action === 'reconnect_ssh') { if (!body.ssh_command) { n.ssh = null; n.sshCmd = ''; } else { n.sshCmd = body.ssh_command; n.ssh = n.ssh || { managed: true, target: '', ssh_port: 22, local_port: 40123, remote_port: 8787 }; n.ssh.connected = true; n.ssh.last_error = null; n.offline = false; } audit(s, 'node.ssh_tunnel.update', { node: n.node_id }); return { ok: true, spec: deploySpec(n) }; }
      if (['upgrade', 'restart'].includes(body.remote_action)) { if (!n.ssh) throw new HttpErr(400, 'Remote execution requires a Hub-managed SSH connection for this node'); audit(s, 'node.remote_' + body.remote_action, { node: n.node_id }); await new Promise((r) => setTimeout(r, 900));
        return { ok: true, spec: deploySpec(n, body), execution: { ok: true, returncode: 0, stdout: `[rexp] ${body.remote_action} on ${n.node_id}\n[rexp] stopping daemon (pid 4123) ...\n[rexp] package rexprun 0.2.9 -> 0.2.9 (no change)\n[rexp] daemon started (pid 4188), api on 127.0.0.1:8787\n[rexp] done.`, stderr: '' } }; }
      throw new HttpErr(400, "remote_action must be 'upgrade' or 'restart'"); }
    /* ---- proxied ---- */
    if ((m = p.match(/^\/nodes\/([^/]+)\/(.+)$/))) {
      const n = node(m[1]); if (!n) throw new HttpErr(404, `Node '${m[1]}' not found`);
      if (n.status === 'disabled') throw new HttpErr(503, `Node '${n.node_id}' is disabled`);
      if (n.offline) throw new HttpErr(502, 'Node unreachable: <urlopen error [Errno 111] Connection refused>');
      const sub = m[2]; let k;
      if (method === 'DELETE') throw new HttpErr(405, 'Method DELETE not allowed');
      if (method === 'GET') {
        if (sub === 'info') return info(n);
        if (sub === 'scheduler') return { ...schedInfo(n), auto_start: n.sched.auto_start, embedded: true };
        if (sub === 'runs') { const page = +q.page || 1, ps = Math.min(100, Math.max(1, +q.page_size || 30)); let list = mineFilter(s, filterRuns([...n.runs].sort((a, b) => b.submitted_at.localeCompare(a.submitted_at)), q), q); list = ownerFilter(list, q); return { schema_version: 1, runs: list.slice((page - 1) * ps, page * ps).map((r) => runRow(s, n, r)), page, page_size: ps, total: list.length }; }
        if (sub === 'queue') { const page = +q.page || 1, ps = Math.min(100, Math.max(1, +q.page_size || 30)); const list = ownerFilter(mineFilter(s, queueRows(n), q), q); return { runs: list.slice((page - 1) * ps, page * ps).map((r) => annotate(s, r)), page, page_size: ps, total: list.length }; }
        if (sub === 'tune') return { schema_version: 1, accelerator_backends: ['cpu', 'cuda', 'npu', 'musa'], searches: n.runs.filter((r) => r.run_kind === 'tune').map((r) => tuneSummary(s, n, r)) };
        if ((k = sub.match(/^runs\/(run_\d+)(?:\/(.+))?$/))) {
          const r = n.runs.find((x) => x.run_id === k[1]); if (!r) throw new HttpErr(404, 'Run or resource not found');
          if (!k[2]) return detail(s, n, r);
          if (k[2] === 'priority-plan') { needAdmin(s); return priorityPlan(n, r); }
          if (k[2] === 'logs') { const lines = Math.min(1000, Math.max(1, +q.lines || 100)); return { schema_version: 1, run_id: r.run_id, status: r.status, path: `${n.root}/runs/${r.owner_name}/${r.project}/${r.version}/${r.run_id}/logs/experiment.log`, exists: !!r.started_at, text: r.started_at ? logs(r, lines) : '', stderr_text: r.status === 'FAILED' ? `Traceback (most recent call last):\n  File "experiment/experiment.py", line 88, in run\n    loss = self.step(batch)\n${r.error_message}` : '' }; }
          if (k[2] === 'results') return { schema_version: 1, run_id: r.run_id, status: r.status, error_message: r.error_message, evaluation_results: r.evaluation_results ? JSON.parse(r.evaluation_results) : null, analysis_summaries: {}, files: r.status === 'COMPLETED' ? [{ path: 'evaluation/metrics.json', category: 'evaluation', size: 412 }, { path: 'artifacts/result.json', category: 'artifacts', size: 2210 }] : [] };
          if (k[2] === 'file') { const path = q.path || ''; if (path.includes('..')) throw new HttpErr(400, 'Invalid path'); const text = path === 'metadata/config.yaml' ? r.config_snapshot : path.endsWith('.json') ? JSON.stringify({ run_id: r.run_id, git_commit: r.git_commit, python: r.python_executable, node: n.node_id, packages: { torch: '2.5.1', transformers: '4.46.0' } }, null, 2) : ''; return { schema_version: 1, run_id: r.run_id, path, size: text.length, truncated: false, text }; }
          if (k[2] === 'storage') { const b = Math.round((r.progress || 1) * 2.1e7 * Math.max(1, r._need)); return { schema_version: 1, run_id: r.run_id, run_dir: `${n.root}/runs/${r.owner_name}/${r.project}/${r.version}/${r.run_id}`, dry_run: true, eligible: TERMINAL.includes(r.status), blocked_reason: TERMINAL.includes(r.status) ? null : 'Only terminal runs can be cleaned', entries: [{ path: 'checkpoints', exists: true, bytes: Math.round(b * 0.9), disk_bytes_estimate: Math.round(b * 0.9), files: 12 }, { path: 'artifacts', exists: true, bytes: Math.round(b * 0.1), disk_bytes_estimate: Math.round(b * 0.1), files: 40 }], bytes: b, disk_bytes_estimate: b, preserved: ['run record', 'research scripts/configs', 'metadata', 'logs', 'evaluation', 'analysis', 'checkpoints/artifacts directory shells'], warning: 'All checkpoint and artifact contents are permanently deleted.' }; }
        }
        if ((k = sub.match(/^tune\/(run_\d+)(?:\/(trials|charts|trial\/(.+)))?$/))) {
          const r = n.runs.find((x) => x.run_id === k[1] && x.run_kind === 'tune'); const t = TUNES[n.node_id + '/' + k[1]]; if (!r || !t) throw new HttpErr(404, 'Run or resource not found');
          if (!k[2]) return { ...tuneSummary(s, n, r), query_version: 1 };
          if (k[2] === 'trials') {
            let list = [...t.trials]; const st = q.status || 'all';
            if (q.active === '1') list = list.filter((x) => ['RUNNING', 'PAUSING'].includes(x.status));
            else list = list.filter((x) => !['RUNNING', 'PAUSING'].includes(x.status));
            if (st === 'pareto') list = list.filter((x) => t.pareto.includes(x.trial_id)); else if (st !== 'all') list = list.filter((x) => x.status === st);
            if (q.query) list = list.filter((x) => (x.description + x.display_name + x.trial_id).toLowerCase().includes(q.query.toLowerCase()));
            const sort = q.sort || 'default';
            if (sort.startsWith('metric:')) { const key = sort.slice(7); const dir = t.search.metrics[key] === 'min' ? 1 : -1; list.sort((a, b) => ((a.metrics[key] ?? (dir > 0 ? 1e9 : -1e9)) - (b.metrics[key] ?? (dir > 0 ? 1e9 : -1e9))) * dir); }
            else if (sort === 'time:oldest') list.sort((a, b) => a.number - b.number);
            else if (sort === 'time:newest') list.sort((a, b) => b.number - a.number);
            else { const key = Object.keys(t.search.metrics)[0]; const dir = t.search.metrics[key] === 'min' ? 1 : -1; const pv = (x) => (t.pareto.includes(x.trial_id) ? 0 : 1); const mv = (x) => x.metrics[key] ?? (dir > 0 ? 1e9 : -1e9); list.sort((a, b) => pv(a) - pv(b) || (mv(a) - mv(b)) * dir || b.number - a.number); }
            const page = +q.page || 1, ps = Math.min(100, Math.max(1, +q.page_size || 30));
            return { schema_version: 1, run_id: r.run_id, page, page_size: ps, total: list.length, updated_at: t.updated_at, active: q.active === '1', trials: list.slice((page - 1) * ps, page * ps).map(listRow) };
          }
          if (k[2] === 'charts') {
            const metric = q.metric; if (!t.search.metrics[metric]) throw new HttpErr(400, `Unknown metric: ${metric}`);
            const dir = t.search.metrics[metric]; const ok = t.trials.filter((x) => x.metrics[metric] != null && x.status === 'TERMINATED');
            const vals = ok.map((x) => x.metrics[metric]); const lo = Math.min(...vals), hi = Math.max(...vals); const bins = 12; const w = (hi - lo) / bins || 1;
            const histogram = hi === lo ? [{ low: lo, high: hi, count: vals.length }] : Array.from({ length: bins }, (_, i) => ({ low: +(lo + i * w).toFixed(4), high: +(lo + (i + 1) * w).toFixed(4), count: vals.filter((v) => v >= lo + i * w && (i === bins - 1 ? v <= hi : v < lo + (i + 1) * w)).length }));
            let best = null; const optimization = ok.sort((a, b) => a.number - b.number).map((x) => { if (best == null || (dir === 'max' ? x.metrics[metric] > best : x.metrics[metric] < best)) best = x.metrics[metric]; return { x: x.number, y: x.metrics[metric], best, id: x.trial_id, label: x.display_name }; });
            const bestRow = ok.reduce((a, x) => (!a || (dir === 'max' ? x.metrics[metric] > a.metrics[metric] : x.metrics[metric] < a.metrics[metric])) ? x : a, null);
            const summ = tuneSummary(s, n, r);
            return { ...summ, trials: t.trials.map((x) => ({ ...listRow(x), parameters: clone(x.parameters) })), analytics: { metric, successful: ok.length, sampled: ok.length, histogram, optimization, best: bestRow ? listRow(bestRow) : null } };
          }
          if (k[3]) { const x = t.trials.find((y) => y.trial_id === k[3]); if (!x) throw new HttpErr(400, `Unknown trial: ${k[3]}`); return { schema_version: 1, run_id: r.run_id, trial: { ...clone(x), parameter_summary: x.description, priority: r.priority }, updated_at: t.updated_at }; }
        }
        throw new HttpErr(404, 'Endpoint not found');
      }
      if (method === 'POST') {
        if (sub === 'scheduler') { needAdmin(s);
          if (body.action === 'start') { n.sched.status = 'RUNNING'; audit(s, 'node.post.scheduler', { node: n.node_id }); return { requested: 'start', pid: 41231, mode: 'embedded', message: '已在节点守护进程内启动本机调度器；手动暂停的实验保持暂停。' }; }
          if (body.action === 'stop') { if (body.confirmNodeId !== n.node_instance_id) throw new HttpErr(400, 'Confirm the node instance before stopping its scheduler');
            audit(s, 'node.post.scheduler', { node: n.node_id });
            n.runs.filter((r) => r.status === 'RUNNING').forEach((r) => { r.status = 'PAUSING'; r.resume_on_start = 1; });
            setTimeout(() => { n.sched.status = 'OFF'; n.runs.filter((r) => r.status === 'PAUSING').forEach((r) => { if (r._ckpt) { r.status = 'PAUSED'; } else { r.status = 'FAILED'; r.error_message = 'runner process died before any checkpoint was saved'; } r.finished_at = iso(Date.now()); r.allocated_gpu_ids = null; r.pid = null; }); }, 9000);
            return { ...schedInfo(n), requested: 'stop', mode: 'embedded', message: '节点将请求实验保存检查点；全部暂停后调度器退出。' }; }
          if (body.action === 'autostart') { n.sched.auto_start = !!body.enabled; if (body.enabled && n.sched.status === 'OFF') n.sched.status = 'RUNNING'; return { ...schedInfo(n), auto_start: n.sched.auto_start, boot_unit: 'rexp-lab-node.service', requested: 'autostart' }; }
          throw new HttpErr(400, 'Unsupported scheduler action'); }
        if ((k = sub.match(/^tune\/(run_\d+)\/policy$/))) { const r = n.runs.find((x) => x.run_id === k[1]); const t = TUNES[n.node_id + '/' + k[1]]; if (!r || !t) throw new HttpErr(404, 'Run or resource not found');
          if (!annotate(s, r).can_manage) throw new HttpErr(403, 'Only your own experiments are accessible'); if (typeof body.yield_to_normal !== 'boolean') throw new HttpErr(400, 'yield_to_normal must be a boolean');
          t.search.yield_to_normal = body.yield_to_normal; r.tune_yield = body.yield_to_normal ? 1 : 0; return { run_id: r.run_id, yield_to_normal: body.yield_to_normal, trial_priority: r.priority + (body.yield_to_normal ? 1 : 0), effective: 'next_dispatch' }; }
        if ((k = sub.match(/^runs\/(run_\d+)\/actions\/([a-z]+)$/))) {
          const r = n.runs.find((x) => x.run_id === k[1]); if (!r) throw new HttpErr(404, 'Run or resource not found'); const a = k[2];
          if (!['pause', 'resume', 'cancel', 'clean', 'retry', 'evaluate', 'analyze', 'priority', 'expedite'].includes(a)) throw new HttpErr(400, `Unsupported run action: ${a}`);
          if (['priority', 'expedite'].includes(a)) needAdmin(s); else if (!annotate(s, r).can_manage) throw new HttpErr(403, 'Only your own experiments are accessible');
          audit(s, `node.post.runs.${r.run_id}.actions.${a}`, { node: n.node_id, run: r.run_id, detail: { body_keys: Object.keys(body) } });
          if (a === 'pause') { if (r.status !== 'RUNNING') throw new HttpErr(400, 'Only RUNNING runs can be paused'); r.status = 'PAUSING'; r._userPause = true; return { ...strip(r), pause: { requested: true, cooperative: true } }; }
          if (a === 'resume') { if (!['PAUSED', 'RECOVERABLE'].includes(r.status) || !r._ckpt) throw new HttpErr(400, 'Only PAUSED/RECOVERABLE runs with a valid checkpoint can be resumed'); r.status = 'PENDING'; r.resume_requested = 1; r.finished_at = null; r.queue_order = ++n.qorder; return strip(r); }
          if (a === 'cancel') { if (body.confirmRunId !== r.run_id) throw new HttpErr(400, 'Confirm the target run ID before this operation'); if (TERMINAL.includes(r.status)) throw new HttpErr(400, `Run ${r.run_id} is already ${r.status}; nothing to cancel`);
            const alive = r.status === 'RUNNING'; r.status = 'CANCELLED'; r.wait_reason = 'cancelled by user'; r.finished_at = iso(Date.now()); r.allocated_gpu_ids = null; return { ...strip(r), cancellation: { requested: true, process_alive: alive } }; }
          if (a === 'retry') { const nid = 'run_' + String(Math.max(...n.runs.map((x) => +x.run_id.slice(4))) + 1).padStart(3, '0');
            const c = mkRun(n.node_id, { id: nid, owner: r.owner_name, project: r.project, version: r.version, desc: r.description, status: 'PENDING', p: 0, total: r.total_samples, sub: 0, need: r._need, model: r._model, prev: r.run_id }); return strip(c); }
          if (a === 'clean') { if (body.confirmRunId !== r.run_id) throw new HttpErr(400, 'Confirm the target run ID before this operation'); if (!TERMINAL.includes(r.status)) throw new HttpErr(400, 'Only terminal runs can be cleaned'); r._ckpt = null; r.checkpoint_meta = null; return { schema_version: 1, run_id: r.run_id, dry_run: false, eligible: true, bytes: 0, disk_bytes_estimate: 0, entries: [], cleared_directories: ['checkpoints', 'artifacts'], audit_log: '/srv/rexp-lab/.platform/cleanup.jsonl' }; }
          if (a === 'priority') { const pr = parseInt(body.priority, 10); if (isNaN(pr) || pr < -100 || pr > 100) throw new HttpErr(400, 'priority must be an integer between -100 and 100'); r.priority = pr; return { run_id: r.run_id, priority: pr, effective: 'next_dispatch' }; }
          if (a === 'expedite') { const fresh = priorityPlan(n, r); if (JSON.stringify(fresh) !== JSON.stringify(body.confirmation)) throw new HttpErr(400, 'The GPU allocations changed. Review the updated plan before confirming');
            n.plan = { ...fresh, id: uuid() }; fresh.pause.forEach(({ run_id }) => { const h = n.runs.find((x) => x.run_id === run_id); h.status = 'PAUSING'; h.yield_target = r.run_id; h.yield_resume = 1; }); lastTick = 0; return fresh; }
          if (a === 'evaluate') return { kv_error: { kv_error: 0.0198, kv_steps_saved: 64 } };
          if (a === 'analyze') return { 'analysis/summary.py': { ok: true } };
        }
        if (sub === 'submit') { if (n.status === 'maintenance') throw new HttpErr(503, `Node '${n.node_id}' is in maintenance mode and not accepting new submissions`); throw new HttpErr(400, 'Submit from the CLI in this demo'); }
        throw new HttpErr(404, 'Endpoint not found');
      }
    }
    throw new HttpErr(404, 'Hub endpoint not found');
  }

  const realFetch = window.fetch.bind(window);
  window.fetch = async (input, init = {}) => {
    const url = new URL(typeof input === 'string' ? input : input.url, 'http://hub.local');
    if (!url.pathname.startsWith('/api/v1/hub/')) return realFetch(input, init);
    const method = (init.method || 'GET').toUpperCase();
    const q = Object.fromEntries(url.searchParams.entries());
    let body = {};
    try { body = init.body ? JSON.parse(init.body) : {}; } catch (e) { body = {}; }
    const auth = (init.headers && (init.headers.Authorization || init.headers.authorization)) || '';
    const token = auth.startsWith('Bearer ') ? auth.slice(7) : '';
    await new Promise((r) => setTimeout(r, 60 + Math.random() * 140));
    try {
      const data = await route(method, decodeURIComponent(url.pathname), q, body, token);
      return new Response(JSON.stringify(data), { status: 200, headers: { 'Content-Type': 'application/json; charset=utf-8' } });
    } catch (e) {
      const status = e.status || 500;
      if (!e.status) console.error(e);
      return new Response(JSON.stringify({ error: e.status ? e.message : 'Hub internal error; inspect service logs' }), { status, headers: { 'Content-Type': 'application/json; charset=utf-8' } });
    }
  };
})();
