/* =====================================================================
 * 集群 page: cards as a seat map + per-node queue lane
 * data: GET /hub/overview, GET /hub/queue, GET /hub/runs?status=RUNNING
 * ===================================================================== */
const VRAM_BUSY_MB = (backend, totalGib) => (backend || '').toLowerCase() === 'npu' ? Math.max(4608, (totalGib || 64) * 1024 * 0.08) : 512;

function nodeFacts(n) {
  const res = n.resources || {}; const gpus = res.gpus || []; const backend = (res.acceleratorBackend || 'cuda').toLowerCase();
  const disk = (n.storage && n.storage.disk) || null;
  const sched = n.scheduler || {};
  const f = {
    online: !!n.online, maint: n.status === 'maintenance', disabled: n.status === 'disabled',
    diskLow: !!(disk && disk.low_space), disk, sched, accepting: !!sched.accepting_work, backend, gpus,
    procs: res.processes || [], cloud: !!(n.info && n.info.cloud_container),
  };
  f.dispatching = f.online && f.accepting && !f.diskLow;
  f.acceptsNew = f.dispatching && !f.maint && !f.disabled;
  return f;
}
function queueByNode() {
  const m = {}; ((S.queue && S.queue.runs) || []).forEach((r) => { (m[r.node_id] = m[r.node_id] || []).push(r); });
  Object.values(m).forEach((l) => l.sort((a, b) => a.queue_position - b.queue_position));
  return m;
}
const runningMap = () => { const m = {}; ((S.running && S.running.runs) || []).forEach((r) => { m[r.node_id + '/' + r.run_id] = r; }); return m; };
const qkey = (r) => r.lease_id || r.run_id;

/* classify a queue row's wait_reason (backend text) into a short label */
function waitInfo(r, rows, f) {
  const w = String(r.wait_reason || ''); const lw = w.toLowerCase();
  const holder = rows.find((x) => (x.reserved_gpu_ids || []).length && x !== r);
  if (r.priority_run) return { k: 'warn', icon: 'zap', t: '优先让位中，等占位实验保存断点' };
  if ((r.reserved_gpu_ids || []).length) return { k: 'resv', icon: 'lock', t: `留住 ${r.reserved_gpu_ids.map((i) => '#' + i).join(' ')} · 还差 ${Math.max(0, (r.requested_gpu_count || 0) - r.reserved_gpu_ids.length)} 张` };
  if (f && !f.online) return { k: 'mut', icon: 'off', t: '节点离线' };
  if (f && !f.accepting) return { k: 'warn', icon: 'pause', t: '节点调度已停止' };
  if (lw.includes('disk')) return { k: 'bad', icon: 'disk', t: '磁盘不足，暂停派发' };
  if (lw.includes('environment') || lw.includes('python')) return { k: 'bad', icon: 'alert', t: '环境未就绪' };
  if (lw.includes('model mismatch')) return { k: 'bad', icon: 'ban', t: '没有这种型号的卡' };
  if (lw.includes('search concurrency')) return { k: 'mut', icon: 'hour', t: '搜索并发已满，等同组 trial' };
  if (lw.includes('higher-ranked')) return { k: 'mut', icon: 'lock', t: holder ? `空卡已留给第 ${holder.queue_position} 位` : '空卡已留给前面的任务' };
  if (lw.includes('external')) return { k: 'warn', icon: 'user', t: '被平台外进程占着' };
  if (lw.includes('schedule') || lw.includes('window')) return { k: 'warn', icon: 'hour', t: '不在允许运行的时段' };
  if (lw.includes('not this node')) return { k: 'mut', icon: 'server', t: '指定了别的节点' };
  if (lw.includes('vram')) return { k: 'mut', icon: 'hour', t: '显存不够大' };
  if (lw.includes('need')) { const m = w.match(/need (\d+)/); return { k: 'mut', icon: 'hour', t: `等 ${m ? m[1] : ''} 张空卡` }; }
  if (!w) return { k: 'next', icon: 'play', t: '下一轮启动' };
  return { k: 'mut', icon: 'hour', t: w.slice(0, 60) };
}

function cellState(n, f, g, resvMap) {
  const total = g.totalMemory || 0, used = g.usedMemory ?? 0;
  const procs = f.procs.filter((p) => p.gpuIndex === g.index);
  const run = g.activeRun;
  if (!f.online) return { kind: 'off' };
  if (run) {
    const intruders = f.cloud ? [] : procs.filter((p) => p.username && p.username !== run.owner_name);
    return { kind: 'run', run, intruders, stalled: !!g.stalled };
  }
  if (procs.length || used * 1024 >= VRAM_BUSY_MB(f.backend, total)) return { kind: 'ext', procs, user: (procs.find((p) => p.username) || {}).username || null };
  const rv = resvMap[g.index]; if (rv) return { kind: 'resv', q: rv };
  if (!f.acceptsNew) return { kind: 'blocked' };
  return { kind: 'free' };
}

function blockedReason(f) {
  if (f.maint) return { icon: 'wrench', t: '节点维护中：不接收新提交，已经在排队的任务仍会派发到这里' };
  if (f.diskLow) return { icon: 'disk', t: `磁盘余 ${f.disk.free_gb}G，低于 ${f.disk.min_free_gb}G，暂停派发` };
  if (!f.accepting) return { icon: 'pause', t: '节点调度已停止' };
  return { icon: 'ban', t: '暂不可用' };
}

/* The Hub only maps activeRun from each node's 30 newest runs with status RUNNING, so long-running
   or PAUSING runs come back with activeRun=null. Fill those cards from the runs lists. */
function backfillActiveRuns(ov, rows) {
  const by = {}; rows.forEach((r) => parseIds(r.allocated_gpu_ids).forEach((i) => { by[r.node_id + ':' + i] = r; }));
  ov.nodes.forEach((n) => ((n.resources && n.resources.gpus) || []).forEach((g) => {
    if (g.activeRun) return; const r = by[n.node_id + ':' + g.index]; if (!r) return;
    g.activeRun = { run_id: r.run_id, project: r.project, owner_name: r.owner_name, status: r.status, progress: r.progress, total_samples: r.total_samples, description: r.description };
  }));
}
/* ------------------------- data ------------------------- */
PAGES.cluster = {
  async load(fresh = false) {
    const [ov, q, run, pausing] = await Promise.all([
      api('GET', '/api/v1/hub/overview' + (fresh ? '?fresh=1' : '')),
      api('GET', '/api/v1/hub/queue?limit_per_node=100').catch(() => ({ runs: [], errors: {} })),
      api('GET', '/api/v1/hub/runs?status=RUNNING&limit_per_node=100').catch(() => ({ runs: [] })),
      api('GET', '/api/v1/hub/runs?status=PAUSING&limit_per_node=50').catch(() => ({ runs: [] })),
    ]);
    backfillActiveRuns(ov, [...run.runs, ...pausing.runs]);
    S.overview = ov; S.queue = q; S.running = { ...run, runs: [...run.runs, ...pausing.runs] }; S.lastSync = Date.now();
    Object.keys(S.stopping).forEach((nid) => { const n = ov.nodes.find((x) => x.node_id === nid); if (!n || !n.scheduler || !n.scheduler.accepting_work || Date.now() - S.stopping[nid] > 240000) delete S.stopping[nid]; });
    const names = [];
    ov.nodes.forEach((n) => ((n.resources && n.resources.gpus) || []).forEach((g) => g.activeRun && names.push(g.activeRun.owner_name)));
    ov.nodes.forEach((n) => ((n.resources && n.resources.processes) || []).forEach((p) => p.username && names.push(p.username)));
    q.runs.forEach((r) => names.push(r.owner_name)); learn(names);
  },
  async render() {
    if (!S.overview) $('main').innerHTML = `<div class="empty">${ic('refresh')}<div>正在读取集群状态…</div></div>`;
    await this.load(); this.draw();
    if (S.probe.need) probeRun();
  },
  async poll() { await this.load(); this.draw(); if (S.probe.need && Date.now() - (S.probe.at || 0) > 30000) probeRun(true); },
  draw() {
    if (S.route !== 'cluster') return;
    const ov = S.overview; const Q = queueByNode(); const RM = runningMap();
    const counts = { total: 0, run: 0, avail: 0, resv: 0, disk: 0, maint: 0, paused: 0, ext: 0, offNodes: 0 };
    const people = {}; const extUsers = {}; const alerts = [];
    const rows = ov.nodes.map((n) => {
      const f = nodeFacts(n); const qrows = Q[n.node_id] || [];
      const resvMap = {}; qrows.forEach((r) => (r.reserved_gpu_ids || []).forEach((i) => { resvMap[i] = r; }));
      if (!f.online) counts.offNodes++;
      const states = f.gpus.map((g) => {
        const st = cellState(n, f, g, resvMap); counts.total++;
        if (st.kind === 'run') { counts.run++; people[st.run.owner_name] = people[st.run.owner_name] || { u: 0, q: 0 }; people[st.run.owner_name].u++;
          if (st.stalled) alerts.push({ sev: 'bad', icon: 'zap', txt: `<b>${esc(n.node_id)} #${g.index}</b> 算力 0%`, w: dur(g.zeroUtilSeconds * 1000, true), go: [n.node_id, g.index] });
          st.intruders.forEach((p) => alerts.push({ sev: 'bad', icon: 'user', txt: `<b>${esc(n.node_id)} #${g.index}</b> ${esc(p.username)} 挤进 ${esc(st.run.owner_name)} 的卡`, w: `${(p.usedMemory || 0).toFixed(1)}G`, go: [n.node_id, g.index] })); }
        else if (st.kind === 'ext') { counts.ext++; const u = st.user || 'pid ' + ((st.procs[0] || {}).pid || '?'); extUsers[u] = (extUsers[u] || 0) + 1;
          alerts.push({ sev: 'warn', icon: 'user', txt: `<b>${esc(n.node_id)} #${g.index}</b> ${esc(u)} 绕过平台`, w: `${(g.usedMemory || 0).toFixed(1)}G`, go: [n.node_id, g.index] }); }
        else if (st.kind === 'resv') counts.resv++;
        else if (st.kind === 'blocked') { if (f.maint) counts.maint++; else if (f.diskLow) counts.disk++; else counts.paused++; }
        else if (st.kind === 'free') counts.avail++;
        return st;
      });
      qrows.forEach((r) => { people[r.owner_name] = people[r.owner_name] || { u: 0, q: 0 }; people[r.owner_name].q += r.requested_gpu_count || 0; });
      qrows.filter((r) => (r.reserved_gpu_ids || []).length).forEach((r) => alerts.push({ sev: 'info', icon: 'lock', txt: `<b>${esc(n.node_id)}</b> ${r.reserved_gpu_ids.length} 张卡留给 ${esc(r.owner_name)}，空等中`, w: dur(Date.now() - tms(r.submitted_at), true), go: [n.node_id, r.reserved_gpu_ids[0]] }));
      if (f.online && f.diskLow) alerts.push({ sev: 'bad', icon: 'disk', txt: `<b>${esc(n.node_id)}</b> 磁盘余 ${f.disk.free_gb}G`, w: '停派发', go: [n.node_id] });
      if (f.online && !f.accepting) alerts.push({ sev: 'warn', icon: 'pause', txt: `<b>${esc(n.node_id)}</b> 调度已停止`, w: '', go: [n.node_id] });
      if (!f.online) alerts.push({ sev: 'off', icon: 'off', txt: `<b>${esc(n.node_id)}</b> ${n.status === 'disabled' ? '已停用' : '离线'}`, w: n.ssh_tunnel && !n.ssh_tunnel.connected ? '隧道重连中' : '', go: [n.node_id] });
      if (f.maint) alerts.push({ sev: 'off', icon: 'wrench', txt: `<b>${esc(n.node_id)}</b> 维护中`, w: '', go: [n.node_id] });
      return { n, f, qrows, states, RM };
    });
    const sevOrder = { bad: 0, warn: 1, info: 2, off: 3 }; alerts.sort((a, b) => sevOrder[a.sev] - sevOrder[b.sev]);
    $('main').innerHTML = `
      <div class="band">
        <section class="panel pad p-avail" id="p-avail">${availHtml(counts)}</section>
        <section class="panel pad"><div class="ph">谁在用<span class="r">实心 在跑 · 空心 排队</span></div><div class="people">${peopleHtml(people, extUsers)}</div></section>
        <section class="panel pad"><div class="ph">需要处理${alerts.length ? `<span class="r">${alerts.length} 项</span>` : ''}</div><div class="alerts">${alerts.slice(0, 7).map((a) => `<button class="al ${a.sev}" data-act="go" data-go="${a.go.join(',')}">${ic(a.icon)}<span>${a.txt}</span><span class="w num">${a.w}</span></button>`).join('') || `<div class="empty" style="padding:18px">${ic('check')}<div>一切正常</div></div>`}</div></section>
      </div>
      <div class="legend">
        <span><i class="lg" style="background:linear-gradient(90deg,#3b82f6 0 58%,transparent 58% 64%,#2a4f8f 64%)"></i>左柱 显存 · 右柱 算力 · 颜色 = 谁在用</span>
        <span><i class="lg" style="background:color-mix(in srgb,#3b82f6 30%,var(--surface))"></i>横条 = 任务进度</span>
        <span><i class="lg" style="border:1px dashed var(--line-dash)"></i>空闲</span>
        <span><i class="lg" style="border:1.5px dashed #65a30d;background:repeating-linear-gradient(135deg,#e7f3d8 0 3px,transparent 3px 6px)"></i>留位（颜色 = 等它的人）</span>
        <span><i class="lg" style="background:repeating-linear-gradient(135deg,var(--warn-soft) 0 3px,var(--surface) 3px 6px);border:1px solid var(--warn-line)"></i>平台外进程</span>
        <span><i class="lg" style="border:1.5px solid var(--bad)"></i>疑似卡死</span>
        <span><i class="lg" style="background:repeating-linear-gradient(135deg,var(--hatch) 0 3px,var(--surface) 3px 6px);border:1px dashed var(--line-dash)"></i>空着但不派发</span>
      </div>
      <section class="nodes">${rows.map(nodeHtml).join('') || `<div class="panel empty">${ic('server')}<div>还没有接入算力节点${isAdmin() ? '，去「节点与成员 → 接入」添加' : ''}</div></div>`}</section>`;
    PAGES.cluster.rows = rows;
  },
};

function availHtml(c) {
  const why = [
    ['resv', '被留位', c.resv, 'repeating-linear-gradient(135deg,#c7d2fe 0 3px,transparent 3px 6px)'],
    ['disk', '磁盘不足', c.disk, 'repeating-linear-gradient(135deg,var(--hatch) 0 3px,transparent 3px 6px)'],
    ['maint', '维护中', c.maint, 'repeating-linear-gradient(135deg,var(--hatch) 0 3px,transparent 3px 6px)'],
    ['paused', '调度停止', c.paused, 'repeating-linear-gradient(135deg,var(--hatch) 0 3px,transparent 3px 6px)'],
    ['ext', '平台外占用', c.ext, 'repeating-linear-gradient(135deg,var(--warn) 0 2px,var(--warn-soft) 2px 5px)'],
  ].filter((w) => w[2]);
  const models = {}; ((S.overview && S.overview.nodes) || []).forEach((n) => ((n.resources && n.resources.gpus) || []).forEach((g) => { models[modelToken(g.name)] = true; }));
  const P = S.probe;
  return `<div class="ph">现在能立刻用的卡<span class="r">在跑 ${c.run}${c.offNodes ? ` · 离线节点 ${c.offNodes}` : ''}</span></div>
    <div class="avail-top"><span class="avail-big num">${c.avail}</span><span class="avail-of num">/ ${c.total} 张</span></div>
    <div class="why">${why.map((w) => `<button data-act="why" data-why="${w[0]}" class="${S.why === w[0] ? 'on' : ''}"><i class="sw-c" style="background:${w[3]}"></i>${w[1]}<b class="num">${w[2]}</b></button>`).join('')}</div>
    <div class="probe">
      ${ic('target', '', 'color:var(--text-3)')}<span style="font-size:12.5px;font-weight:500">找卡</span>
      <span class="step"><button data-act="need" data-d="-1" aria-label="减少">−</button><span class="num">${P.need || '–'}</span><button data-act="need" data-d="1" aria-label="增加">+</button></span>
      ${P.need ? `<button class="icon-btn" data-act="need" data-d="clear" title="清除" style="width:26px;height:26px">${ic('x', 's')}</button>` : ''}
      <span class="seg">${['任意', ...Object.keys(models)].map((m) => `<button data-act="model" data-m="${m}" class="${(P.model || '任意') === m ? 'on' : ''}">${m}</button>`).join('')}</span>
      <div class="probe-res" id="probe-res">${probeResHtml()}</div>
    </div>`;
}
function peopleHtml(people, ext) {
  const rows = Object.entries(people).map(([o, v]) => ({ o, ...v })).concat(Object.entries(ext).map(([o, u]) => ({ o, u, q: 0, ext: true })));
  rows.sort((a, b) => b.u - a.u || b.q - a.q);
  if (!rows.length) return `<div class="empty" style="padding:18px">现在没人在用</div>`;
  const max = Math.max(...rows.map((r) => r.u + r.q), 1); const W = 100 / max;
  return rows.slice(0, 8).map((r) => `<button class="prow ${S.focus && S.focus !== r.o ? 'dim' : ''}" data-act="focus" data-o="${esc(r.o)}" style="--c:${r.ext ? EXT_C : col(r.o)}">
      <span class="pname ${r.o === myName() ? 'me' : ''}">${r.ext ? ic('user', 'xs', 'color:var(--warn)') : '<i class="dot"></i>'}${esc(r.o)}${r.o === myName() ? '<span class="faint" style="font-weight:400">我</span>' : ''}</span>
      <span class="ptrack">${r.u ? `<span class="pseg ${r.ext ? 'ext' : ''}" style="width:${r.u * W}%"></span>` : ''}${r.q ? `<span class="pseg q" style="width:${r.q * W}%"></span>` : ''}</span>
      <span class="pnum num"><b>${r.u}</b>${r.q ? ` +${r.q}` : ''}</span></button>`).join('');
}

function nodeHtml({ n, f, qrows, states, RM }) {
  const P = S.probe.res; const cand = P ? (P.candidates || []).find((c) => c.node_id === n.node_id) : null; const rej = P ? (P.rejected || []).find((c) => c.node_id === n.node_id) : null;
  const chosen = P && P.selected_node === n.node_id; const picked = chosen ? (P.picked || []) : [];
  const tags = [];
  if (!f.online) tags.push(`<span class="tag">${ic('off', 'xs')}${n.status === 'disabled' ? '已停用' : '离线'}${n.ssh_tunnel ? (n.ssh_tunnel.connected ? ' · 隧道正常' : ' · 隧道重连中') : ''}</span>`);
  if (f.maint) tags.push(`<span class="tag">${ic('wrench', 'xs')}维护中</span>`);
  if (f.diskLow) tags.push(`<span class="tag bad">${ic('disk', 'xs')}磁盘余 ${f.disk.free_gb}G</span>`);
  if (f.online && !f.accepting) tags.push(`<span class="tag warn">${ic('pause', 'xs')}调度${(STATUS[f.sched.status] || {}).t || '已停止'}</span>`);
  if (f.cloud) tags.push(`<span class="tag line">云容器</span>`);
  if (P && P.need) {
    if (chosen) tags.push(S.probe.warn ? `<span class="tag warn">${ic('alert', 'xs')}会派到这里，但要排队</span>` : `<span class="tag pick">${ic('check', 'xs')}${cand && cand.can_run_immediately ? '你的任务会落在这' : '会派到这里排队'}</span>`);
    else if (cand) tags.push(`<span class="tag line">${cand.can_run_immediately ? `也可以 · 空 ${cand.free_matching_gpus}` : `排第 ${cand.queued_runs + 1} 位`}</span>`);
    else if (rej && f.online && !f.maint) tags.push(`<span class="tag line">${ic('ban', 'xs')}${esc(rejReason(rej.reason))}</span>`);
  }
  const models = {}; f.gpus.forEach((g) => { const k = shortModel(g.name); models[k] = (models[k] || 0) + 1; });
  const modelLine = f.gpus.length ? Object.entries(models).map(([k, v]) => `${v} × ${esc(k)}`).join(' · ') + ` · ${Math.round(f.gpus[0].totalMemory || 0)}G` : esc(n.description || '');
  const stopping = !!S.stopping[n.node_id];
  const schedSw = !f.online ? '' : stopping ? `<span class="sw" style="color:var(--warn)" title="等在跑的实验保存断点，最多 2 分钟">${ic('hour', 's')}正在停止…</span>`
    : `<button class="sw ${f.accepting ? 'on' : ''}" ${isAdmin() ? `data-act="sched" data-n="${esc(n.node_id)}"` : 'disabled'} title="${isAdmin() ? '' : '仅管理员可切换'}"><span class="tg"></span>${f.accepting ? '调度中' : '调度停止'}</button>`;

  /* cells */
  const C = innerWidth <= 760 ? 4 : 99; const N = f.gpus.length; const cc = Math.max(1, Math.min(C, N || 1));
  const cells = []; const bars = [];
  f.gpus.forEach((g, ix) => {
    const st = states[ix]; const row = Math.floor(ix / cc) * 2 + 1; const colI = ix % cc + 1;
    let cls = 'cell', c = '#94a3b8', ov = '', hdR = '', click = false;
    const vr = g.totalMemory ? Math.min(100, (g.usedMemory || 0) / g.totalMemory * 100) : 0; const ut = Math.max(0, Math.min(100, g.utilization || 0));
    if (st.kind === 'run') { c = col(st.run.owner_name); cls += ' run click'; if (st.stalled) { cls += ' stall'; hdR = `<span class="badge" style="color:var(--bad)">${ic('zap', 'xs')}</span>`; } if (st.intruders.length) hdR = `<span class="badge" style="color:var(--bad)" title="平台外进程">${ic('user', 'xs')}</span>`; }
    else if (st.kind === 'ext') { c = 'var(--warn)'; cls += ' ext'; ov = `<span>${esc(st.user || 'pid ' + ((st.procs[0] || {}).pid || '?'))}</span>`; }
    else if (st.kind === 'resv') { c = col(st.q.owner_name); cls += ' resv click'; ov = `<span>${ic('lock', 'xs')}第 ${st.q.queue_position} 位</span>`; }
    else if (st.kind === 'blocked') cls += ' blocked';
    else if (st.kind === 'off') cls += ' offc';
    else cls += ' free';
    if (P && P.need && cand && !picked.length && st.kind === 'free' && f.acceptsNew) cls += ' cand';
    if (picked.includes(g.index)) { cls += ' picked'; ov = `<span>${ic('check', 'xs')}你的</span>`; }
    const owner = st.kind === 'run' ? st.run.owner_name : st.kind === 'ext' ? st.user : st.kind === 'resv' ? st.q.owner_name : null;
    if (S.focus && owner !== S.focus) cls += ' dim';
    if (S.why) { const hit = (S.why === 'resv' && st.kind === 'resv') || (S.why === 'ext' && st.kind === 'ext') || (st.kind === 'blocked' && ((S.why === 'maint' && f.maint) || (S.why === 'disk' && !f.maint && f.diskLow) || (S.why === 'paused' && !f.maint && !f.diskLow && !f.accepting))); cls += hit ? ' hl' : ' dim'; }
    const temp = g.temperature != null && g.temperature >= 83 ? `<span class="badge" style="color:var(--bad)">${Math.round(g.temperature)}°</span>` : '';
    const showVals = st.kind !== 'off';
    cells.push(`<div class="${cls}" style="--c:${c};grid-row:${row};grid-column:${colI}" data-cell="${esc(n.node_id)}:${g.index}">
      <div class="hd"><span class="num">#${g.index}</span>${hdR || temp}</div>
      <div class="ms"><div class="m v"><i style="height:${st.kind === 'off' ? 0 : vr}%"></i></div><div class="m u"><i style="height:${st.kind === 'off' ? 0 : ut}%"></i></div></div>
      <div class="vs">${showVals ? `<span>${g.usedMemory != null ? Math.round(g.usedMemory) + 'G' : '—'}</span><span class="${st.kind === 'run' && ut <= 0 ? 'z' : ''}">${g.utilization != null ? Math.round(ut) + '%' : '—'}</span>` : '<span></span><span></span>'}</div>
      ${ov ? `<div class="ov">${ov}</div>` : ''}</div>`);
  });
  if (!f.online && !N) cells.push(`<div class="callout" style="align-self:start">${ic('off')}<div><b>${n.status === 'disabled' ? '节点已停用' : 'Hub 连不上这台机器'}</b><div class="faint mono" style="font-size:11.5px;margin-top:2px">${esc(n.error || '')}</div>${n.ssh_tunnel ? `<div class="faint" style="font-size:12px;margin-top:4px">SSH 隧道 ${esc(n.ssh_tunnel.target)}:${n.ssh_tunnel.ssh_port} · ${n.ssh_tunnel.connected ? '已连接' : '正在重连'}${n.ssh_tunnel.last_error ? ' · ' + esc(n.ssh_tunnel.last_error) : ''}</div>` : ''}</div></div>`);
  const seen = new Set();
  f.gpus.forEach((g) => {
    const ar = g.activeRun; if (!ar || seen.has(ar.run_id)) return; seen.add(ar.run_id);
    const full = RM[n.node_id + '/' + ar.run_id] || {}; const idx = f.gpus.map((x, i) => (x.activeRun && x.activeRun.run_id === ar.run_id ? i : -1)).filter((i) => i >= 0);
    const segs = []; let s = [idx[0]]; for (let j = 1; j < idx.length; j++) { if (idx[j] === idx[j - 1] + 1 && Math.floor(idx[j] / cc) === Math.floor(idx[j - 1] / cc)) s.push(idx[j]); else { segs.push(s); s = [idx[j]]; } } segs.push(s);
    const pct = ar.total_samples ? Math.min(100, Math.round((ar.progress || 0) / ar.total_samples * 100)) : null; const e = eta({ ...full, progress: ar.progress, total_samples: ar.total_samples });
    const stalled = idx.some((i) => f.gpus[i].stalled); const c = col(ar.owner_name);
    const dim = (S.focus && ar.owner_name !== S.focus) || S.why;
    segs.forEach((sg) => {
      const row = Math.floor(sg[0] / cc) * 2 + 2, c0 = sg[0] % cc + 1, span = sg.length;
      const right = stalled ? `<b style="color:var(--bad)">0% · ${dur(f.gpus[sg[0]].zeroUtilSeconds * 1000, true)}</b>` : (pct != null ? `${pct}%${e && span >= 2 ? ` · 剩 ${dur(e, true)}` : ''}` : '');
      bars.push(`<button class="bar ${ar.owner_name === myName() ? 'mine' : ''} ${stalled ? 'stallbar' : ''} ${dim ? 'dim' : ''}" style="--c:${c};grid-row:${row};grid-column:${c0}/span ${span}" data-act="run" data-n="${esc(n.node_id)}" data-r="${esc(ar.run_id)}" title="${esc(ar.owner_name + ' · ' + ar.run_id + ' · ' + (ar.description || ''))}">
        <i class="pf" style="width:${pct || 0}%"></i><span class="who">${esc(ar.owner_name)}</span>${span >= 3 ? `<span class="rid">${esc(ar.project || '')} · ${esc(ar.run_id)}</span>` : ''}${span >= 2 ? `<span class="pc num">${right}</span>` : ''}</button>`);
    });
  });
  /* queue lane */
  const qerr = S.queue && S.queue.errors && S.queue.errors[n.node_id];
  const MAX = 3; const show = qrows.length > MAX ? qrows.slice(0, MAX - 1) : qrows;
  const qHtml = !f.online ? `<div class="qempty">${ic('off', 's')}节点离线，队列暂不可见</div>`
    : qerr ? `<div class="qempty">${ic('alert', 's')}${esc(qerr)}</div>`
    : qrows.length ? show.map((r) => queueChip(r, qrows, f)).join('') + (qrows.length > show.length ? `<button class="qmore" data-act="nodeq" data-n="${esc(n.node_id)}">还有 ${qrows.length - show.length} 个 · 查看全部 ${ic('chev', 'xs')}</button>` : '')
    : `<div class="qempty">${ic('check', 's')}没有排队</div>`;
  return `<article class="panel node ${P && P.need && rej ? 'rej' : ''} ${chosen ? (S.probe.warn ? 'chosen warn' : 'chosen') : ''}" id="n-${esc(n.node_id)}">
    <div class="nh">
      <div class="nname">${esc(n.node_id)}${isAdmin() ? `<button class="icon-btn more" data-menu data-act="nodemenu" data-n="${esc(n.node_id)}" style="width:26px;height:26px">${ic('dots')}</button>` : ''}</div>
      <div class="nmodel num">${modelLine}</div>
      ${schedSw}
      ${tags.length ? `<div class="ntags">${tags.join('')}</div>` : ''}
    </div>
    <div class="strip" style="grid-template-columns:${N ? `repeat(${cc},${C === 4 ? 'minmax(0,1fr)' : '64px'})` : '1fr'}">${cells.join('')}${bars.join('')}</div>
    <div class="q"><div class="qh">排队 <b class="num">${f.online && !qerr ? qrows.length : '—'}</b>${qrows.length > 1 && isAdmin() ? '<span class="r">点任务可调整顺位</span>' : ''}</div><div class="qlist">${qHtml}</div></div>
  </article>`;
}
function queueChip(r, rows, f) {
  const w = waitInfo(r, rows, f); const c = col(r.owner_name); const need = r.requested_gpu_count || 0; const got = (r.reserved_gpu_ids || []).length;
  const sq = Array.from({ length: Math.min(need, 8) }, (_, i) => `<i class="${i < got ? 'got' : ''}"></i>`).join('');
  return `<button class="qc ${r.owner_name === myName() ? 'mine' : ''} ${r.priority_run ? 'prio' : ''}" style="--c:${c}" data-act="run" data-n="${esc(r.node_id)}" data-r="${esc(r.run_id)}" data-qk="${esc(qkey(r))}" title="${esc(r.description || '')}">
    <span class="pos num">${r.queue_position}</span>
    <span class="nm"><i class="dot"></i>${esc(r.owner_name)}<span class="faint" style="font-weight:400">${r.lease_id ? 'trial' : esc(r.project || '')}</span></span>
    <span class="why2 ${w.k}">${ic(w.icon, 'xs')}<span>${esc(w.t)}</span></span>
    <span class="need" title="要 ${need} 张${r.requested_gpu_model ? ' ' + esc(r.requested_gpu_model) : ''}">${sq}</span></button>`;
}
function rejReason(s) {
  s = String(s || '');
  if (s.includes('maintenance')) return '维护中'; if (s.includes('disabled')) return '已停用'; if (s.includes('unreachable') || s.includes('offline')) return '离线';
  const m = s.match(/node has (\d+)/); if (m) return `型号不符（只有 ${m[1]} 张）`; if (s.includes('backend')) return '加速器类型不符';
  return s;
}

/* ------------------------- probe (POST /hub/placement/preview) ------------------------- */
function probeResHtml() {
  const P = S.probe;
  if (!P.need) return '<span class="faint">选卡数和型号，看现在提交会落在哪</span>';
  if (P.busy && !P.res) return '<span class="faint">计算中…</span>';
  const r = P.res; if (!r) return '';
  if (!r.selected_node) return `${ic('ban', '', 'color:var(--bad)')}<span>没有符合的节点</span>`;
  const c = r.candidates[0];
  if (P.warn) return `${ic('alert', '', 'color:var(--warn)')}<span style="color:var(--warn);font-weight:600">要排队</span><span>→ <b>${esc(r.selected_node)}</b> · ${esc(P.warn)}</span>`;
  if (c.can_run_immediately) return `${ic('check', '', 'color:var(--pick)')}<span style="color:var(--pick);font-weight:600">现在就能跑</span><span>→ <b>${esc(r.selected_node)}</b> ${(P.picked || []).map((i) => '#' + i).join(' ')}</span>`;
  return `${ic('hour', '', 'color:var(--warn)')}<span style="color:var(--warn);font-weight:600">要排队</span><span>→ <b>${esc(r.selected_node)}</b> · 前面还有 ${c.queued_runs} 个</span>`;
}
let probeSeq = 0;
async function probeRun(silent = false) {
  const P = S.probe; if (!P.need) { P.res = null; PAGES.cluster.draw(); return; }
  const seq = ++probeSeq; P.busy = true; P.at = Date.now(); if (!silent) { const el = $('probe-res'); if (el) el.innerHTML = probeResHtml(); }
  try {
    const res = await api('POST', '/api/v1/hub/placement/preview', { gpu_count: P.need, gpu_model: P.model && P.model !== '任意' ? P.model : null });
    if (seq !== probeSeq) return;
    P.res = res; P.res.need = P.need; P.picked = []; P.warn = '';
    const n = (S.overview.nodes || []).find((x) => x.node_id === res.selected_node);
    const cand = res.candidates[0];
    if (n && cand) {
      const f = nodeFacts(n); const resv = new Set(); ((queueByNode()[n.node_id]) || []).forEach((r) => (r.reserved_gpu_ids || []).forEach((i) => resv.add(i)));
      const tokenRe = P.model && P.model !== '任意' ? new RegExp(`(?<![a-z0-9])${P.model.toLowerCase()}(?![a-z0-9])`) : null;
      const free = f.gpus.filter((g) => (!tokenRe || tokenRe.test(String(g.name).toLowerCase())) && !g.activeRun && !f.procs.some((p) => p.gpuIndex === g.index) && (g.usedMemory || 0) * 1024 < VRAM_BUSY_MB(f.backend, g.totalMemory));
      const usable = free.filter((g) => !resv.has(g.index));
      if (cand.can_run_immediately) {
        const qAhead = ((queueByNode()[n.node_id]) || []).filter((r) => !r.lease_id && (r.requested_gpu_count || 0) <= usable.length);
        if (!cand.scheduler_accepting || !f.accepting) P.warn = 'Hub 会派到这里，但节点调度已停止';
        else if (f.diskLow) P.warn = `Hub 会派到这里，但节点磁盘不足、暂停派发`;
        else if (qAhead.length) P.warn = `Hub 会派到这里，但队列里还有 ${qAhead.length} 个任务会先拿走空卡`;
        else if (usable.length < P.need) P.warn = `Hub 会派到这里，但空卡里有 ${free.length - usable.length} 张已留给队首任务`;
        else P.picked = usable.slice(0, P.need).map((g) => g.index);
      }
    }
  } catch (e) { if (!silent) fail(e); }
  P.busy = false; if (seq === probeSeq) PAGES.cluster.draw();
}
let probeT;
ACT.need = (el) => { const d = el.dataset.d; S.probe.need = d === 'clear' ? 0 : Math.max(0, Math.min(16, S.probe.need + (+d))); S.why = null; S.focus = null; if (!S.probe.need) S.probe.res = null; PAGES.cluster.draw(); clearTimeout(probeT); probeT = setTimeout(() => probeRun(), 220); };
ACT.model = (el) => { S.probe.model = el.dataset.m; if (!S.probe.need) S.probe.need = 1; S.why = null; S.focus = null; PAGES.cluster.draw(); clearTimeout(probeT); probeT = setTimeout(() => probeRun(), 120); };
ACT.why = (el) => { S.why = S.why === el.dataset.why ? null : el.dataset.why; S.focus = null; PAGES.cluster.draw(); };
ACT.focus = (el) => { S.focus = S.focus === el.dataset.o ? null : el.dataset.o; S.why = null; PAGES.cluster.draw(); };
ACT.go = (el) => {
  const [nid, ci] = el.dataset.go.split(','); const a = $('n-' + nid); if (!a) return; a.scrollIntoView({ behavior: 'smooth', block: 'center' });
  a.classList.remove('flash'); void a.offsetWidth; a.classList.add('flash');
  if (ci !== undefined) { const c = qs(`[data-cell="${nid}:${ci}"]`); if (c) { c.classList.remove('flash'); void c.offsetWidth; c.classList.add('flash'); } }
};

/* ------------------------- cell popover ------------------------- */
function cellPop(el) {
  const [nid, ci] = el.dataset.cell.split(':'); const row = (PAGES.cluster.rows || []).find((x) => x.n.node_id === nid); if (!row) return;
  const g = row.f.gpus.find((x) => String(x.index) === ci); const st = row.states[row.f.gpus.indexOf(g)]; const f = row.f;
  if (st.kind === 'off') { showPop(el, `<div class="t">${ic('off')}#${g.index} 离线</div><div class="faint">${esc(row.n.error || '')}</div>`); return; }
  const c = st.kind === 'run' ? col(st.run.owner_name) : st.kind === 'ext' ? 'var(--warn)' : 'var(--text-3)';
  const vr = g.totalMemory ? (g.usedMemory || 0) / g.totalMemory * 100 : 0;
  let note = '';
  if (st.kind === 'run') {
    const full = row.RM[nid + '/' + st.run.run_id] || {}; const ck = parseObj(full.checkpoint_meta);
    note = `${avatar(st.run.owner_name, 'sm')}<span><b>${esc(st.run.owner_name)}</b> · ${esc(st.run.run_id)}<br><span class="faint">${esc(st.run.description || '')}${ck.saved_at ? ` · 断点 ${agoTxt(ck.saved_at)}` : ' · 还没有断点'}</span></span>`;
    if (st.stalled) note += `</div><div class="note">${ic('zap', '', 'color:var(--bad)')}<span>连续 ${dur(g.zeroUtilSeconds * 1000)} 算力为 0，可能卡在通信或数据加载上</span>`;
    st.intruders.forEach((p) => { note += `</div><div class="note">${ic('user', '', 'color:var(--bad)')}<span><b>${esc(p.username)}</b> 的进程 pid ${p.pid} 不经平台占用这张卡 ${(p.usedMemory || 0).toFixed(1)}G，${esc(st.run.owner_name)} 的实验可能 OOM</span>`; });
  } else if (st.kind === 'ext') note = `${ic('user', '', 'color:var(--warn)')}<span>${st.procs.length ? st.procs.map((p) => `<b>${esc(p.username || '未知用户')}</b> pid ${p.pid} ${esc(p.processName || '')} ${(p.usedMemory || 0).toFixed(1)}G`).join('<br>') : '有显存占用但看不到进程'}<br><span class="faint">不经平台调度，平台不会把这张卡分给别人</span></span>`;
  else if (st.kind === 'resv') note = `${ic('lock', '', `color:${col(st.q.owner_name)}`)}<span>留给排第 ${st.q.queue_position} 位 <b>${esc(st.q.owner_name)}</b> 的 ${st.q.requested_gpu_count} 卡任务，凑齐前不给别人用</span>`;
  else if (st.kind === 'blocked') { const b = blockedReason(f); note = `${ic(b.icon)}<span>${esc(b.t)}</span>`; }
  else note = `${ic('check', '', 'color:var(--ok)')}<span>空闲，可以直接派发</span>`;
  showPop(el, `<div class="t">#${g.index} · ${esc(shortModel(g.name))}</div>
    <div class="meter"><span>显存</span><div class="pbar" style="--c:${c}"><div style="width:${vr}%"></div></div><span>${(g.usedMemory ?? 0).toFixed(1)} / ${Math.round(g.totalMemory || 0)}G</span></div>
    <div class="meter"><span>算力</span><div class="pbar" style="--c:${c}"><div style="width:${g.utilization || 0}%"></div></div><span>${g.utilization ?? '—'}%</span></div>
    <div class="faint num" style="font-size:11.5px;margin-top:4px">${g.temperature != null ? Math.round(g.temperature) + '°C' : ''}${g.powerWatts != null ? ` · ${Math.round(g.powerWatts)}${g.powerLimitWatts ? '/' + Math.round(g.powerLimitWatts) : ''}W` : ''}</div>
    <div class="note">${note}</div>`);
}
document.addEventListener('pointerover', (e) => {
  const c = e.target.closest('.cell'); if (c && e.pointerType === 'mouse') cellPop(c);
  qsa('.hl-tmp').forEach((x) => x.classList.remove('hl', 'hl-tmp'));
  const q = e.target.closest('.qc'); if (q) { const k = q.dataset.qk; const row = (S.queue.runs || []).find((r) => qkey(r) === k); (row && row.reserved_gpu_ids || []).forEach((i) => { const el = qs(`[data-cell="${row.node_id}:${i}"]`); if (el) el.classList.add('hl', 'hl-tmp'); }); }
});
document.addEventListener('pointerout', (e) => { if (e.target.closest('.cell')) hidePop(); });
document.addEventListener('click', (e) => {
  const c = e.target.closest('.cell'); if (!c || !c.dataset.cell) return;
  const [nid, ci] = c.dataset.cell.split(':'); const row = (PAGES.cluster.rows || []).find((x) => x.n.node_id === nid); if (!row) return;
  const st = row.states[row.f.gpus.findIndex((g) => String(g.index) === ci)];
  if (st.kind === 'run') openRun(nid, st.run.run_id); else if (st.kind === 'resv') openRun(nid, st.q.run_id); else { cellPop(c); setTimeout(hidePop, 2600); }
});

/* ------------------------- node actions ------------------------- */
ACT.nodemenu = (el) => {
  const n = S.overview.nodes.find((x) => x.node_id === el.dataset.n); const f = nodeFacts(n);
  openMenu(el, `<div class="mh">${esc(n.node_id)}</div>
    <button data-act="nstatus" data-n="${esc(n.node_id)}" data-s="${f.maint ? 'active' : 'maintenance'}">${ic('wrench')}${f.maint ? '结束维护' : '进入维护（不收新提交）'}</button>
    ${f.online ? `<button data-act="autostart" data-n="${esc(n.node_id)}">${ic('rotate')}调度器开机自启：${f.sched.auto_start ? '开' : '关'}</button>` : ''}
    <button data-act="deploy" data-n="${esc(n.node_id)}">${ic('terminal')}配置与升级</button><hr>
    <button data-act="nstatus" data-n="${esc(n.node_id)}" data-s="${n.status === 'disabled' ? 'active' : 'disabled'}">${ic('ban')}${n.status === 'disabled' ? '重新启用' : '停用节点'}</button>
    <button class="dz" data-act="nremove" data-n="${esc(n.node_id)}">${ic('trash')}从集群移除</button>`, 'right');
};
ACT.sched = async (el) => {
  const nid = el.dataset.n; const n = S.overview.nodes.find((x) => x.node_id === nid); const f = nodeFacts(n);
  if (f.accepting) {
    const runs = ((S.running && S.running.runs) || []).filter((r) => r.node_id === nid);
    const list = runs.map((r) => { const ck = parseObj(r.checkpoint_meta); return `<div class="ci ${ck.saved_at ? '' : 'bad'}">${avatar(r.owner_name, 'sm')}<span><b>${esc(r.owner_name)}</b> · ${esc(r.run_id)} <span class="faint">${esc(r.description || '')}</span></span><span class="faint">${ck.saved_at ? `断点 ${agoTxt(ck.saved_at)}` : '<b style="color:var(--bad)">没有断点</b>'}</span></div>`; }).join('');
    const ok = await confirmBox({ title: `停止 ${esc(nid)} 的调度？`, sub: '停止后不再派发新任务，并请求在跑的实验保存断点后暂停',
      body: runs.length ? `<div class="conseq">${list}</div>${runs.some((r) => !parseObj(r.checkpoint_meta).saved_at) ? `<div class="callout bad">${ic('alert')}<span>标红的实验还没有断点。停止后它们会被终止，下次启动调度时标记为失败，进度全部作废。</span></div>` : ''}<div class="faint" style="font-size:12px">节点最多等 2 分钟让实验保存断点，期间调度开关显示「正在停止」。</div>` : `<div class="callout ok">${ic('check')}<span>这台机器上没有在跑的实验。</span></div>`,
      ok: '停止调度', danger: true, okIcon: 'pause' });
    if (!ok) return;
    try { const r = await api('POST', nodeApi(nid, 'scheduler'), { action: 'stop', confirmNodeId: n.node_instance_id }); S.stopping[nid] = Date.now(); toast(r.message || '已请求停止调度'); } catch (e) { fail(e); }
  } else {
    try { const r = await api('POST', nodeApi(nid, 'scheduler'), { action: 'start' }); toast(r.message || '调度已启动'); } catch (e) { fail(e); }
  }
  await PAGES.cluster.load(true); PAGES.cluster.draw();
};
ACT.autostart = async (el) => {
  const n = S.overview.nodes.find((x) => x.node_id === el.dataset.n);
  try { await api('POST', nodeApi(n.node_id, 'scheduler'), { action: 'autostart', enabled: !n.scheduler.auto_start }); toast(`开机自启已${n.scheduler.auto_start ? '关闭' : '开启'}`); await refreshAfterNodeChange(); } catch (e) { fail(e); }
};
ACT.nstatus = async (el) => {
  const nid = el.dataset.n, s = el.dataset.s;
  if (s === 'disabled' && !await confirmBox({ title: `停用 ${esc(nid)}？`, body: `<div class="callout warn">${ic('alert')}<span>停用后 Hub 不再访问这台机器：看不到它的卡和队列，也不能操作上面的实验。机器上已经在跑的实验不受影响。</span></div>`, ok: '停用', danger: true })) return;
  try { await api('POST', `/api/v1/hub/nodes/${encodeURIComponent(nid)}/status`, { status: s }); toast({ active: `${nid} 已恢复`, maintenance: `${nid} 进入维护，在跑实验不受影响`, disabled: `${nid} 已停用` }[s]); await refreshAfterNodeChange(); } catch (e) { fail(e); }
};
ACT.nremove = async (el) => {
  const nid = el.dataset.n;
  const m = openModal({ title: `从集群移除 ${esc(nid)}`, sub: '移除后需要重新接入才能使用', body: `<div class="callout bad">${ic('alert')}<span>会同时删除该节点的成员 UID 绑定和 Hub 托管的 SSH 隧道。机器本身和上面的实验数据不受影响。</span></div><div class="field"><label>输入节点名 <b>${esc(nid)}</b> 确认</label><input class="input mono" id="rm-confirm" autocomplete="off"></div>`,
    foot: `<button class="btn" data-x="modal">取消</button><button class="btn dz solid" id="rm-ok" disabled>${ic('trash')}移除</button>` });
  const inp = qs('#rm-confirm', m), ok = qs('#rm-ok', m); inp.oninput = () => { ok.disabled = inp.value.trim() !== nid; };
  ok.onclick = async () => { try { await api('DELETE', `/api/v1/hub/nodes/${encodeURIComponent(nid)}`); closeModal(); toast(`${nid} 已移除`); await refreshAfterNodeChange(); } catch (e) { fail(e); } };
};
async function refreshAfterNodeChange() { if (S.route === 'cluster') { await PAGES.cluster.load(true); PAGES.cluster.draw(); } else if (PAGES[S.route]) await PAGES[S.route].render(); }

/* node queue drawer (full list) */
ACT.nodeq = (el) => openNodeQueue(el.dataset.n);
function openNodeQueue(nid) {
  const rows = queueByNode()[nid] || []; const n = S.overview.nodes.find((x) => x.node_id === nid); const f = nodeFacts(n);
  const d = openDrawer(`<div class="dh"><div class="who">${ic('server', 's')}${esc(nid)} · 排队 ${rows.length}</div><h3>等待队列</h3><div class="faint" style="font-size:12.5px">按调度顺序排列；点任务查看详情${isAdmin() ? '、调整顺位或发起优先让位' : ''}</div><button class="icon-btn close" data-x="drawer">${ic('x')}</button></div>
    <div class="db"><div class="qlist">${rows.map((r) => queueChip(r, rows, f)).join('')}</div>
    <div class="callout">${ic('info')}<span>调整顺位只改变排队顺序，不会暂停任何在跑的实验。需要立刻腾卡时，用任务详情里的「优先让位」，它会先列出要暂停的实验和它们的断点情况。</span></div></div>`);
  d._key = 'q:' + nid;
}
