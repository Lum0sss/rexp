/* =====================================================================
 * 实验 page + run drawer + run actions (priority / expedite with preview)
 * data: GET /hub/runs, GET /hub/queue, GET /hub/nodes/{n}/runs/{rid}[/logs|/results|/storage]
 * ===================================================================== */
const RUNF = { view: 'all', node: '', search: '', owner: '' };
const VIEWS = [['all', '全部'], ['mine', '我的'], ['queue', '排队中'], ['RUNNING', '运行中'], ['active', '未结束'], ['FAILED', '失败']];

PAGES.runs = {
  data: null,
  async load() {
    const v = RUNF.view; const p = new URLSearchParams();
    if (RUNF.search) p.set('search', RUNF.search); if (RUNF.owner) p.set('owner', RUNF.owner);
    let data;
    if (v === 'queue') { p.set('limit_per_node', '100'); data = await api('GET', '/api/v1/hub/queue?' + p); }
    else { p.set('limit_per_node', '50'); p.set('status', ['all', 'mine'].includes(v) ? 'all' : v); if (v === 'mine') p.set('mine', '1'); data = await api('GET', '/api/v1/hub/runs?' + p); }
    if (!S.overview) S.overview = await api('GET', '/api/v1/hub/overview').catch(() => null);
    learn(data.runs.map((r) => r.owner_name)); this.data = data; S.lastSync = Date.now();
  },
  async render() {
    const nodes = ((S.overview && S.overview.nodes) || []).map((n) => n.node_id);
    if (!$('runs-list')) {
      $('main').innerHTML = `<div class="page-h"><h1>实验</h1><span class="sub" id="runs-sub"></span></div>
        <section class="panel"><div class="toolbar">
          <div class="seg" id="runs-views">${VIEWS.filter(([k]) => k !== 'mine' || !isAdmin()).map(([k, t]) => `<button data-act="rview" data-v="${k}" class="${RUNF.view === k ? 'on' : ''}">${t}</button>`).join('')}</div>
          <label class="search">${ic('search', 's')}<input class="input" id="runs-q" placeholder="搜索 run、项目、说明、提交者" value="${esc(RUNF.search)}"></label>
          <select class="input select" id="runs-node" style="width:150px"><option value="">全部节点</option></select>
        </div><div class="list" id="runs-list"><div class="empty">读取中…</div></div></section>`;
      let t; $('runs-q').oninput = (e) => { clearTimeout(t); t = setTimeout(() => { RUNF.search = e.target.value.trim(); this.refresh(); }, 280); };
      $('runs-node').onchange = (e) => { RUNF.node = e.target.value; this.draw(); };
    }
    await this.load(); this.draw();
  },
  async refresh() { await this.load(); this.draw(); },
  async poll() { await this.refresh(); },
  draw() {
    if (S.route !== 'runs' || !this.data) return;
    const sel = $('runs-node'); const nodes = [...new Set([...((S.overview && S.overview.nodes) || []).map((n) => n.node_id), ...this.data.runs.map((r) => r.node_id)])];
    if (sel.options.length !== nodes.length + 1) sel.innerHTML = '<option value="">全部节点</option>' + nodes.map((n) => `<option ${RUNF.node === n ? 'selected' : ''}>${esc(n)}</option>`).join('');
    let rows = this.data.runs; if (RUNF.node) rows = rows.filter((r) => r.node_id === RUNF.node);
    const errs = Object.entries(this.data.errors || {});
    $('runs-sub').textContent = `${rows.length} 条${errs.length ? ` · ${errs.length} 个节点不可达` : ''}`;
    const isQ = RUNF.view === 'queue';
    let html = '';
    if (isQ) {
      const by = {}; rows.forEach((r) => (by[r.node_id] = by[r.node_id] || []).push(r));
      html = Object.entries(by).map(([nid, list]) => { list.sort((a, b) => a.queue_position - b.queue_position); const n = ((S.overview && S.overview.nodes) || []).find((x) => x.node_id === nid); const f = n ? nodeFacts(n) : null; return `<div class="grp-h">${esc(nid)} · ${list.length} 个排队</div>` + list.map((r) => runRowHtml(r, list, f)).join(''); }).join('');
    } else html = rows.map((r) => runRowHtml(r)).join('');
    $('runs-list').innerHTML = (errs.length ? `<div class="callout warn" style="margin:12px 14px 0">${ic('off')}<span>${errs.map(([k, v]) => `<b>${esc(k)}</b> 不可达`).join('、')}，它们的实验暂时不在列表里。</span></div>` : '') +
      (html || `<div class="empty">${ic('search')}<div>没有符合条件的实验</div></div>`);
  },
};
ACT.rview = (el) => { RUNF.view = el.dataset.v; qsa('#runs-views button').forEach((b) => b.classList.toggle('on', b === el)); PAGES.runs.refresh(); };

function runRowHtml(r, qlist = null, f = null) {
  const c = col(r.owner_name); const ids = parseIds(r.allocated_gpu_ids); const isQ = !!qlist;
  const pct = r.total_samples ? Math.min(100, Math.round((r.progress || 0) / r.total_samples * 100)) : null; const e = r.status === 'RUNNING' ? eta(r) : null;
  const res = parseObj(r.resources); const need = r.requested_gpu_count ?? res.gpu_count ?? 0;
  let mid;
  if (isQ) { const w = waitInfo(r, qlist, f); mid = `<span class="st ${w.k === 'bad' ? 'bad' : w.k === 'warn' ? 'warn' : w.k === 'next' ? 'ok' : 'mut'}">${ic(w.icon, 'xs')}${esc(w.t)}</span>`; }
  else if (r.status === 'RUNNING' && pct != null) mid = `<div style="display:flex;flex-direction:column;gap:4px"><div class="pbar" style="--c:${c}"><div style="width:${pct}%"></div></div><span class="faint num" style="font-size:11.5px">${pct}%${e ? ` · 剩 ${dur(e, true)}` : ''}</span></div>`;
  else if (r.status === 'FAILED') mid = `<span class="faint" style="font-size:12px;color:var(--bad);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;display:block">${esc((r.error_message || '').split('\n')[0])}</span>`;
  else if (pct != null && r.progress) mid = `<span class="faint num" style="font-size:12px">${pct}%${r.status === 'PAUSED' || r.status === 'RECOVERABLE' ? ' · 可续跑' : ''}</span>`;
  else if (QUEUED.includes(r.status)) { const w = waitInfo(r, [], null); mid = `<span class="st ${w.k === 'bad' ? 'bad' : w.k === 'warn' ? 'warn' : 'mut'}" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;display:flex">${ic(w.icon, 'xs')}${esc(w.t)}</span>`; }
  else mid = '<span class="faint">—</span>';
  const where = ids.length ? ids.map((i) => `<span class="gchip">#${i}</span>`).join('') : need ? `<span class="gchip">${need} 张${(r.requested_gpu_model || res.gpu_model) ? ' ' + esc(r.requested_gpu_model || res.gpu_model) : ''}</span>` : '<span class="gchip">CPU</span>';
  const when = r.status === 'RUNNING' ? `已跑 ${since(r.started_at)}` : TERMINAL.includes(r.status) || ['PAUSED', 'RECOVERABLE'].includes(r.status) ? agoTxt(r.finished_at || r.submitted_at) : `等了 ${since(r.submitted_at)}`;
  return `<div class="row run-row" data-act="run" data-n="${esc(r.node_id)}" data-r="${esc(r.run_id)}">
    ${isQ ? `<span class="num faint" style="font-weight:700;text-align:center">${r.queue_position}</span>` : avatar(r.owner_name, 'sm')}
    <div class="cellc"><div class="t1"><b>${esc(r.description || r.experiment_name || r.run_id)}</b>${r.run_kind === 'tune' ? '<span class="tag acc">搜索</span>' : ''}${r.lease_id ? '<span class="tag acc">trial</span>' : ''}${r.priority ? `<span class="tag ${r.priority < 0 ? 'warn' : 'line'}">P${r.priority}</span>` : ''}</div>
      <div class="t2"><span style="color:${c};font-weight:600">${esc(r.owner_name)}</span> · <span class="mono">${esc(r.run_id)}</span> · ${esc(r.project || '')}${r.version ? '/' + esc(r.version) : ''}</div></div>
    <div class="cellc hide-m">${isQ ? stHtml(r.status) : stHtml(r.status)}</div>
    <div class="cellc">${mid}</div>
    <div class="cellc hide-m"><div class="chips"><span class="gchip" style="background:transparent;padding:0;color:var(--text-2)">${esc(r.node_id)}</span>${where}</div></div>
    <div class="cellc hide-m faint num" style="font-size:12px;text-align:right">${when}</div></div>`;
}

/* ------------------------- run drawer ------------------------- */
ACT.run = (el) => openRun(el.dataset.n, el.dataset.r);
const RD = { nid: null, rid: null, tab: 'sum', d: null };
async function openRun(nid, rid, tab = 'sum') {
  RD.nid = nid; RD.rid = rid; RD.tab = tab;
  const d = openDrawer(`<div class="dh"><div class="who">${esc(nid)} · ${esc(rid)}</div><h3>读取中…</h3><button class="icon-btn close" data-x="drawer">${ic('x')}</button></div>`);
  d._key = nid + '/' + rid;
  try { RD.d = await api('GET', nodeApi(nid, `runs/${encodeURIComponent(rid)}`)); }
  catch (e) { qs('h3', d).textContent = '读取失败'; d.insertAdjacentHTML('beforeend', `<div class="db"><div class="callout bad">${ic('alert')}<span>${esc(e.message)}</span></div></div>`); return; }
  if (RD.d.run_kind === 'tune') { closeDrawer(); openTune(nid, rid); return; }
  if (QUEUED.includes(RD.d.status)) await refreshNodeQueue(nid);
  if (!S.overview) S.overview = await api('GET', '/api/v1/hub/overview').catch(() => null);
  learn([RD.d.owner_name]); drawRun();
}
/* the cluster page keeps S.queue fresh; from other pages pull this node's queue on demand */
async function refreshNodeQueue(nid) {
  try {
    const q = await api('GET', nodeApi(nid, 'queue?page=1&page_size=100'));
    const rows = q.runs.map((r) => ({ ...r, node_id: nid }));
    const others = ((S.queue && S.queue.runs) || []).filter((r) => r.node_id !== nid);
    S.queue = { ...(S.queue || { errors: {} }), runs: [...others, ...rows] };
  } catch (e) { /* keep whatever we had */ }
}
const ckptEnabled = (row) => { const m = /checkpoint:\s*\n(?:\s+.*\n)*?\s+enabled:\s*(true|false)/i.exec(row.config_snapshot || ''); return m ? m[1].toLowerCase() === 'true' : null; };
function drawRun() {
  const r = RD.d; const nid = RD.nid; const c = col(r.owner_name); const d = $('drawer'); if (d._key !== nid + '/' + r.run_id) return;
  d.innerHTML = `<div class="dh" style="--c:${c}"><div class="who">${avatar(r.owner_name, 'sm')}<b style="color:var(--text)">${esc(r.owner_name)}</b> · ${esc(nid)} · ${stHtml(r.status)}</div>
      <h3>${esc(r.description || r.experiment_name || r.run_id)}</h3><div class="mono faint">${esc(r.run_id)} · ${esc(r.project)}/${esc(r.version)} · ${esc(r.environment || '')}</div>
      <button class="icon-btn close" data-x="drawer">${ic('x')}</button></div>
    <div class="dtabs">${[['sum', '概况'], ['log', '日志'], ['cfg', '配置'], ['res', '结果']].map(([k, t]) => `<button data-act="rtab" data-t="${k}" class="${RD.tab === k ? 'on' : ''}">${t}</button>`).join('')}</div>
    <div class="db" id="rd-body" style="--c:${c}"></div>
    <div class="acts" id="rd-acts">${runActions(r)}</div>`;
  drawRunTab();
}
ACT.rtab = (el) => { RD.tab = el.dataset.t; qsa('.dtabs button').forEach((b) => b.classList.toggle('on', b === el)); drawRunTab(); };
async function drawRunTab() {
  const r = RD.d; const body = $('rd-body'); if (!body) return;
  if (RD.tab === 'sum') { body.innerHTML = runSummary(r); return; }
  body.innerHTML = '<div class="faint">读取中…</div>';
  try {
    if (RD.tab === 'log') {
      const L = await api('GET', nodeApi(RD.nid, `runs/${r.run_id}/logs?lines=300`));
      const hl = (t) => esc(t).replace(/^(.*\b(ERROR|Traceback|Error)\b.*)$/gm, '<span class="e">$1</span>').replace(/^(.*\bWARN(ING)?\b.*)$/gm, '<span class="w">$1</span>');
      body.innerHTML = `<div class="sec"><h4>${ic('file', 'xs')}experiment.log<span class="faint" style="margin-left:auto">最后 300 行</span><button class="btn sm ghost" data-act="rtab" data-t="log">${ic('refresh', 'xs')}刷新</button></h4>
        ${L.exists ? `<div class="code" style="max-height:52vh;overflow:auto">${hl(L.text || '（空）')}</div>` : '<div class="empty">还没有日志，实验开始运行后才会产生</div>'}</div>
        ${L.stderr_text ? `<div class="sec"><h4>runner.err</h4><div class="code"><span class="e">${esc(L.stderr_text)}</span></div></div>` : ''}`;
      const box = qs('.code', body); if (box) box.scrollTop = box.scrollHeight;
    } else if (RD.tab === 'cfg') {
      body.innerHTML = `<div class="sec"><h4>配置快照（提交时冻结）</h4>${codeBox(r.config_snapshot || '')}</div>
        <div class="sec"><h4>来源</h4><div class="kv"><span>源码</span><span class="mono">${esc(r.source_directory || '—')}</span><span>Git</span><span class="mono">${esc(r.git_commit || '—')}</span><span>Python</span><span class="mono">${esc(r.python_executable || '—')}</span><span>运行目录</span><span class="mono">${esc(r.run_dir || '—')}</span>${r.prev_run_id ? `<span>重试自</span><span class="mono">${esc(r.prev_run_id)}</span>` : ''}</div></div>`;
    } else if (RD.tab === 'res') {
      const R = await api('GET', nodeApi(RD.nid, `runs/${r.run_id}/results`));
      const ev = R.evaluation_results || {};
      const flat = []; Object.entries(ev).forEach(([k, v]) => { if (v && typeof v === 'object') Object.entries(v).forEach(([kk, vv]) => flat.push([`${k} · ${kk}`, vv])); else flat.push([k, v]); });
      let clean = '';
      if (TERMINAL.includes(r.status) && r.can_manage) { try { const C = await api('GET', nodeApi(RD.nid, `runs/${r.run_id}/storage`)); clean = `<div class="sec"><h4>磁盘占用</h4><div class="callout">${ic('broom')}<div style="flex:1">断点和产物共 <b>${fmtBytes(C.bytes)}</b>${(C.entries || []).map((x) => `<div class="faint" style="font-size:12px">${esc(x.path)} · ${fmtBytes(x.bytes)} · ${x.files} 个文件</div>`).join('')}</div>${C.eligible ? `<button class="btn sm" data-act="rclean" data-b="${C.bytes}">清理</button>` : ''}</div></div>`; } catch (e) { /* ignore */ } }
      body.innerHTML = `<div class="sec"><h4>评估指标</h4>${flat.length ? `<div class="kv">${flat.map(([k, v]) => `<span>${esc(k)}</span><span class="num" style="font-weight:600">${esc(typeof v === 'number' ? fmtNum(v) : JSON.stringify(v))}</span>`).join('')}</div>` : '<div class="faint">还没有评估结果</div>'}</div>
        <div class="sec"><h4>文件</h4>${(R.files || []).length ? `<div class="kv">${R.files.map((x) => `<span class="mono">${esc(x.path)}</span><span class="faint">${fmtBytes(x.size)}</span>`).join('')}</div>` : '<div class="faint">没有产物文件</div>'}</div>${clean}`;
    }
  } catch (e) { body.innerHTML = `<div class="callout bad">${ic('alert')}<span>${esc(e.message)}</span></div>`; }
}
function runSummary(r) {
  const ck = r.checkpoint && r.checkpoint.latest; const pct = r.total_samples ? Math.min(100, Math.round((r.progress || 0) / r.total_samples * 100)) : null;
  const isQ = QUEUED.includes(r.status);
  const stalledNow = (() => { const nn = S.overview && S.overview.nodes.find((x) => x.node_id === RD.nid); return !!(nn && nn.resources && parseIds(r.allocated_gpu_ids).some((i) => ((nn.resources.gpus || []).find((g) => g.index === i) || {}).stalled)); })();
  const e = r.status === 'RUNNING' && !stalledNow ? eta(r) : null;
  const qrow = isQ ? ((S.queue && S.queue.runs) || []).find((x) => x.node_id === RD.nid && x.run_id === r.run_id && !x.lease_id) : null;
  const qrows = qrow ? ((S.queue.runs || []).filter((x) => x.node_id === RD.nid)) : [];
  const n = S.overview && S.overview.nodes.find((x) => x.node_id === RD.nid); const f = n ? nodeFacts(n) : null;
  const steps = [{ s: '提交', d: fmtTime(r.submitted_at), st: 'done' }];
  if (isQ) {
    const w = qrow ? waitInfo(qrow, qrows, f) : { icon: 'hour', t: r.wait_reason || '等待调度' };
    steps.push({ s: qrow ? `排队 · 第 ${qrow.queue_position} 位` : '排队', d: `已等 ${since(r.submitted_at)}${r.priority ? ` · 优先级 ${r.priority}` : ''}`, st: 'now', w: `${ic(w.icon, 's')}<span>${esc(w.t)}</span>` });
    steps.push({ s: '运行', d: '', st: 'future' }, { s: '完成', d: '', st: 'future' });
  } else {
    if (r.started_at) steps.push({ s: '排队', d: dur(tms(r.started_at) - tms(r.submitted_at)), st: 'done' });
    if (r.status === 'RUNNING' || r.status === 'PAUSING') steps.push({ s: r.status === 'PAUSING' ? '暂停中 · 等下一个断点' : '运行中', d: `${fmtTime(r.started_at)} 起 · 已 ${since(r.started_at)}`, st: 'now' });
    else if (r.started_at) steps.push({ s: '运行', d: `${fmtTime(r.started_at)} → ${fmtTime(r.finished_at)} · ${dur(tms(r.finished_at) - tms(r.started_at))}`, st: 'done' });
    steps.push({ s: '最近断点', d: ck ? `${fmtTime(ck.saved_at)} · 进度 ${fmtNum(ck.progress)}${r.checkpoint.progress_since_checkpoint ? ` · 之后又跑了 ${fmtNum(r.checkpoint.progress_since_checkpoint)}` : ''}` : '还没有断点；暂停、取消或节点重启后只能从头开始', st: ck ? 'done' : 'future' });
    if (r.status === 'RUNNING') steps.push({ s: '预计完成', d: e ? `${fmtTime(Date.now() + e)} · 还要 ${dur(e)}` : '—', st: 'future' });
    else if (r.status === 'COMPLETED') steps.push({ s: '完成', d: fmtTime(r.finished_at), st: 'done' });
    else if (r.status === 'FAILED') steps.push({ s: '失败', d: fmtTime(r.finished_at), st: 'bad', w: `${ic('alert', 's', 'color:var(--bad)')}<span class="mono" style="white-space:pre-wrap">${esc((r.error_message || '').slice(0, 400))}</span>` });
    else if (r.status === 'CANCELLED') steps.push({ s: '已取消', d: fmtTime(r.finished_at), st: 'done' });
    else if (['PAUSED', 'RECOVERABLE'].includes(r.status)) steps.push({ s: r.status === 'PAUSED' ? '已暂停' : '中断，可从断点恢复', d: r.checkpoint.can_resume ? '可以继续' : (r.checkpoint.resume_blocked_reason || ''), st: 'now', w: r.yield_target ? `${ic('zap', 's')}<span>让位给 ${esc(r.yield_target)}，它结束后自动续跑</span>` : '' });
  }
  const ids = parseIds(r.allocated_gpu_ids); const res = parseObj(r.resources);
  const mini = n && f && f.gpus.length ? `<div class="sec"><h4>${esc(RD.nid)} 上的位置</h4><div class="mini">${f.gpus.map((g) => { const mine = ids.includes(g.index) || (qrow && (qrow.reserved_gpu_ids || []).includes(g.index)); const resv = qrow && (qrow.reserved_gpu_ids || []).includes(g.index); const oc = g.activeRun ? col(g.activeRun.owner_name) : null; return `<i class="${mine ? (resv ? 'rv' : 'me') : oc ? 'o' : ''}" style="${!mine && oc ? `--c:${oc}` : ''}" title="#${g.index}"></i>`; }).join('')}</div></div>` : '';
  return `${r.status === 'RUNNING' && n && f && ids.some((i) => (f.gpus.find((g) => g.index === i) || {}).stalled) ? `<div class="callout bad">${ic('zap')}<span>这个实验占着卡但算力持续为 0，可能卡住了。看看日志末尾。</span></div>` : ''}
    <div class="sec"><h4>经过</h4><ul class="tl">${steps.map((s) => `<li class="${s.st}"><i class="dt"></i><div class="s">${s.s}</div>${s.d ? `<div class="d num">${s.d}</div>` : ''}${s.w ? `<div class="w2">${s.w}</div>` : ''}</li>`).join('')}</ul></div>
    ${pct != null ? `<div class="sec"><h4>进度</h4><div class="pbar" style="height:9px"><div style="width:${pct}%"></div></div><div style="display:flex;justify-content:space-between;font-size:12.5px;margin-top:7px" class="num"><span><b>${fmtNum(r.progress || 0)}</b> / ${fmtNum(r.total_samples)} ${r.progress_unit === 'trials' ? 'trials' : '样本'}</span><span class="faint">${pct}%${e ? ` · 剩约 ${dur(e)}` : ''}</span></div></div>` : ''}
    ${mini}
    <div class="sec"><h4>资源</h4><div class="kv"><span>卡</span><span>${ids.length ? ids.map((i) => '#' + i).join(' ') : (res.gpu_count || 0) + ' 张'}${res.gpu_model ? ' · ' + esc(res.gpu_model) : ''}</span><span>CPU / 内存</span><span>${res.cpu_cores || '—'} 核 · ${res.ram_gb || '—'} G</span><span>环境</span><span class="mono">${esc(r.environment || 'default')}</span><span>优先级</span><span>${r.priority ?? 0}${r.priority_run ? ' · 优先让位中' : ''}</span></div></div>`;
}
function runActions(r) {
  const A = (r.management && r.management.actions) || {}; const can = r.can_manage; const b = [];
  if (!can && !isAdmin()) return `<span class="faint" style="font-size:12.5px">只有 ${esc(r.owner_name)} 和管理员能操作这个实验</span>`;
  const isQ = QUEUED.includes(r.status);
  if (isQ && isAdmin()) { b.push(`<button class="btn" data-act="rprio">${ic('up')}调整顺位</button>`); if (r.run_kind !== 'tune') b.push(`<button class="btn" data-act="rexp">${ic('zap')}优先让位</button>`); }
  if (A.pause && A.pause.enabled) b.push(`<button class="btn" data-act="rpause">${ic('pause')}暂停</button>`);
  if (A.resume && (A.resume.enabled || ['PAUSED', 'RECOVERABLE'].includes(r.status))) b.push(`<button class="btn pri" data-act="rresume" ${A.resume.enabled ? '' : `disabled title="${esc(A.resume.reason || '')}"`}>${ic('play')}继续</button>`);
  if (TERMINAL.includes(r.status)) b.push(`<button class="btn" data-act="rretry">${ic('rotate')}重新提交</button>`);
  if (A.cancel && A.cancel.enabled) b.push(`<button class="btn dz" data-act="rcancel" style="margin-left:auto">${ic('x')}${isQ ? '取消排队' : '取消'}</button>`);
  return b.join('') || '<span class="faint" style="font-size:12.5px">没有可执行的操作</span>';
}
async function afterAction(msg) { toast(msg); try { RD.d = await api('GET', nodeApi(RD.nid, `runs/${RD.rid}`)); drawRun(); } catch (e) { /* ignore */ } if (PAGES[S.route].poll) PAGES[S.route].poll(); }
const runAct = (a, body = {}) => api('POST', nodeApi(RD.nid, `runs/${RD.rid}/actions/${a}`), body);

ACT.rpause = async () => {
  const r = RD.d; const ck = r.checkpoint.latest;
  const ok = await confirmBox({ title: '暂停这个实验？', sub: '实验会在下一次保存断点时停下并释放卡，之后可以继续',
    body: ck ? `<div class="callout ok">${ic('check')}<span>最近断点 ${agoTxt(ck.saved_at)}（进度 ${fmtNum(ck.progress)}），继续时从下一个断点接着跑。</span></div>` : `<div class="callout bad">${ic('alert')}<span>这个实验还没有保存过断点。如果它的代码从不调用 <code>ctx.checkpoint()</code>，暂停请求不会生效，卡也不会释放。</span></div>`, ok: '暂停', okIcon: 'pause' });
  if (!ok) return; try { await runAct('pause'); afterAction('已请求暂停，等实验保存断点'); } catch (e) { fail(e); }
};
ACT.rresume = async () => { try { await runAct('resume'); afterAction('已重新排队，会从断点继续'); } catch (e) { fail(e); } };
ACT.rretry = async () => { try { const n = await runAct('retry'); toast(`已重新提交为 ${n.run_id}`); openRun(RD.nid, n.run_id); if (PAGES[S.route].poll) PAGES[S.route].poll(); } catch (e) { fail(e); } };
ACT.rcancel = async () => {
  const r = RD.d; const ck = r.checkpoint.latest; const running = r.status === 'RUNNING';
  const ok = await confirmBox({ title: `取消 ${esc(r.run_id)}？`, sub: esc(r.description || ''),
    body: running ? (ck ? `<div class="callout warn">${ic('alert')}<span>取消后不能继续。断点文件会保留，需要的话可以重新提交。</span></div>` : `<div class="callout bad">${ic('alert')}<span>没有断点，已经跑了 ${since(r.started_at)}，取消后这些进度全部作废。</span></div>`) : `<div class="faint">从队列里移除，不影响其他任务。</div>`,
    ok: running ? '取消实验' : '取消排队', danger: true });
  if (!ok) return; try { await runAct('cancel', { confirmRunId: r.run_id }); afterAction('已取消'); } catch (e) { fail(e); }
};
ACT.rclean = async (el) => {
  const r = RD.d;
  if (!await confirmBox({ title: '清理断点和产物？', body: `<div class="callout warn">${ic('alert')}<span>会永久删除 checkpoints 和 artifacts 里的内容（约 ${fmtBytes(+el.dataset.b)}）。日志、评估结果、配置和元数据保留。</span></div>`, ok: '清理', danger: true })) return;
  try { await runAct('clean', { confirmRunId: r.run_id }); afterAction('已清理'); } catch (e) { fail(e); }
};

/* ---- 调整顺位：先看新顺序，再确认；只改 priority，不动在跑实验 ---- */
ACT.rprio = () => {
  const r = RD.d; const rows = ((S.queue && S.queue.runs) || []).filter((x) => x.node_id === RD.nid).sort((a, b) => a.queue_position - b.queue_position);
  let p = r.priority || 0;
  const order = (pp) => [...rows].map((x) => ({ ...x, priority: x.run_id === r.run_id && !x.lease_id ? pp : x.priority }))
    .sort((a, b) => (b.priority_run ? 1 : 0) - (a.priority_run ? 1 : 0) || a.priority - b.priority || a.queue_order - b.queue_order);
  const minP = Math.min(...rows.map((x) => x.priority || 0)); const maxP = Math.max(...rows.map((x) => x.priority || 0));
  const m = openModal({ title: '调整顺位', sub: `${esc(r.owner_name)} · ${esc(r.run_id)} · ${esc(r.description || '')}`, wide: false,
    body: `<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap"><span class="step"><button id="pp-dn">−</button><span class="num" id="pp-v" style="min-width:44px"></span><button id="pp-up">+</button></span>
      <span class="seg"><button data-p="${minP - 1}">排到最前</button><button data-p="0">默认</button><button data-p="${maxP + 1}">排到最后</button></span><span class="faint" style="font-size:12px">数字越小越先派发</span></div>
      <div class="sec"><h4>调整后的顺序</h4><div class="olist" id="pp-list"></div></div><div id="pp-conseq"></div>
      <div class="callout">${ic('shield')}<span>只改变排队顺序，<b>不会暂停任何在跑的实验</b>。要立刻腾卡请用「优先让位」。</span></div>`,
    foot: `<button class="btn" data-x="modal">取消</button><button class="btn pri" id="pp-ok">${ic('check')}确认调整</button>` });
  const draw = () => {
    $('pp-v').textContent = p; const o = order(p); const before = rows.findIndex((x) => x.run_id === r.run_id && !x.lease_id) + 1; const after = o.findIndex((x) => x.run_id === r.run_id && !x.lease_id) + 1;
    $('pp-list').innerHTML = o.map((x, i) => `<div class="oi ${x.run_id === r.run_id && !x.lease_id ? 'me' : ''}"><span class="num faint" style="font-weight:700">${i + 1}</span>${avatar(x.owner_name, 'sm')}<span class="d"><b style="color:var(--text)">${esc(x.owner_name)}</b> · ${esc(x.description || x.run_id)}</span><span class="faint num">${x.requested_gpu_count || 0} 张 · P${x.priority}</span></div>`).join('');
    const head = o[0]; const oldHead = rows[0]; let cq = '';
    if (after !== before) {
      cq = `<div class="callout ${after < before ? 'ok' : ''}">${ic(after < before ? 'up' : 'chevd')}<span>从第 ${before} 位${after < before ? '提到' : '降到'}第 ${after} 位。`;
      if (oldHead && head && oldHead.run_id !== head.run_id && (oldHead.reserved_gpu_ids || []).length) cq += `原队首 ${esc(oldHead.owner_name)} 留住的 ${oldHead.reserved_gpu_ids.map((i) => '#' + i).join(' ')} 会转给新的前排任务。`;
      cq += '</span></div>';
    }
    $('pp-conseq').innerHTML = cq; qs('#pp-ok', m).disabled = p === (r.priority || 0);
  };
  $('pp-dn').onclick = () => { p = Math.max(-100, p - 1); draw(); }; $('pp-up').onclick = () => { p = Math.min(100, p + 1); draw(); };
  qsa('[data-p]', m).forEach((b) => b.onclick = () => { p = Math.max(-100, Math.min(100, +b.dataset.p)); draw(); });
  qs('#pp-ok', m).onclick = async () => { try { await runAct('priority', { priority: p }); closeModal(); if (S.route === 'cluster') await PAGES.cluster.load(); afterAction(`优先级已设为 ${p}，下一轮调度生效`); } catch (e) { fail(e); } };
  draw();
};

/* ---- 优先让位：GET priority-plan → 列出要暂停的实验和断点情况 → POST expedite ---- */
ACT.rexp = async () => {
  const r = RD.d; let plan, err = null;
  try { plan = await api('GET', nodeApi(RD.nid, `runs/${r.run_id}/priority-plan`)); } catch (e) { err = e; }
  const n = S.overview && S.overview.nodes.find((x) => x.node_id === RD.nid); const f = n ? nodeFacts(n) : null;
  if (err) {
    openModal({ title: '现在不能优先让位', sub: `${esc(r.owner_name)} · ${esc(r.run_id)}`, body: `<div class="callout bad">${ic('ban')}<span>${esc(expediteErr(err.message))}</span></div>
      <div class="faint" style="font-size:12.5px">没有开启断点的实验永远不会被让位挤掉；它们占着的卡只能等实验自己结束。</div>`, foot: '<button class="btn" data-x="modal">知道了</button>' });
    return;
  }
  const details = await Promise.all(plan.pause.map((p) => api('GET', nodeApi(RD.nid, `runs/${p.run_id}`)).catch(() => null)));
  const live = await api('GET', nodeApi(RD.nid, 'runs?status=RUNNING&page_size=100')).catch(() => ({ runs: [] }));
  const keep = live.runs.filter((x) => !plan.affected.includes(x.run_id));
  const pauseHtml = plan.pause.length ? plan.pause.map((p, i) => { const d = details[i] || {}; const ck = d.checkpoint && d.checkpoint.latest; const lost = d.checkpoint ? d.checkpoint.progress_since_checkpoint : null;
      return `<div class="ci">${avatar(d.owner_name || '?', 'sm')}<span><b>${esc(d.owner_name || '')}</b> · ${esc(p.run_id)} <span class="faint">${esc(d.description || '')}</span><br><span class="faint" style="font-size:12px">${parseIds(d.allocated_gpu_ids).map((x) => '#' + x).join(' ')} · ${ck ? `最近断点 ${agoTxt(ck.saved_at)}${lost ? `，会回退约 ${fmtNum(lost)} 样本` : ''}` : '断点即将生成'}</span></span><span class="tag warn">暂停</span></div>`; }).join('')
    : `<div class="ci ok">${ic('check', '', 'color:var(--ok)')}<span>直接用空闲卡，不需要暂停任何实验</span><span></span></div>`;
  const keepHtml = keep.length ? `<div class="sec"><h4>不受影响</h4><div class="conseq">${keep.map((x) => { const ck = parseObj(x.checkpoint_meta); return `<div class="ci">${avatar(x.owner_name, 'sm')}<span><b>${esc(x.owner_name)}</b> · ${esc(x.run_id)} <span class="faint">${esc(x.description || '')}</span></span><span class="faint" style="font-size:12px">${ckptEnabled(x) === false ? '没开断点，不会动它' : '继续运行'}</span></div>`; }).join('')}</div></div>` : '';
  const m = openModal({ title: '优先让位', sub: `让 ${esc(r.owner_name)} 的 ${esc(r.run_id)} 尽快拿到 ${plan.gpu_ids.length} 张卡`, wide: true,
    body: `${f ? `<div class="sec"><h4>要用的卡</h4><div class="mini">${f.gpus.map((g) => { const take = plan.gpu_ids.includes(g.index); const oc = g.activeRun ? col(g.activeRun.owner_name) : null; return `<i class="${take ? (g.activeRun ? 'tk' : 'me') : oc ? 'o' : ''}" style="${take && !g.activeRun ? `--c:${col(r.owner_name)}` : oc ? `--c:${oc}` : ''}" title="#${g.index}"></i>`; }).join('')}</div><div class="faint num" style="font-size:12px;margin-top:6px">${plan.gpu_ids.map((i) => '#' + i).join(' ')}</div></div>` : ''}
      <div class="sec"><h4>会暂停</h4><div class="conseq">${pauseHtml}</div></div>${keepHtml}
      <div class="callout">${ic('shield')}<span>被暂停的实验会先保存断点再释放卡，等这个任务结束后按原顺位自动续跑。没开断点的实验不在让位范围内。</span></div>
      <div class="faint" style="font-size:12px">确认后 3 分钟内卡还没腾出来，这次让位会自动撤销，任务回到原来的顺位。</div>`,
    foot: `<button class="btn" data-x="modal">取消</button><button class="btn pri" id="ex-ok">${ic('zap')}确认让位</button>` });
  qs('#ex-ok', m).onclick = async () => {
    try { await runAct('expedite', { confirmation: plan }); closeModal(); if (S.route === 'cluster') await PAGES.cluster.load(true); afterAction(plan.pause.length ? `已请求 ${plan.pause.length} 个实验保存断点并让位` : '已安排，下一轮调度启动'); }
    catch (e) { if ((e.message || '').includes('changed')) { closeModal(); toast('卡的占用刚刚变了，已重新生成方案'); ACT.rexp(); } else fail(e); }
  };
};
function expediteErr(m) {
  if (m.includes('already active')) return '这台节点已经有一个优先让位在进行，等它完成再发起。';
  if (m.includes('must accept work')) return '节点调度已停止，先开启调度。';
  if (m.includes('cannot be safely released')) return '要用的卡被没有断点的实验占着，不能安全释放。';
  if (m.includes('external processes')) return '需要的卡被平台外进程占着，平台无法让它们让位：' + m.split(':').slice(1).join(':');
  if (m.includes('queued GPU')) return '只有排队中的普通实验能发起优先让位。';
  return m;
}
