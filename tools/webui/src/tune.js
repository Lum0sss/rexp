/* =====================================================================
 * 参数搜索 page + Tune Studio drawer
 * data: GET /hub/tune, GET /hub/nodes/{n}/tune/{rid}[/trials|/charts|/trial/{id}], POST tune/{rid}/policy
 * ===================================================================== */
const TUNEF = { scope: 'all' };
const TCOL = { TERMINATED: 'var(--ok)', RUNNING: 'var(--accent)', PENDING: 'var(--line-dash)', PAUSED: '#94a3b8', ERROR: 'var(--bad)', CANCELLED: '#cbd5e1' };
const TLABEL = { TERMINATED: '完成', RUNNING: '运行', PENDING: '等待', PAUSED: '暂停', ERROR: '失败', CANCELLED: '取消' };

PAGES.tune = {
  data: null, sparks: {},
  async render() {
    if (!$('tune-grid')) $('main').innerHTML = `<div class="page-h"><h1>参数搜索</h1><span class="sub" id="tune-sub"></span><div class="r">
      <div class="seg" id="tune-scope">${[['all', '全实验室'], ...(isAdmin() ? [] : [['mine', '我的']])].map(([k, t]) => `<button data-act="tscope" data-v="${k}" class="${TUNEF.scope === k ? 'on' : ''}">${t}</button>`).join('')}</div></div></div>
      <div class="tgrid" id="tune-grid"><div class="panel empty">读取中…</div></div>`;
    await this.load(); this.draw(); this.loadSparks();
  },
  async load() { this.data = await api('GET', '/api/v1/hub/tune' + (TUNEF.scope === 'mine' ? '?mine=1' : '')); learn(this.data.searches.map((s) => s.owner_name)); S.lastSync = Date.now(); },
  async poll() { await this.load(); this.draw(); },
  async loadSparks() {
    for (const s of (this.data.searches || [])) {
      if (!s.search) continue; const metric = Object.keys(s.search.metrics || {})[0]; if (!metric) continue;
      try { const c = await api('GET', nodeApi(s.node_id, `tune/${s.run_id}/charts?metric=${encodeURIComponent(metric)}`)); this.sparks[s.node_id + '/' + s.run_id] = { metric, a: c.analytics, dir: s.search.metrics[metric] }; } catch (e) { /* ignore */ }
    }
    this.draw();
  },
  draw() {
    if (S.route !== 'tune' || !this.data) return;
    const L = this.data.searches || [];
    $('tune-sub').textContent = `${L.length} 个搜索${Object.keys(this.data.errors || {}).length ? ' · 部分节点不可达' : ''}`;
    $('tune-grid').innerHTML = L.map((s) => tuneCard(s, this.sparks[s.node_id + '/' + s.run_id])).join('') || `<div class="panel empty">${ic('spark')}<div>还没有参数搜索。用 <span class="mono">tune:</span> 配置提交实验即可</div></div>`;
  },
};
ACT.tscope = (el) => { TUNEF.scope = el.dataset.v; qsa('#tune-scope button').forEach((b) => b.classList.toggle('on', b === el)); PAGES.tune.render(); };

function stackBar(counts, total) {
  const keys = ['TERMINATED', 'RUNNING', 'PAUSED', 'ERROR', 'CANCELLED', 'PENDING'];
  const done = keys.reduce((a, k) => a + (counts[k] || 0), 0); const T = Math.max(total || 0, done, 1);
  return `<div class="stack">${keys.map((k) => counts[k] ? `<i style="width:${counts[k] / T * 100}%;background:${TCOL[k]}" title="${TLABEL[k]} ${counts[k]}"></i>` : '').join('')}</div>
    <div style="display:flex;gap:12px;flex-wrap:wrap;font-size:11.5px;color:var(--text-3);margin-top:6px">${keys.filter((k) => counts[k]).map((k) => `<span style="display:inline-flex;align-items:center;gap:4px"><i style="width:8px;height:8px;border-radius:2px;background:${TCOL[k]}"></i>${TLABEL[k]} <b class="num" style="color:var(--text)">${counts[k]}</b></span>`).join('')}<span style="margin-left:auto" class="num">共 ${total ?? '∞'}</span></div>`;
}
function sparkSvg(a, dir) {
  const pts = (a && a.optimization) || []; if (pts.length < 2) return '<div class="faint" style="font-size:12px;height:46px;display:grid;place-items:center">还没有完成的 trial</div>';
  const W = 320, H = 46, xs = pts.map((p) => p.x), ys = pts.map((p) => p.y); const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const sx = (x) => 4 + (x - x0) / ((x1 - x0) || 1) * (W - 8), sy = (y) => H - 4 - (y - y0) / ((y1 - y0) || 1) * (H - 8);
  return `<svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${pts.map((p) => `<circle cx="${sx(p.x)}" cy="${sy(p.y)}" r="1.8" fill="var(--text-3)" opacity=".5"/>`).join('')}<path d="${pts.map((p, i) => `${i ? 'L' : 'M'}${sx(p.x)},${sy(p.best)}`).join('')}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linejoin="round"/></svg>`;
}
function tuneCard(s, sp) {
  const c = col(s.owner_name); const cfg = s.search || {}; const metric = sp && sp.metric; const best = sp && sp.a && sp.a.best;
  const label = (k) => (cfg.metric_labels && cfg.metric_labels[k]) || k;
  return `<article class="panel tcard" data-act="tune" data-n="${esc(s.node_id)}" data-r="${esc(s.run_id)}">
    <div class="hd">${avatar(s.owner_name, 'sm')}<span style="font-size:12.5px;color:var(--text-2)"><b style="color:${c}">${esc(s.owner_name)}</b> · ${esc(s.node_id)} · <span class="mono">${esc(s.run_id)}</span></span><span style="margin-left:auto">${stHtml(s.status)}</span></div>
    <div><h3>${esc(s.description || s.project || s.run_id)}</h3><div class="faint" style="font-size:12px;margin-top:2px">${esc(s.project || '')}${s.version ? '/' + esc(s.version) : ''} · ${esc(cfg.search_algorithm || '—')} · ${esc(cfg.scheduler || '—')} · 并发 ${cfg.max_concurrent_trials ?? '—'} × ${cfg.gpus_per_trial ?? 1} 卡</div></div>
    ${s.search ? stackBar(s.counts || {}, s.total_trials) : `<div class="callout warn">${ic('alert')}<span>${esc(s.error_message || '搜索快照暂时读不到')}</span></div>`}
    <div class="tstats">
      <div class="tstat"><div class="k">${metric ? `最佳 ${esc(label(metric))}` : '最佳'}</div><div class="v num">${best && best.metrics ? fmtNum(best.metrics[metric]) : '—'}</div></div>
      <div class="tstat"><div class="k">占用的卡</div><div class="v num">${parseIds(s.allocated_gpu_ids).map((i) => '#' + i).join(' ') || '—'}</div></div>
      <div class="tstat"><div class="k">等待中的 trial</div><div class="v num">${s.waiting_trials ?? 0}</div></div>
    </div>
    ${sparkSvg(sp && sp.a, sp && sp.dir)}
    ${s.search ? `<div style="display:flex;align-items:center;gap:8px;font-size:12.5px"><button class="sw ${cfg.yield_to_normal ? 'on' : ''}" ${s.can_manage && s.status === 'RUNNING' ? `data-act="tyield" data-n="${esc(s.node_id)}" data-r="${esc(s.run_id)}" data-v="${cfg.yield_to_normal ? 1 : 0}"` : 'disabled'}><span class="tg"></span>给普通实验让路</button><span class="faint" style="font-size:11.5px">${cfg.yield_to_normal ? 'trial 排在普通实验后面' : 'trial 与普通实验同等排队'}</span></div>` : ''}
  </article>`;
}
ACT.tyield = async (el, e) => {
  e.stopPropagation(); const v = el.dataset.v !== '1';
  try { await api('POST', nodeApi(el.dataset.n, `tune/${el.dataset.r}/policy`), { yield_to_normal: v }); toast(v ? '新 trial 会排在普通实验后面' : '新 trial 与普通实验同等排队', { action: async () => { await api('POST', nodeApi(el.dataset.n, `tune/${el.dataset.r}/policy`), { yield_to_normal: !v }); PAGES.tune.poll(); } }); PAGES.tune.poll(); if (TS.rid) openTune(TS.nid, TS.rid, true); } catch (err) { fail(err); }
};

/* ------------------------- Tune Studio ------------------------- */
const TS = { nid: null, rid: null, sum: null, metric: null, charts: null, active: null, list: null, status: 'all', sort: 'default', query: '', page: 1 };
ACT.tune = (el, e) => { if (e.target.closest('[data-act="tyield"]')) return; openTune(el.dataset.n, el.dataset.r); };
async function openTune(nid, rid, keep = false) {
  if (!keep) Object.assign(TS, { nid, rid, sum: null, metric: null, charts: null, status: 'all', sort: 'default', query: '', page: 1 });
  const d = keep ? $('drawer') : openDrawer(`<div class="dh"><div class="who">${esc(nid)} · ${esc(rid)}</div><h3>读取中…</h3><button class="icon-btn close" data-x="drawer">${ic('x')}</button></div>`, { wide: true });
  d._key = 'tune:' + nid + '/' + rid;
  try { TS.sum = await api('GET', nodeApi(nid, `tune/${rid}`)); } catch (e) { fail(e); return; }
  learn([TS.sum.owner_name]);
  const metrics = Object.keys((TS.sum.search && TS.sum.search.metrics) || {}); TS.metric = TS.metric || metrics[0];
  await Promise.all([loadCharts(), loadTrials()]); drawTune();
}
async function loadCharts() { if (!TS.metric) return; TS.charts = await api('GET', nodeApi(TS.nid, `tune/${TS.rid}/charts?metric=${encodeURIComponent(TS.metric)}`)).catch(() => null); }
async function loadTrials() {
  const p = new URLSearchParams({ page: TS.page, page_size: 25, sort: TS.sort, status: TS.status, active: '0' }); if (TS.query) p.set('query', TS.query);
  const [a, l] = await Promise.all([api('GET', nodeApi(TS.nid, `tune/${TS.rid}/trials?active=1&page=1&page_size=50`)), api('GET', nodeApi(TS.nid, `tune/${TS.rid}/trials?${p}`))]);
  TS.active = a; TS.list = l;
}
function drawTune() {
  const s = TS.sum; const cfg = s.search || {}; const c = col(s.owner_name); const metrics = Object.keys(cfg.metrics || {}); const label = (k) => (cfg.metric_labels && cfg.metric_labels[k]) || k;
  const A = TS.charts && TS.charts.analytics; const best = A && A.best;
  const d = $('drawer');
  d.innerHTML = `<div class="dh" style="--c:${c}"><div class="who">${avatar(s.owner_name, 'sm')}<b style="color:var(--text)">${esc(s.owner_name)}</b> · ${esc(TS.nid)} · <span class="mono">${esc(s.run_id)}</span> · ${stHtml(s.status)}</div>
      <h3>${esc(s.description || s.run_id)}</h3><div class="faint" style="font-size:12.5px">${esc(cfg.search_algorithm || '')} · ${esc(cfg.scheduler || '')} · 并发 ${cfg.max_concurrent_trials ?? '—'} · 每个 trial ${cfg.gpus_per_trial ?? 1} 卡 · 优先级 ${s.trial_priority ?? 0}</div>
      <button class="icon-btn close" data-x="drawer">${ic('x')}</button></div>
    <div class="db">
      <div style="display:grid;grid-template-columns:1.2fr 1fr;gap:16px;align-items:start" class="ts-top">
        <div>${stackBar(s.counts || {}, s.total_trials)}</div>
        <div style="display:flex;gap:8px;align-items:center;justify-content:flex-end;flex-wrap:wrap">${metrics.length > 1 ? `<span class="seg">${metrics.map((m) => `<button data-act="tmetric" data-m="${esc(m)}" class="${TS.metric === m ? 'on' : ''}">${esc(label(m))} ${cfg.metrics[m] === 'max' ? '↑' : '↓'}</button>`).join('')}</span>` : ''}
          ${s.can_manage && s.status === 'RUNNING' ? `<button class="sw ${cfg.yield_to_normal ? 'on' : ''}" data-act="tyield" data-n="${esc(TS.nid)}" data-r="${esc(s.run_id)}" data-v="${cfg.yield_to_normal ? 1 : 0}"><span class="tg"></span>给普通实验让路</button>` : ''}</div>
      </div>
      ${best ? `<div class="callout ok">${ic('target')}<div style="flex:1"><b>当前最佳 ${esc(best.display_name || best.trial_id)}</b> · ${esc(label(TS.metric))} <b class="num">${fmtNum(best.metrics[TS.metric])}</b><div class="faint" style="font-size:12px">${esc(best.description || '')}</div></div><button class="btn sm" data-act="trial" data-t="${esc(best.trial_id)}">详情</button></div>` : ''}
      <div class="charts3">
        <div class="chartbox"><h5>${ic('spark', 'xs')}优化过程 · ${esc(label(TS.metric))}<span class="faint" style="margin-left:auto;font-weight:400">${A ? A.successful : 0} 个完成</span></h5>${optChart(A, cfg.metrics[TS.metric])}</div>
        <div class="chartbox"><h5>分布</h5>${histChart(A)}</div>
        <div class="chartbox"><h5>Pareto 前沿${metrics.length > 1 ? ` · ${esc(label(metrics[0]))} × ${esc(label(metrics[1]))}` : ''}</h5>${paretoChart(TS.charts, metrics, cfg, s.pareto_trial_ids || [])}</div>
      </div>
      ${(TS.active.trials || []).length ? `<div class="sec"><h4>正在跑</h4><div class="panel" style="box-shadow:none">${TS.active.trials.map(trialRow).join('')}</div></div>` : ''}
      <div class="sec"><h4>${(TS.active.trials || []).length ? '其余 trial' : '全部 trial'}<span class="faint" style="margin-left:auto">${TS.list.total} 个</span></h4>
        <div class="panel" style="box-shadow:none"><div class="toolbar" style="padding:10px 12px">
          <span class="seg">${[['all', '全部'], ['TERMINATED', '完成'], ['PENDING', '等待'], ['ERROR', '失败'], ['pareto', 'Pareto']].map(([k, t]) => `<button data-act="tstatus" data-v="${k}" class="${TS.status === k ? 'on' : ''}">${t}</button>`).join('')}</span>
          <select class="input select" id="ts-sort" style="width:150px"><option value="default">目标最优</option><option value="time:newest">最新提交</option><option value="time:oldest">最早提交</option>${metrics.map((m) => `<option value="metric:${esc(m)}">按 ${esc(label(m))}</option>`).join('')}</select>
          <label class="search">${ic('search', 's')}<input class="input" id="ts-q" placeholder="搜参数描述" value="${esc(TS.query)}"></label></div>
          <div class="list">${(TS.list.trials || []).map(trialRow).join('') || '<div class="empty">没有符合条件的 trial</div>'}</div>
          ${TS.list.total > TS.list.page_size ? `<div class="toolbar" style="border-top:1px solid var(--line);border-bottom:0;justify-content:flex-end"><button class="btn sm" data-act="tpage" data-d="-1" ${TS.page <= 1 ? 'disabled' : ''}>上一页</button><span class="faint num" style="font-size:12px">${TS.page} / ${Math.ceil(TS.list.total / TS.list.page_size)}</span><button class="btn sm" data-act="tpage" data-d="1" ${TS.page * TS.list.page_size >= TS.list.total ? 'disabled' : ''}>下一页</button></div>` : ''}
        </div></div>
    </div>`;
  const sel = $('ts-sort'); sel.value = TS.sort; sel.onchange = async () => { TS.sort = sel.value; TS.page = 1; await loadTrials(); drawTune(); };
  let t; $('ts-q').oninput = (e) => { clearTimeout(t); t = setTimeout(async () => { TS.query = e.target.value.trim(); TS.page = 1; await loadTrials(); drawTune(); $('ts-q').focus(); }, 300); };
}
function trialRow(t) {
  const m = TS.metric; const cfg = TS.sum.search || {}; const pareto = (TS.sum.pareto_trial_ids || []).includes(t.trial_id);
  const pct = t.total_samples ? Math.round((t.progress || 0) / t.total_samples * 100) : null;
  return `<div class="row trial-row" data-act="trial" data-t="${esc(t.trial_id)}">
    <span>${pareto ? ic('flag', 'xs', 'color:var(--accent)') : ''}</span>
    <span class="hide-m"><b>${esc(t.display_name || t.trial_id)}</b></span>
    <span class="cellc"><div class="t1"><span style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis" class="mono">${esc(t.description || '')}</span></div>${t.wait_reason ? `<div class="t2">${esc(t.wait_reason.includes('concurrency') ? '等并发名额' : t.wait_reason)}</div>` : ''}</span>
    <span class="hide-m">${stHtml(t.status)}</span>
    <span class="hide-m">${t.status === 'RUNNING' && pct != null ? `<div class="pbar"><div style="width:${pct}%"></div></div>` : `<span class="faint num" style="font-size:12px">${parseIds(t.allocated_gpu_ids).map((i) => '#' + i).join(' ')}</span>`}</span>
    <span class="num" style="text-align:right;font-weight:600">${t.metrics && t.metrics[m] != null ? fmtNum(t.metrics[m]) : '<span class="faint">—</span>'}</span></div>`;
}
ACT.tmetric = async (el) => { TS.metric = el.dataset.m; await loadCharts(); drawTune(); };
ACT.tstatus = async (el) => { TS.status = el.dataset.v; TS.page = 1; await loadTrials(); drawTune(); };
ACT.tpage = async (el) => { TS.page = Math.max(1, TS.page + (+el.dataset.d)); await loadTrials(); drawTune(); };
ACT.trial = async (el) => {
  const id = el.dataset.t; let r;
  try { r = (await api('GET', nodeApi(TS.nid, `tune/${TS.rid}/trial/${encodeURIComponent(id)}`))).trial; } catch (e) { fail(e); return; }
  const cfg = TS.sum.search || {}; const plab = (k) => (cfg.parameter_labels && cfg.parameter_labels[k]) || k; const mlab = (k) => (cfg.metric_labels && cfg.metric_labels[k]) || k;
  const params = Object.entries(r.parameters || {}).filter(([k]) => k !== '_rexp');
  const hist = (r.history || []).map((h) => ({ x: h.iteration, y: h.metrics ? h.metrics[TS.metric] : undefined })).filter((p) => p.y != null);
  openModal({ title: r.display_name || r.trial_id, sub: `${esc(r.trial_id)} · ${STATUS[r.status] ? STATUS[r.status].t : esc(r.status)}${r.duration_seconds ? ` · 用时 ${dur(r.duration_seconds * 1000)}` : ''}`, wide: true,
    body: `${r.error ? `<div class="callout bad">${ic('alert')}<span class="mono">${esc(r.error)}</span></div>` : ''}
      <div class="grid2"><div class="sec"><h4>参数</h4><div class="kv">${params.map(([k, v]) => `<span>${esc(plab(k))}</span><span class="mono">${esc(typeof v === 'number' ? fmtNum(v) : JSON.stringify(v))}</span>`).join('')}</div></div>
      <div class="sec"><h4>结果</h4><div class="kv">${Object.keys(cfg.metrics || {}).map((k) => `<span>${esc(mlab(k))}</span><span class="num" style="font-weight:600">${r.metrics && r.metrics[k] != null ? fmtNum(r.metrics[k]) : '—'}</span>`).join('')}<span>提交</span><span>${fmtTime(r.submitted_at)}</span><span>结束</span><span>${fmtTime(r.finished_at)}</span></div></div></div>
      <div class="sec"><h4>${esc(mlab(TS.metric))} 随迭代变化</h4><div class="chartbox">${lineChart(hist)}</div></div>`,
    foot: '<button class="btn" data-x="modal">关闭</button>' });
};

/* ------------------------- tiny SVG charts ------------------------- */
function axes(W, H, pad, x0, x1, y0, y1, fx = (v) => fmtNum(v, 3), fy = (v) => fmtNum(v, 3)) {
  const ty = [y0, (y0 + y1) / 2, y1]; const sy = (y) => H - pad.b - (y - y0) / ((y1 - y0) || 1) * (H - pad.t - pad.b);
  return ty.map((v) => `<line class="gd" x1="${pad.l}" x2="${W - pad.r}" y1="${sy(v)}" y2="${sy(v)}"/><text x="${pad.l - 6}" y="${sy(v) + 3}" text-anchor="end">${fy(v)}</text>`).join('') +
    `<text x="${pad.l}" y="${H - 4}">${fx(x0)}</text><text x="${W - pad.r}" y="${H - 4}" text-anchor="end">${fx(x1)}</text>`;
}
function optChart(A, dir) {
  const pts = (A && A.optimization) || []; if (!pts.length) return '<div class="empty" style="padding:30px 0">还没有完成的 trial</div>';
  const W = 420, H = 190, pad = { l: 44, r: 10, t: 10, b: 22 }; const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const sx = (x) => pad.l + (x - x0) / ((x1 - x0) || 1) * (W - pad.l - pad.r), sy = (y) => H - pad.b - (y - y0) / ((y1 - y0) || 1) * (H - pad.t - pad.b);
  return `<svg class="chart" viewBox="0 0 ${W} ${H}">${axes(W, H, pad, x0, x1, y0, y1, (v) => '#' + Math.round(v))}
    ${pts.map((p) => `<circle cx="${sx(p.x)}" cy="${sy(p.y)}" r="3" fill="var(--text-3)" opacity=".45"><title>${esc(p.label)} · ${fmtNum(p.y)}</title></circle>`).join('')}
    <path d="${pts.map((p, i) => `${i ? 'L' : 'M'}${sx(p.x)},${sy(p.best)}`).join('')}" fill="none" stroke="var(--accent)" stroke-width="2.2" stroke-linejoin="round"/></svg>`;
}
function histChart(A) {
  const bins = (A && A.histogram) || []; if (!bins.length) return '<div class="empty" style="padding:30px 0">—</div>';
  const W = 300, H = 190, pad = { l: 28, r: 8, t: 10, b: 22 }; const max = Math.max(...bins.map((b) => b.count), 1); const bw = (W - pad.l - pad.r) / bins.length;
  return `<svg class="chart" viewBox="0 0 ${W} ${H}">${[0, max].map((v) => { const y = H - pad.b - v / max * (H - pad.t - pad.b); return `<line class="gd" x1="${pad.l}" x2="${W - pad.r}" y1="${y}" y2="${y}"/><text x="${pad.l - 5}" y="${y + 3}" text-anchor="end">${v}</text>`; }).join('')}
    ${bins.map((b, i) => { const h = b.count / max * (H - pad.t - pad.b); return `<rect x="${pad.l + i * bw + 1.5}" y="${H - pad.b - h}" width="${bw - 3}" height="${h}" rx="2.5" fill="var(--accent)" opacity=".75"><title>${fmtNum(b.low)} – ${fmtNum(b.high)} · ${b.count}</title></rect>`; }).join('')}
    <text x="${pad.l}" y="${H - 4}">${fmtNum(bins[0].low, 3)}</text><text x="${W - pad.r}" y="${H - 4}" text-anchor="end">${fmtNum(bins[bins.length - 1].high, 3)}</text></svg>`;
}
function paretoChart(C, metrics, cfg, ids) {
  if (!C || metrics.length < 2) return '<div class="empty" style="padding:30px 0">只有一个目标</div>';
  const [mx, my] = metrics; const pts = (C.trials || []).filter((t) => t.metrics && t.metrics[mx] != null && t.metrics[my] != null);
  if (!pts.length) return '<div class="empty" style="padding:30px 0">—</div>';
  const W = 300, H = 190, pad = { l: 40, r: 8, t: 10, b: 22 }; const xs = pts.map((t) => t.metrics[mx]), ys = pts.map((t) => t.metrics[my]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const sx = (x) => pad.l + (x - x0) / ((x1 - x0) || 1) * (W - pad.l - pad.r), sy = (y) => H - pad.b - (y - y0) / ((y1 - y0) || 1) * (H - pad.t - pad.b);
  const front = pts.filter((t) => ids.includes(t.trial_id)).sort((a, b) => a.metrics[mx] - b.metrics[mx]);
  return `<svg class="chart" viewBox="0 0 ${W} ${H}">${axes(W, H, pad, x0, x1, y0, y1)}
    ${pts.filter((t) => !ids.includes(t.trial_id)).map((t) => `<circle cx="${sx(t.metrics[mx])}" cy="${sy(t.metrics[my])}" r="2.8" fill="var(--text-3)" opacity=".4"/>`).join('')}
    <path d="${front.map((t, i) => `${i ? 'L' : 'M'}${sx(t.metrics[mx])},${sy(t.metrics[my])}`).join('')}" fill="none" stroke="var(--accent)" stroke-width="1.5" stroke-dasharray="4 3"/>
    ${front.map((t) => `<circle cx="${sx(t.metrics[mx])}" cy="${sy(t.metrics[my])}" r="4.2" fill="var(--accent)" stroke="var(--surface)" stroke-width="1.5"><title>${esc(t.display_name)}</title></circle>`).join('')}</svg>`;
}
function lineChart(pts) {
  if (pts.length < 2) return '<div class="empty" style="padding:24px 0">迭代记录不足</div>';
  const W = 640, H = 170, pad = { l: 46, r: 10, t: 10, b: 22 }; const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const sx = (x) => pad.l + (x - x0) / ((x1 - x0) || 1) * (W - pad.l - pad.r), sy = (y) => H - pad.b - (y - y0) / ((y1 - y0) || 1) * (H - pad.t - pad.b);
  return `<svg class="chart" viewBox="0 0 ${W} ${H}">${axes(W, H, pad, x0, x1, y0, y1, (v) => 'iter ' + Math.round(v))}<path d="${pts.map((p, i) => `${i ? 'L' : 'M'}${sx(p.x)},${sy(p.y)}`).join('')}" fill="none" stroke="var(--accent)" stroke-width="2"/>${pts.map((p) => `<circle cx="${sx(p.x)}" cy="${sy(p.y)}" r="2.5" fill="var(--accent)"/>`).join('')}</svg>`;
}
