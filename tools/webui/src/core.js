/* =====================================================================
 * REXP Lab Hub Web UI — core: api, state, helpers, overlays, router
 * ===================================================================== */
'use strict';
const $ = (id) => document.getElementById(id);
const qs = (sel, root = document) => root.querySelector(sel);
const qsa = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const store = {
  get(k, area = 'local') { try { return (area === 'session' ? sessionStorage : localStorage).getItem(k); } catch (e) { return null; } },
  set(k, v, area = 'local') { try { (area === 'session' ? sessionStorage : localStorage).setItem(k, v); } catch (e) { /* storage unavailable */ } },
  del(k, area = 'local') { try { (area === 'session' ? sessionStorage : localStorage).removeItem(k); } catch (e) { /* storage unavailable */ } },
};

/* ---------------- icons (lucide-style paths) ---------------- */
const ICONS = {
  grid: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  list: '<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>',
  spark: '<path d="M3 3v18h18"/><path d="m7 15 4-6 4 3 5-7"/>',
  bell: '<path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/><path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/>',
  server: '<rect x="3" y="3" width="18" height="7" rx="2"/><rect x="3" y="14" width="18" height="7" rx="2"/><path d="M7 6.5h.01M7 17.5h.01"/>',
  lock: '<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
  hour: '<path d="M6 2h12M6 22h12M7 2c0 6 10 6 10 10S7 16 7 22M17 2c0 6-10 6-10 10s10 4 10 10"/>',
  disk: '<path d="M22 12H2M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/><path d="M6 16h.01M10 16h.01"/>',
  off: '<path d="M2 2l20 20M8.5 16.5a5 5 0 0 1 7 0M5 13a10 10 0 0 1 5.2-2.7M19 13a10 10 0 0 0-2-1.4M12 20h.01"/>',
  wrench: '<path d="M14.7 6.3a4 4 0 0 0-5.4 5.4L3 18l3 3 6.3-6.3a4 4 0 0 0 5.4-5.4l-2.5 2.5-2.4-.6-.6-2.4z"/>',
  alert: '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
  info: '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
  play: '<path d="M7 4l13 8-13 8z"/>',
  pause: '<rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/>',
  x: '<path d="M18 6 6 18M6 6l12 12"/>',
  dots: '<circle cx="5" cy="12" r="1"/><circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/>',
  user: '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>',
  users: '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87M16 3.13a4 4 0 0 1 0 7.75"/>',
  zap: '<path d="M13 2 4 14h7l-1 8 9-12h-7z"/>',
  ban: '<circle cx="12" cy="12" r="9"/><path d="M5.7 5.7l12.6 12.6"/>',
  check: '<path d="M20 6 9 17l-5-5"/>',
  up: '<path d="M12 19V5M5 12l7-7 7 7"/>',
  stop: '<rect x="5" y="5" width="14" height="14" rx="2"/>',
  refresh: '<path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><path d="M21 3v5h-5"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
  key: '<circle cx="7.5" cy="15.5" r="4.5"/><path d="M10.7 12.3 21 2M16 7l3 3"/>',
  out: '<path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9"/>',
  plug: '<path d="M12 22v-5M9 8V2M15 8V2M18 8v5a4 4 0 0 1-4 4h-4a4 4 0 0 1-4-4V8z"/>',
  trash: '<path d="M3 6h18M8 6V4h8v2M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>',
  copy: '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
  moon: '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9z"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  rotate: '<path d="M3 12a9 9 0 0 1 15-6.7L21 8"/><path d="M21 3v5h-5M21 12a9 9 0 0 1-15 6.7L3 16"/><path d="M8 16H3v5"/>',
  broom: '<path d="m13 11 8-8M4.5 21.5 3 18l8-8 3.5 3.5L7 21z"/><path d="m9.5 14.5 2 2"/>',
  chev: '<path d="m9 18 6-6-6-6"/>',
  chevd: '<path d="m6 9 6 6 6-6"/>',
  mail: '<rect x="2" y="4" width="20" height="16" rx="2"/><path d="m22 7-10 6L2 7"/>',
  phone: '<rect x="6" y="2" width="12" height="20" rx="2.5"/><path d="M11 18h2"/>',
  hook: '<path d="M18 16.98h-5.99c-1.1 0-1.95.94-2.48 1.9A4 4 0 0 1 2 17c.01-.7.2-1.4.57-2"/><path d="m6 17 3.13-5.78c.53-.97.1-2.18-.5-3.1a4 4 0 1 1 6.89-4.06"/><path d="m12 6 3.13 5.73C15.66 12.7 16.9 13 18 13a4 4 0 0 1 0 8"/>',
  terminal: '<path d="m4 17 6-6-6-6M12 19h8"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  edit: '<path d="M12 20h9M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/>',
  shield: '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
  file: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/>',
  flag: '<path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1zM4 22v-7"/>',
  cpu: '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
  link: '<path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>',
  target: '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
};
const ic = (n, cls = '', style = '') => `<svg class="i ${cls}" viewBox="0 0 24 24" ${style ? `style="${style}"` : ''}>${ICONS[n] || ''}</svg>`;

/* ---------------- state ---------------- */
const S = {
  token: store.get('rexp_hub_token', 'session') || '',
  me: null,
  overview: null, queue: null, running: null,
  route: 'cluster', sub: null,
  probe: { need: 0, model: null, res: null, busy: false },
  focus: null, why: null,
  pollTimer: null, ttlTimer: null, lastSync: 0,
  mcp: null, stopping: {},
};
const isAdmin = () => S.me && S.me.role === 'admin';

/* ---------------- api ---------------- */
class ApiError extends Error { constructor(status, msg) { super(msg); this.status = status; } }
async function api(method, path, body = null) {
  const headers = {};
  if (S.token) headers.Authorization = 'Bearer ' + S.token;
  if (body !== null) headers['Content-Type'] = 'application/json';
  let resp;
  try { resp = await fetch(path, { method, headers, body: body !== null ? JSON.stringify(body) : undefined }); }
  catch (e) { throw new ApiError(0, '无法连接 Hub：' + e.message); }
  const data = await resp.json().catch(() => ({}));
  if (resp.status === 401 && path !== '/api/v1/hub/auth/login') {
    // A node rejecting the Hub's node token is forwarded as 401 too; that is not a session problem.
    if ((data.error || '').includes('Invalid node credential')) throw new ApiError(502, path === '/api/v1/hub/nodes' ? '连接码里的节点凭据无效，请在节点上重新生成连接码' : '节点拒绝了 Hub 的凭据，请在「节点与成员」里重新接入该节点');
    logout('登录已过期，请重新登录');
    throw new ApiError(401, data.error || '会话已过期');
  }
  if (!resp.ok) throw new ApiError(resp.status, data.error || 'HTTP ' + resp.status);
  return data;
}
const nodeApi = (nid, sub) => `/api/v1/hub/nodes/${encodeURIComponent(nid)}/${sub}`;

/* ---------------- formatting ---------------- */
const STATUS = {
  RUNNING: { t: '运行中', c: 'run' }, PAUSING: { t: '暂停中', c: 'warn' }, PAUSED: { t: '已暂停', c: 'mut' }, RECOVERABLE: { t: '可恢复', c: 'warn' },
  PENDING: { t: '排队中', c: 'mut' }, WAITING_FOR_RESOURCE: { t: '等待资源', c: 'mut' }, WAITING_FOR_SCHEDULE: { t: '等待时段', c: 'mut' }, WAITING_FOR_NODE: { t: '等待节点', c: 'mut' },
  COMPLETED: { t: '已完成', c: 'ok' }, TERMINATED: { t: '已完成', c: 'ok' }, FAILED: { t: '失败', c: 'bad' }, ERROR: { t: '失败', c: 'bad' }, CANCELLED: { t: '已取消', c: 'mut' },
  IDLE: { t: '空闲', c: 'ok' }, OFF: { t: '已停止', c: 'mut' }, STOPPING: { t: '停止中', c: 'warn' }, SCHEDULE_BLOCKED: { t: '时段外', c: 'warn' },
};
const QUEUED = ['PENDING', 'WAITING_FOR_NODE', 'WAITING_FOR_RESOURCE', 'WAITING_FOR_SCHEDULE'];
const TERMINAL = ['COMPLETED', 'FAILED', 'CANCELLED'];
const stHtml = (s) => { const x = STATUS[s] || { t: s || '未知', c: 'mut' }; return `<span class="st ${x.c}"><i></i>${esc(x.t)}</span>`; };
const parseIds = (v) => { if (Array.isArray(v)) return v; if (!v) return []; try { const a = JSON.parse(v); return Array.isArray(a) ? a : []; } catch (e) { return []; } };
const parseObj = (v) => { if (v && typeof v === 'object') return v; try { return JSON.parse(v || '{}') || {}; } catch (e) { return {}; } };
const tms = (v) => v == null ? null : typeof v === 'number' ? (v > 1e12 ? v : v * 1000) : Date.parse(v);
function fmtTime(v, withDate = true) {
  const t = tms(v); if (!t) return '—'; const d = new Date(t); const p = (n) => String(n).padStart(2, '0');
  const today = new Date(); const same = d.toDateString() === today.toDateString();
  const yr = d.getFullYear() !== today.getFullYear() ? `${d.getFullYear()}-` : '';
  return (withDate && !same ? `${yr}${p(d.getMonth() + 1)}-${p(d.getDate())} ` : '') + `${p(d.getHours())}:${p(d.getMinutes())}`;
}
function dur(ms, short = false) {
  if (ms == null || isNaN(ms)) return '—';
  const m = Math.max(0, Math.round(ms / 60000));
  if (short) { if (m < 60) return m + 'm'; const h = Math.round(m / 60); return h < 48 ? h + 'h' : Math.round(h / 24) + 'd'; }
  if (m < 1) return '不到 1 分钟'; if (m < 60) return m + ' 分钟';
  const h = Math.floor(m / 60); if (h < 24) return h + ' 小时' + (m % 60 && h < 6 ? ` ${m % 60} 分` : '');
  const d = Math.floor(h / 24); return d + ' 天' + (h % 24 ? ` ${h % 24} 小时` : '');
}
const since = (v) => { const t = tms(v); return t ? dur(Date.now() - t) : '—'; };
const agoTxt = (v) => { const t = tms(v); if (!t) return '—'; const ms = Date.now() - t; return ms < 60000 ? '刚刚' : dur(ms) + '前'; };
function fmtBytes(b) { if (b == null) return '—'; const u = ['B', 'KB', 'MB', 'GB', 'TB']; let i = 0; while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; } return (i ? b.toFixed(b < 10 ? 1 : 0) : b) + ' ' + u[i]; }
const fmtNum = (v, d = 4) => v == null ? '—' : Math.abs(v) >= 1000 ? Math.round(v).toLocaleString() : (+v.toPrecision(d)).toString();
function eta(run) {
  if (!run || !run.started_at || !run.total_samples || !run.progress) return null;
  const el = Date.now() - tms(run.started_at); const rate = run.progress / el;
  return rate > 0 ? (run.total_samples - run.progress) / rate : null;
}
function shortModel(name) {
  return String(name || '').replace(/^NVIDIA\s+/i, '').replace(/GeForce\s+/i, '').replace(/\s+PCIe$/i, '').replace(/-SXM\d?-?/i, ' ').replace(/\s+HBM\d?$/i, '').trim();
}
const modelToken = (name) => (shortModel(name).split(/\s+/).find((w) => /\d/.test(w)) || shortModel(name));
const initial = (name) => (String(name || '?').trim()[0] || '?').toUpperCase();

/* identity colours: stable per username, distinct among the names seen in this session */
const PALETTE = ['#3b82f6', '#ec4899', '#14b8a6', '#8b5cf6', '#65a30d', '#475569', '#c026d3', '#0891b2', '#4f46e5', '#be185d', '#0f766e', '#7c3aed'];
const EXT_C = 'var(--warn)';
const known = new Set(); let colorMap = {};
function learn(names) {
  let changed = false; names.forEach((n) => { if (n && !known.has(n)) { known.add(n); changed = true; } });
  if (!changed) return;
  colorMap = {}; [...known].sort().forEach((n, i) => { colorMap[n] = PALETTE[i % PALETTE.length]; });
}
const col = (name) => colorMap[name] || '#94a3b8';
const avatar = (name, cls = '') => `<span class="av ${cls}" style="--c:${col(name)}">${esc(initial(name))}</span>`;

/* ---------------- overlays ---------------- */
let toastTimer;
function toast(msg, opts = {}) {
  const el = $('toast'); el.classList.toggle('err', !!opts.err);
  $('toast-t').innerHTML = esc(msg);
  const b = $('toast-u'); b.classList.toggle('hidden', !opts.action);
  if (opts.action) { b.textContent = opts.actionLabel || '撤销'; b.onclick = () => { el.classList.remove('show'); opts.action(); }; }
  el.classList.add('show'); clearTimeout(toastTimer); toastTimer = setTimeout(() => el.classList.remove('show'), opts.ms || (opts.err ? 5200 : 3200));
}
const fail = (e) => toast(e.message || String(e), { err: true });

function openModal({ title, sub = '', body = '', foot = '', wide = false, onClose = null }) {
  const wrap = $('modal-wrap');
  wrap.innerHTML = `<div class="modal ${wide ? 'wide' : ''}" role="dialog" aria-modal="true"><div class="mh2"><div><h3>${title}</h3>${sub ? `<div class="sub">${sub}</div>` : ''}</div><button class="icon-btn close" data-x="modal">${ic('x')}</button></div><div class="mb">${body}</div>${foot ? `<div class="mf">${foot}</div>` : ''}</div>`;
  wrap.classList.add('show'); $('scrim').classList.add('show'); $('scrim').dataset.for = 'modal';
  wrap._onClose = onClose;
  return qs('.modal', wrap);
}
function closeModal() {
  const wrap = $('modal-wrap'); if (!wrap.classList.contains('show')) return;
  wrap.classList.remove('show'); if (!$('drawer').classList.contains('show')) $('scrim').classList.remove('show'); else $('scrim').dataset.for = 'drawer';
  if (wrap._onClose) wrap._onClose(); wrap._onClose = null;
}
function confirmBox({ title, sub = '', body = '', ok = '确认', danger = false, okIcon = '' }) {
  return new Promise((resolve) => {
    const m = openModal({ title, sub, body, foot: `<button class="btn" data-c="0">取消</button><button class="btn ${danger ? 'dz solid' : 'pri'}" data-c="1">${okIcon ? ic(okIcon) : ''}${ok}</button>`, onClose: () => resolve(false) });
    qsa('[data-c]', m).forEach((b) => b.onclick = () => { const v = b.dataset.c === '1'; $('modal-wrap')._onClose = null; closeModal(); resolve(v); });
  });
}
function openDrawer(html, { wide = false } = {}) {
  const d = $('drawer'); d.classList.toggle('wide', wide); d.innerHTML = html; d.classList.add('show');
  $('scrim').classList.add('show'); $('scrim').dataset.for = 'drawer';
  return d;
}
function closeDrawer() { $('drawer').classList.remove('show'); $('drawer')._key = null; if (!$('modal-wrap').classList.contains('show')) $('scrim').classList.remove('show'); }
$('scrim').onclick = () => { if ($('modal-wrap').classList.contains('show')) closeModal(); else closeDrawer(); };
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') { if ($('modal-wrap').classList.contains('show')) closeModal(); else if ($('drawer').classList.contains('show')) closeDrawer(); hideMenu(); } });

function openMenu(anchor, html, align = 'left') {
  const m = $('menu'); m.innerHTML = html; m.classList.add('show');
  const r = anchor.getBoundingClientRect(); const w = m.offsetWidth;
  m.style.left = Math.max(8, Math.min(innerWidth - w - 8, align === 'right' ? r.right - w : r.left)) + 'px';
  m.style.top = Math.min(innerHeight - m.offsetHeight - 8, r.bottom + 6) + 'px';
}
const hideMenu = () => $('menu').classList.remove('show');
document.addEventListener('pointerdown', (e) => { if (!e.target.closest('#menu') && !e.target.closest('[data-menu]')) hideMenu(); });

function showPop(anchor, html) {
  const p = $('pop'); p.innerHTML = html; p.classList.add('show');
  const r = anchor.getBoundingClientRect(); const w = p.offsetWidth, h = p.offsetHeight;
  let x = r.left + r.width / 2 - w / 2; x = Math.max(8, Math.min(innerWidth - w - 8, x));
  let y = r.top - h - 8; if (y < 64) y = r.bottom + 8;
  p.style.left = x + 'px'; p.style.top = y + 'px';
}
const hidePop = () => $('pop').classList.remove('show');

async function copyText(text) {
  try { await navigator.clipboard.writeText(text); }
  catch (e) { const ta = document.createElement('textarea'); ta.value = text; document.body.appendChild(ta); ta.select(); try { document.execCommand('copy'); } catch (e2) { /* ignore */ } ta.remove(); }
  toast('已复制');
}
const codeBox = (text, id = '') => `<div class="code" ${id ? `id="${id}"` : ''}>${esc(text)}<button class="copy" data-copy>${ic('copy', 'xs')}复制</button></div>`;

/* delegated actions: data-act="name" -> ACT[name](el, event) */
const ACT = {};
document.addEventListener('click', (e) => {
  const cp = e.target.closest('[data-copy]'); if (cp) { const box = cp.closest('.code'); copyText(box.firstChild.textContent || box.textContent.replace(/复制$/, '')); return; }
  const x = e.target.closest('[data-x]'); if (x) { if (x.dataset.x === 'modal') closeModal(); else closeDrawer(); return; }
  const a = e.target.closest('[data-act]'); if (a && ACT[a.dataset.act]) { e.preventDefault(); hideMenu(); ACT[a.dataset.act](a, e); }
});

/* ---------------- theme ---------------- */
function applyTheme(t) { document.documentElement.dataset.theme = t; $('theme-btn').innerHTML = ic(t === 'dark' ? 'sun' : 'moon'); }
ACT.theme = () => { const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'; store.set('rexp_theme', t); applyTheme(t); };

/* ---------------- router ---------------- */
const PAGES = {};
const NAV = [
  { id: 'cluster', t: '集群', icon: 'grid' },
  { id: 'runs', t: '实验', icon: 'list' },
  { id: 'tune', t: '参数搜索', icon: 'spark' },
  { id: 'notify', t: '通知', icon: 'bell' },
  { id: 'admin', t: '节点与成员', icon: 'server', admin: true },
];
function parseHash() { const h = location.hash.replace(/^#\/?/, '').split('/'); return { route: NAV.some((n) => n.id === h[0]) ? h[0] : 'cluster', sub: h[1] || null }; }
function renderNav() {
  const nav = $('nav');
  nav.innerHTML = NAV.filter((n) => !n.admin || isAdmin()).map((n) => `<a href="#/${n.id}" data-nav="${n.id}" class="${S.route === n.id ? 'on' : ''}">${ic(n.icon, 's')}<span>${n.t}</span></a>`).join('') + '<span class="ind" id="nav-ind"></span>';
  requestAnimationFrame(moveInd);
}
function moveInd() { const a = qs('#nav a.on'); const ind = $('nav-ind'); if (!a || !ind) return; ind.style.left = a.offsetLeft + 'px'; ind.style.width = a.offsetWidth + 'px'; }
addEventListener('resize', moveInd);
async function go() {
  const { route, sub } = parseHash();
  if (NAV.find((n) => n.id === route).admin && !isAdmin()) { location.hash = '#/cluster'; return; }
  const changed = route !== S.route; S.route = route; S.sub = sub;
  qsa('#nav a').forEach((a) => a.classList.toggle('on', a.dataset.nav === route)); moveInd();
  if (changed) { $('main').innerHTML = ''; window.scrollTo(0, 0); }
  try { await PAGES[route].render(); } catch (e) { fail(e); }
}
addEventListener('hashchange', () => { if (S.me) go(); });

/* ---------------- session ---------------- */
function logout(msg = '') {
  if (S.token) fetch('/api/v1/hub/auth/logout', { method: 'POST', headers: { Authorization: 'Bearer ' + S.token, 'Content-Type': 'application/json' }, body: '{}' }).catch(() => {});
  S.token = ''; S.me = null; S.overview = S.queue = S.running = null; S.mcp = null; S.probe = { need: 0, model: null, res: null };
  store.del('rexp_hub_token', 'session'); clearInterval(S.pollTimer); clearInterval(S.ttlTimer);
  closeDrawer(); closeModal(); hideMenu(); hidePop();
  $('app').classList.add('hidden'); renderLogin(msg);
}
function renderLogin(msg = '') {
  const L = $('login'); L.classList.remove('hidden');
  const demo = window.__REXP_MOCK__ ? `<div class="demo">演示数据，任意密码：${['chenyu', 'labadmin', 'sunmei'].map((u) => `<button type="button" data-demo="${u}">${u}${u === 'labadmin' ? '（管理员）' : ''}</button>`).join('')}</div>` : '';
  L.innerHTML = `<div class="panel login-card"><div class="brand"><svg class="brand-mark" width="30" height="30" viewBox="0 0 24 24" aria-hidden="true"><defs><linearGradient id="rx-lg-login" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#6366f1"/><stop offset="1" stop-color="#22d3ee"/></linearGradient></defs><rect width="24" height="24" rx="7" fill="var(--ink)"/><rect x="5.5" y="10" width="3.6" height="8.5" rx="1.4" fill="var(--on-ink)" opacity=".9"/><rect x="10.2" y="6.5" width="3.6" height="12" rx="1.4" fill="url(#rx-lg-login)"/><rect x="14.9" y="13" width="3.6" height="5.5" rx="1.4" fill="var(--on-ink)" opacity=".35"/></svg>REXP<small>Lab</small></div><p>实验室算力调度 · 登录后查看全实验室的卡和队列</p>
    <form id="login-form"><div class="field"><label>账号</label><input class="input" id="lu" autocomplete="username" required></div>
    <div class="field"><label>密码</label><input class="input" id="lp" type="password" autocomplete="current-password" required></div>
    ${msg ? `<div class="callout warn">${ic('info')}<span>${esc(msg)}</span></div>` : ''}<div id="lerr"></div>
    <button class="btn pri" type="submit">登录</button></form>${demo}</div>`;
  $('login-form').onsubmit = async (e) => {
    e.preventDefault();
    try { const r = await api('POST', '/api/v1/hub/auth/login', { username: $('lu').value.trim(), password: $('lp').value }); S.token = r.token; store.set('rexp_hub_token', r.token, 'session'); await boot(); }
    catch (err) { $('lerr').innerHTML = `<div class="callout bad">${ic('alert')}<span>${esc(err.message === 'Invalid username or password' ? '账号或密码不对' : err.message)}</span></div>`; }
  };
  qsa('[data-demo]', L).forEach((b) => b.onclick = () => { $('lu').value = b.dataset.demo; $('lp').value = 'demo123'; $('login-form').requestSubmit(); });
}
async function boot() {
  try { S.me = await api('GET', '/api/v1/hub/auth/me'); } catch (e) { if (e.status !== 401) renderLogin(e.message); return; }
  $('login').classList.add('hidden'); $('app').classList.remove('hidden');
  learn([S.me.server_username || S.me.username]);
  renderTop(); renderNav();
  S.route = null; await go();
  clearInterval(S.pollTimer); S.pollTimer = setInterval(poll, 5000);
  clearInterval(S.ttlTimer); S.ttlTimer = setInterval(tickTtl, 1000); tickTtl();
  refreshMcp();
}
const myName = () => S.me ? (S.me.server_username || S.me.username) : '';
function renderTop() {
  const me = S.me; $('mcp-ic').innerHTML = ic('plug');
  $('me').innerHTML = `${avatar(myName())}<span class="nm">${esc(me.username)}</span><span class="rl" id="me-rl">${isAdmin() ? '管理员' : '成员'}</span>`;
}
function tickTtl() {
  if (!S.me) return;
  const left = S.me.expires_at - Date.now() / 1000;
  const sync = $('sync'); const age = (Date.now() - S.lastSync) / 1000;
  sync.classList.toggle('off', age > 20); qs('span', sync).textContent = S.lastSync ? (age > 20 ? '同步中断' : `实时 · ${Math.max(1, Math.round(age))} 秒前`) : '连接中';
  if (left <= 0) { logout('登录已过期，请重新登录'); return; }
  if (isAdmin()) { const rl = $('me-rl'); if (rl) { const m = Math.floor(left / 60), s = Math.floor(left % 60); rl.textContent = left < 300 ? `剩 ${m}:${String(s).padStart(2, '0')}` : '管理员'; rl.style.color = left < 300 ? 'var(--warn)' : ''; } }
}
async function poll() {
  if (document.hidden || !S.me) return;
  if (PAGES[S.route] && PAGES[S.route].poll) { try { await PAGES[S.route].poll(); } catch (e) { /* keep last view */ } }
}
ACT.me = (el) => openMenu(el, `<div class="mh">${esc(S.me.username)} · ${isAdmin() ? '管理员' : '成员'}${S.me.server_uid ? ` · UID ${S.me.server_uid}` : ''}</div>
  <button data-act="mcp">${ic('plug')}MCP / CLI 接入</button><button data-act="pwd">${ic('key')}修改密码</button><hr><button data-act="logout">${ic('out')}退出登录</button>`, 'right');
ACT.logout = () => logout();
ACT.pwd = () => {
  const m = openModal({ title: '修改密码', body: `<div class="field"><label>当前密码</label><input class="input" type="password" id="pw0" autocomplete="current-password"></div><div class="field"><label>新密码</label><input class="input" type="password" id="pw1" autocomplete="new-password"><span class="hint">至少 6 位</span></div>`,
    foot: `<button class="btn" data-x="modal">取消</button><button class="btn pri" id="pw-ok">保存</button>` });
  qs('#pw-ok', m).onclick = async () => { try { await api('POST', '/api/v1/hub/auth/password', { old_password: $('pw0').value, new_password: $('pw1').value }); closeModal(); toast('密码已更新'); } catch (e) { fail(e.status === 403 ? new Error('当前密码不对') : e); } };
};

/* ---------------- MCP / CLI ---------------- */
async function refreshMcp() { try { S.mcp = await api('GET', '/api/v1/hub/auth/mcp-token'); $('mcp-btn').classList.toggle('has', !!S.mcp.has_token); } catch (e) { /* ignore */ } }
ACT.mcp = async () => { await refreshMcp(); renderMcp(''); };
function renderMcp(plain) {
  const meta = S.mcp || { has_token: false };
  const hub = location.protocol === 'file:' ? 'http://<HUB_IP>:8800' : location.origin;
  const tokv = plain || (meta.has_token ? '<已生成，如需明文请重新生成>' : '<先生成个人 Token>');
  const json = JSON.stringify({ mcpServers: { 'rexp-hub': { command: 'rexp', args: ['hub', 'mcp'], env: { REXP_HUB_URL: hub, REXP_HUB_TOKEN: tokv } } } }, null, 2);
  const codex = `codex mcp add rexp-hub -e REXP_HUB_URL=${hub} -e REXP_HUB_TOKEN=${tokv} -- rexp hub mcp`;
  const cli = `rexp hub login --url ${hub} --username ${S.me.username}`;
  const tab = (store.get('rexp_mcp_tab') || 'json');
  const body = `
    <div class="callout ${meta.has_token ? 'ok' : ''}">${ic(meta.has_token ? 'check' : 'key')}<div style="flex:1">
      ${meta.has_token ? `<b>个人 Token 已启用</b><div class="faint">创建于 ${fmtTime(meta.created_at)} · ${meta.expires_at ? `到期 ${fmtTime(meta.expires_at)}` : ''}</div>` : '<b>还没有个人 Token</b><div class="faint">生成后填进下面的配置即可</div>'}</div>
      ${meta.has_token ? '<button class="btn sm dz" data-act="mcp-revoke">吊销</button>' : ''}<button class="btn sm pri" data-act="mcp-mint">${meta.has_token ? '重新生成' : '生成 Token'}</button></div>
    ${plain ? `<div class="callout warn">${ic('alert')}<span>Token 只在这次显示，关掉窗口后无法再查看明文。旧 Token 已失效。</span></div>` : ''}
    <div class="faint" style="font-size:12px">Token 固定以成员权限运行：能查全实验室卡况、提交和管理自己的实验，不能操作调度器或别人的任务。</div>
    <div class="seg" id="mcp-tabs">${[['json', 'Claude / Cursor'], ['codex', 'Codex CLI'], ['cli', '终端 CLI']].map(([k, t]) => `<button data-t="${k}" class="${tab === k ? 'on' : ''}">${t}</button>`).join('')}</div>
    <div id="mcp-snip">${codeBox(tab === 'json' ? json : tab === 'codex' ? codex : cli)}</div>`;
  const m = openModal({ title: 'MCP / CLI 接入', sub: '让 AI Agent 或个人电脑终端直接查卡、提交和管理实验', body, wide: true });
  qsa('#mcp-tabs button', m).forEach((b) => b.onclick = () => { store.set('rexp_mcp_tab', b.dataset.t); qsa('#mcp-tabs button', m).forEach((x) => x.classList.toggle('on', x === b)); $('mcp-snip').innerHTML = codeBox(b.dataset.t === 'json' ? json : b.dataset.t === 'codex' ? codex : cli); });
}
ACT['mcp-mint'] = async () => { try { const r = await api('POST', '/api/v1/hub/auth/mcp-token', { ttl_days: 365 }); await refreshMcp(); renderMcp(r.token); toast('已生成新的个人 Token'); } catch (e) { fail(e); } };
ACT['mcp-revoke'] = async () => {
  if (!await confirmBox({ title: '吊销个人 Token？', body: '<div class="callout warn">' + ic('alert') + '<span>已经配置了这个 Token 的 Agent 和脚本会立刻失去访问权限。</span></div>', ok: '吊销', danger: true })) { ACT.mcp(); return; }
  try { await api('POST', '/api/v1/hub/auth/mcp-token', { action: 'revoke' }); await refreshMcp(); renderMcp(''); toast('已吊销'); } catch (e) { fail(e); }
};
