/* =====================================================================
 * 通知 page  (GET/POST /hub/notifications/me, POST /notifications/test, GET/POST /settings/smtp)
 * 节点与成员 page (nodes, join-tokens, nodes register, deploy, users, audit)
 * ===================================================================== */
const CHANNELS = [
  { k: 'email', icon: 'mail', t: '邮件', sub: '用实验室公共发件箱发到你的邮箱', fields: [{ id: 'to_email', l: '收件邮箱', ph: '你的邮箱地址' }] },
  { k: 'bark', icon: 'phone', t: 'Bark（iOS 推送）', sub: '国内直连，填服务器和设备密钥', fields: [{ id: 'server_url', l: '服务器', ph: 'https://api.day.app', def: 'https://api.day.app' }, { id: 'device_key', l: '设备密钥', ph: '设备密钥', type: 'password' }] },
  { k: 'webhook', icon: 'hook', t: 'Webhook', sub: 'POST JSON {title, body}，可接飞书 / 钉钉 / 企业微信机器人', fields: [{ id: 'webhook_url', l: '地址', ph: 'https://your-bot.example/notify' }] },
];
const EVENTS = [['completed', '实验完成', 'check'], ['failed', '实验失败', 'alert'], ['stalled', '疑似卡死（30 分钟算力为 0）', 'zap']];

PAGES.notify = {
  data: null, smtp: null,
  async render() {
    this.data = await api('GET', '/api/v1/hub/notifications/me');
    if (isAdmin()) this.smtp = await api('GET', '/api/v1/hub/settings/smtp').catch(() => null);
    this.draw();
  },
  draw() {
    const d = this.data; const ch = d.channels || {};
    $('main').innerHTML = `<div class="page-h"><h1>通知</h1><span class="sub">只推送你自己提交的实验</span></div>
      <section class="panel pad" style="margin-bottom:14px"><div class="ph">什么时候通知我</div><div class="evts">${EVENTS.map(([k, t, i]) => `<button class="evt ${d.events[k] !== false ? 'on' : ''}" data-act="nevt" data-k="${k}"><span class="bx">${d.events[k] !== false ? ic('check', 'xs') : ''}</span>${ic(i, 's')}${t}</button>`).join('')}</div></section>
      <div class="set-grid">${CHANNELS.map((c) => { const v = ch[c.k] || {}; const on = !!v.enabled; const needSmtp = c.k === 'email' && !d.smtp_configured;
        return `<section class="panel chan ${on ? 'on' : ''}" data-ch="${c.k}"><div class="hd"><span class="ic">${ic(c.icon)}</span><div style="flex:1"><h3>${c.t}</h3><div class="sub">${c.sub}</div></div>
          <button class="sw ${on ? 'on' : ''}" data-act="nch" data-k="${c.k}" ${needSmtp ? 'disabled title="管理员还没配置发件箱"' : ''}><span class="tg"></span></button></div>
          ${needSmtp ? `<div class="callout warn">${ic('info')}<span>管理员还没有配置公共发件箱，暂时不能发邮件。</span></div>` : ''}
          ${c.fields.map((fd) => `<div class="field"><label>${fd.l}</label><input class="input ${fd.type === 'password' ? '' : 'mono'}" data-f="${fd.id}" type="${fd.type || 'text'}" placeholder="${esc(fd.ph)}" value="${esc(v[fd.id] ?? fd.def ?? '')}" autocomplete="off"></div>`).join('')}
          <div class="ft"><button class="btn sm" data-act="ntest" data-k="${c.k}">${ic('zap', 'xs')}发一条测试</button><span class="spacer"></span><button class="btn sm pri" data-act="nsave" data-k="${c.k}">保存</button></div></section>`; }).join('')}</div>
      ${isAdmin() && this.smtp ? `<section class="panel pad" style="margin-top:14px"><div class="ph">${ic('shield', 'xs')}公共发件箱（管理员）<span class="r">${this.smtp.has_password ? '已保存授权码' : '未设置授权码'}</span></div>
        <div class="grid3"><div class="field"><label>SMTP 服务器</label><input class="input mono" id="sm-host" value="${esc(this.smtp.host || '')}" placeholder="smtp.qq.com"></div>
        <div class="field"><label>端口</label><input class="input mono" id="sm-port" type="number" value="${esc(this.smtp.port || 465)}"></div>
        <div class="field"><label>加密</label><span class="seg" id="sm-ssl"><button data-v="1" class="${this.smtp.use_ssl ? 'on' : ''}">SSL · 465</button><button data-v="0" class="${this.smtp.use_ssl ? '' : 'on'}">STARTTLS · 587</button></span></div>
        <div class="field"><label>发件账号</label><input class="input mono" id="sm-user" value="${esc(this.smtp.username || '')}"></div>
        <div class="field"><label>授权码</label><input class="input" id="sm-pass" type="password" placeholder="${this.smtp.has_password ? '留空保持不变' : 'SMTP 授权码'}" autocomplete="new-password"></div>
        <div class="field"><label>发件人显示地址</label><input class="input mono" id="sm-from" value="${esc(this.smtp.from_email || '')}" placeholder="留空同发件账号"></div></div>
        <div style="display:flex;justify-content:flex-end;margin-top:12px"><button class="btn pri" data-act="smsave">保存发件箱</button></div></section>` : ''}`;
    qsa('#sm-ssl button').forEach((b) => b.onclick = () => { qsa('#sm-ssl button').forEach((x) => x.classList.toggle('on', x === b)); const p = $('sm-port'); p.value = b.dataset.v === '1' ? 465 : 587; });
  },
};
const chanCfg = (k) => { const box = qs(`[data-ch="${k}"]`); const o = { enabled: qs('.sw', box).classList.contains('on') }; qsa('[data-f]', box).forEach((i) => { o[i.dataset.f] = i.value.trim(); }); return o; };
ACT.nevt = async (el) => { const k = el.dataset.k; const v = PAGES.notify.data.events[k] === false; try { PAGES.notify.data = await api('POST', '/api/v1/hub/notifications/me', { events: { [k]: v } }); PAGES.notify.draw(); } catch (e) { fail(e); } };
ACT.nch = async (el) => { el.classList.toggle('on'); const k = el.dataset.k; try { PAGES.notify.data = await api('POST', '/api/v1/hub/notifications/me', { channels: { [k]: chanCfg(k) } }); PAGES.notify.draw(); toast(el.classList.contains('on') ? '已开启' : '已关闭'); } catch (e) { fail(e); } };
ACT.nsave = async (el) => { const k = el.dataset.k; try { PAGES.notify.data = await api('POST', '/api/v1/hub/notifications/me', { channels: { [k]: chanCfg(k) } }); PAGES.notify.draw(); toast('已保存'); } catch (e) { fail(e); } };
ACT.ntest = async (el) => { const k = el.dataset.k; el.disabled = true; try { const r = await api('POST', '/api/v1/hub/notifications/test', { channel: k, config: chanCfg(k) }); toast(k === 'email' ? `测试邮件已发到 ${r.detail.delivered_to}` : '测试消息已发出'); } catch (e) { fail(e); } el.disabled = false; };
ACT.smsave = async () => { try { PAGES.notify.smtp = await api('POST', '/api/v1/hub/settings/smtp', { host: $('sm-host').value.trim(), port: +$('sm-port').value, use_ssl: qs('#sm-ssl .on').dataset.v === '1', username: $('sm-user').value.trim(), from_email: $('sm-from').value.trim(), password: $('sm-pass').value || null }); PAGES.notify.data = await api('GET', '/api/v1/hub/notifications/me'); PAGES.notify.draw(); toast('发件箱已保存'); } catch (e) { fail(e); } };

/* ============================ admin ============================ */
const ADM = [['nodes', '节点', 'server'], ['join', '接入新节点', 'plus'], ['users', '成员', 'users'], ['audit', '操作记录', 'file']];
PAGES.admin = {
  async render() {
    const sub = ADM.some(([k]) => k === S.sub) ? S.sub : 'nodes';
    $('main').innerHTML = `<div class="page-h"><h1>节点与成员</h1></div><nav class="subnav">${ADM.map(([k, t, i]) => `<a href="#/admin/${k}" class="${sub === k ? 'on' : ''}">${t}</a>`).join('')}</nav><div id="adm"></div>`;
    await ADMIN[sub]();
  },
};
const ADMIN = {
  async nodes() {
    const [ov, list] = await Promise.all([api('GET', '/api/v1/hub/overview'), api('GET', '/api/v1/hub/nodes')]); S.overview = ov;
    const by = Object.fromEntries(ov.nodes.map((n) => [n.node_id, n]));
    $('adm').innerHTML = `<section class="panel"><div class="list">${list.nodes.map((rec) => { const n = by[rec.node_id] || {}; const f = nodeFacts(n);
      const gpus = f.gpus.length ? `${f.gpus.length} × ${esc(shortModel(f.gpus[0].name))}` : '—';
      return `<div class="row node-row" style="cursor:default"><div class="cellc"><div class="t1"><b>${esc(rec.node_id)}</b>${f.cloud ? '<span class="tag line">云容器</span>' : ''}${n.ssh_tunnel ? `<span class="tag ${n.ssh_tunnel.connected ? 'ok' : 'warn'}">SSH 隧道${n.ssh_tunnel.connected ? '' : '重连中'}</span>` : ''}</div><div class="t2">${esc(rec.description || '')} · <span class="mono">${esc(rec.api_url)}</span></div></div>
        <div class="cellc">${!f.online ? `<span class="st mut"><i></i>${rec.status === 'disabled' ? '已停用' : '离线'}</span>` : f.maint ? '<span class="st warn"><i></i>维护中</span>' : '<span class="st ok"><i></i>在线</span>'}<div class="t2">${f.online ? `调度${(STATUS[f.sched.status] || {}).t || ''}${f.sched.auto_start ? ' · 自启' : ''}` : `最后在线 ${agoTxt(rec.last_seen_at)}`}</div></div>
        <div class="cellc"><span class="num">${gpus}</span><div class="t2 mono">v${esc((rec.last_info || {}).platform_version || '?')}</div></div>
        <div class="cellc">${f.disk ? `<div class="pbar" style="--c:${f.diskLow ? 'var(--bad)' : 'var(--text-3)'}"><div style="width:${f.disk.used_percent}%"></div></div><div class="t2 num" style="${f.diskLow ? 'color:var(--bad)' : ''}">余 ${f.disk.free_gb} / ${f.disk.total_gb} G</div>` : '<span class="faint">—</span>'}</div>
        <div style="display:flex;gap:6px;justify-content:flex-end"><button class="btn sm" data-act="deploy" data-n="${esc(rec.node_id)}">${ic('terminal', 'xs')}配置与升级</button><button class="icon-btn" data-menu data-act="nodemenu2" data-n="${esc(rec.node_id)}">${ic('dots')}</button></div></div>`; }).join('') || `<div class="empty">${ic('server')}<div>还没有节点，去「接入新节点」</div></div>`}</div></section>`;
  },
  async join() {
    const st = ADMIN._ow || (ADMIN._ow = { cloud: false, auto: true });
    $('adm').innerHTML = `<div class="grid2" style="align-items:start">
      <section class="panel stepcard"><div style="display:flex;gap:10px;align-items:center"><span class="stepno">A</span><div><b>局域网机器</b><div class="faint" style="font-size:12.5px">节点能直接访问 Hub：签一个 15 分钟有效的接入码，到新机器上执行一行命令</div></div></div>
        <div class="grid2"><div class="field"><label>新节点 IP</label><input class="input mono" id="j-host" placeholder="10.100.100.67"></div><div class="field"><label>节点名称</label><input class="input mono" id="j-id" placeholder="gpu-4090-02"></div></div>
        <div class="field"><label>备注</label><input class="input" id="j-desc" placeholder="4×4090 服务器"></div>
        <button class="sw ${st.jauto !== false ? 'on' : ''}" id="j-auto"><span class="tg"></span>调度器开机自启</button>
        <button class="btn pri" data-act="jtoken">${ic('key')}生成接入命令</button><div id="j-out"></div></section>
      <section class="panel stepcard"><div style="display:flex;gap:10px;align-items:center"><span class="stepno">B</span><div><b>云容器 / 单向网络</b><div class="faint" style="font-size:12.5px">AutoDL 等只有 SSH 的机器：先在机器上装节点，再把它给出的连接码贴回来</div></div></div>
        <div class="faint" style="font-size:12px;font-weight:600">1 · 在目标机器上安装</div>
        <div class="grid2"><div class="field"><label>监听地址</label><input class="input mono" id="ow-host" value="${st.cloud ? '127.0.0.1' : '0.0.0.0'}"></div><div class="field"><label>节点名称</label><input class="input mono" id="ow-id" placeholder="autodl-4090"></div></div>
        <div class="field"><label>存储根目录（可选）</label><input class="input mono" id="ow-root" placeholder="默认 /srv/rexp-lab；AutoDL 填 /root/autodl-tmp/rexp-lab"></div>
        <div style="display:flex;gap:16px;flex-wrap:wrap"><button class="sw ${st.cloud ? 'on' : ''}" id="ow-cloud"><span class="tg"></span>云租卡容器（单 root）</button><button class="sw ${st.auto ? 'on' : ''}" id="ow-auto"><span class="tg"></span>调度器自启</button></div>
        <div id="ow-cmd"></div>
        <div class="faint" style="font-size:12px;font-weight:600;margin-top:4px">2 · 贴回连接码</div>
        <div class="field"><label>连接码</label><input class="input mono" id="ow-code" placeholder="rexp-node://eyJ2IjoxLCJhcGlfdXJsI..."></div>
        <div class="grid2"><div class="field"><label>SSH 登录命令（可选，Hub 自动建隧道）</label><input class="input mono" id="ow-ssh" placeholder="ssh -p 21595 root@connect.example.com"></div><div class="field"><label>SSH 密码（可选）</label><input class="input" id="ow-pass" type="password" autocomplete="new-password"></div></div>
        <div class="grid2"><div class="field"><label>直连地址覆盖（可选）</label><input class="input mono" id="ow-url" placeholder="留空用连接码里的地址"></div><div class="field"><label>备注</label><input class="input" id="ow-desc" placeholder="AutoDL 4090 临时租卡"></div></div>
        <button class="btn pri" data-act="owconnect">${ic('link')}接入</button></section></div>`;
    const upd = () => { const host = $('ow-host').value.trim() || (st.cloud ? '127.0.0.1' : '0.0.0.0'); const parts = [st.cloud ? 'bash tools/lab-node/install-lab-node.sh' : 'sudo bash tools/lab-node/install-lab-node.sh', `--host ${host}`, '--allow-http', '--emit-code'];
      if (st.cloud) parts.push('--cloud-container'); if ($('ow-root').value.trim()) parts.push(`--root ${$('ow-root').value.trim()}`); if (st.auto) parts.push('--start-scheduler --enable-boot'); if ($('ow-id').value.trim()) parts.push(`--node-id ${$('ow-id').value.trim()}`); $('ow-cmd').innerHTML = codeBox(parts.join(' ')); };
    ['ow-host', 'ow-id', 'ow-root'].forEach((id) => $(id).oninput = upd);
    $('ow-cloud').onclick = () => { st.cloud = !st.cloud; $('ow-cloud').classList.toggle('on', st.cloud); if (st.cloud && $('ow-host').value === '0.0.0.0') $('ow-host').value = '127.0.0.1'; upd(); };
    $('ow-auto').onclick = () => { st.auto = !st.auto; $('ow-auto').classList.toggle('on', st.auto); upd(); };
    $('j-auto').onclick = () => { st.jauto = st.jauto === false; $('j-auto').classList.toggle('on', st.jauto !== false); };
    upd();
  },
  async users() {
    const { users } = await api('GET', '/api/v1/hub/users'); learn(users.map((u) => u.server_username || u.username)); ADMIN._users = users;
    $('adm').innerHTML = `<section class="panel"><div class="toolbar"><b style="font-size:13.5px">${users.length} 个账号</b><span class="spacer" style="flex:1"></span><button class="btn pri sm" data-act="uedit" data-u="">${ic('plus', 'xs')}添加成员</button></div>
      <div class="list">${users.map((u) => `<div class="row user-row"><div class="t1">${avatar(u.server_username || u.username, 'sm')}<div><b>${esc(u.username)}</b>${u.enabled === false ? ' <span class="tag">已禁用</span>' : ''}<div class="t2">创建于 ${fmtTime(u.created_at)}</div></div></div>
        <div>${u.role === 'admin' ? '<span class="tag acc">管理员</span>' : '<span class="tag">成员</span>'}</div>
        <div class="mono" style="font-size:12.5px">${esc(u.server_username || u.username)}${u.server_uid != null ? ` <span class="faint">· UID ${u.server_uid}</span>` : ' <span class="faint">· 未绑定 UID</span>'}</div>
        <div class="faint" style="font-size:12px">${u.username === S.me.username ? '当前登录' : ''}</div>
        <div style="display:flex;gap:6px;justify-content:flex-end"><button class="btn sm" data-act="uedit" data-u="${esc(u.username)}">${ic('edit', 'xs')}编辑</button><button class="btn sm ${u.enabled === false ? '' : 'dz'}" data-act="uenable" data-u="${esc(u.username)}" data-v="${u.enabled === false ? 1 : 0}" ${u.username === S.me.username ? 'disabled' : ''}>${u.enabled === false ? '启用' : '禁用'}</button></div></div>`).join('')}</div></section>
      <div class="callout" style="margin-top:12px">${ic('info')}<span>Linux 用户名和 UID 决定实验在算力节点上以谁的身份运行、文件归谁所有，要和各节点上的账号一致。</span></div>`;
  },
  async audit() {
    const { entries } = await api('GET', '/api/v1/hub/audit?limit=200'); ADMIN._audit = entries;
    $('adm').innerHTML = `<section class="panel"><div class="toolbar"><label class="search">${ic('search', 's')}<input class="input" id="au-q" placeholder="按人、动作、节点筛选"></label><span class="faint" style="font-size:12px;margin-left:auto">最近 ${entries.length} 条</span></div><div class="list" id="au-list"></div></section>`;
    const draw = () => { const q = $('au-q').value.trim().toLowerCase(); const rows = entries.filter((e) => !q || `${e.actor} ${e.action} ${e.target_node || ''} ${e.target_run || ''} ${auditText(e)}`.toLowerCase().includes(q));
      $('au-list').innerHTML = rows.map((e) => `<div class="row audit-row"><span class="faint num">${fmtTime(e.at)}</span><span class="t1">${avatar(e.actor, 'sm')}${esc(e.actor)}${e.role === 'admin' ? ' <span class="tag acc">管理员</span>' : ''}</span><span>${esc(auditText(e))}</span><span class="mono faint">${esc([e.target_node, e.target_run].filter(Boolean).join(' / ') || '')}</span></div>`).join('') || '<div class="empty">没有记录</div>'; };
    $('au-q').oninput = draw; draw();
  },
};
function auditText(e) {
  const a = e.action || ''; const d = e.detail || {};
  const M = { 'auth.login': '登录', 'auth.logout': '退出', 'auth.password_change': '修改密码', 'auth.mcp_token.create': '生成 MCP Token', 'auth.mcp_token.revoke': '吊销 MCP Token', 'user.upsert': `创建/覆盖账号 ${d.username || ''}`, 'user.update': `修改账号 ${d.username || ''}`, 'settings.smtp.update': '修改公共发件箱',
    'node.register': '接入节点', 'node.join': '节点自助接入', 'node.join_token.create': '签发接入码', 'node.status': `节点状态 → ${({ active: '正常', maintenance: '维护', disabled: '停用' })[d.status] || d.status || ''}`, 'node.remove': '移除节点', 'node.ssh_tunnel.update': '更新 SSH 隧道', 'node.remote_upgrade': '远程升级', 'node.remote_restart': '远程重启', 'node.submit': '提交实验', 'node.post.scheduler': '切换调度器' };
  if (M[a]) return M[a];
  const m = a.match(/^node\.post\.runs\.[^.]+\.actions\.(\w+)$/); if (m) return ({ pause: '暂停实验', resume: '继续实验', cancel: '取消实验', clean: '清理产物', retry: '重新提交', evaluate: '运行评估', analyze: '运行分析', priority: '调整顺位', expedite: '优先让位' })[m[1]] || m[1];
  if (/^node\.post\.tune\..+\.policy$/.test(a)) return '切换搜索让路';
  return a;
}
ACT.nodemenu2 = (el) => { const n = (S.overview.nodes || []).find((x) => x.node_id === el.dataset.n) || { node_id: el.dataset.n, status: 'active' };
  openMenu(el, `<button data-act="nstatus" data-n="${esc(n.node_id)}" data-s="${n.status === 'maintenance' ? 'active' : 'maintenance'}">${ic('wrench')}${n.status === 'maintenance' ? '结束维护' : '进入维护'}</button>
    <button data-act="nstatus" data-n="${esc(n.node_id)}" data-s="${n.status === 'disabled' ? 'active' : 'disabled'}">${ic('ban')}${n.status === 'disabled' ? '重新启用' : '停用'}</button><hr>
    <button class="dz" data-act="nremove" data-n="${esc(n.node_id)}">${ic('trash')}从集群移除</button>`, 'right'); };
ACT.jtoken = async () => {
  try { const r = await api('POST', '/api/v1/hub/join-tokens', { hub_url: location.protocol === 'file:' ? 'http://10.100.100.2:8800' : location.origin, node_host: $('j-host').value.trim() || null, node_id: $('j-id').value.trim() || null, description: $('j-desc').value.trim(), auto_start: $('j-auto').classList.contains('on'), ttl_seconds: 900 });
    $('j-out').innerHTML = `${codeBox(r.command)}<ol style="margin:10px 0 0;padding-left:18px;font-size:12.5px;color:var(--text-2);line-height:1.7">${(r.steps || []).map((s) => `<li>${esc(s.replace(/^\d+\.\s*/, ''))}</li>`).join('')}</ol><div class="faint" style="font-size:12px;margin-top:6px">接入码 ${fmtTime(r.expires_at)} 失效，只能用一次</div>`;
  } catch (e) { fail(e); }
};
ACT.owconnect = async () => {
  const code = $('ow-code').value.trim(); if (!code) { toast('先贴入连接码', { err: true }); return; }
  try { const r = await api('POST', '/api/v1/hub/nodes', { connection_code: code, api_url: $('ow-url').value.trim() || undefined, ssh_command: $('ow-ssh').value.trim() || undefined, ssh_password: $('ow-pass').value || undefined, description: $('ow-desc').value.trim() || undefined });
    toast(`${r.node_id} 已接入`); location.hash = '#/admin/nodes'; } catch (e) { fail(e); }
};
ACT.uedit = (el) => {
  const u = (ADMIN._users || []).find((x) => x.username === el.dataset.u); const isNew = !u; let role = u ? u.role : 'member';
  const m = openModal({ title: isNew ? '添加成员' : `编辑 ${esc(u.username)}`, body: `
    <div class="grid2"><div class="field"><label>Hub 账号</label><input class="input mono" id="ue-name" value="${esc(u ? u.username : '')}" placeholder="zhangsan"></div>
    <div class="field"><label>角色</label><span class="seg" id="ue-role"><button data-v="member" class="${role === 'member' ? 'on' : ''}">成员</button><button data-v="admin" class="${role === 'admin' ? 'on' : ''}">管理员</button></span></div></div>
    <div class="grid2"><div class="field"><label>节点上的 Linux 用户名</label><input class="input mono" id="ue-su" value="${esc(u ? u.server_username || '' : '')}" placeholder="默认同 Hub 账号"></div>
    <div class="field"><label>Linux UID</label><input class="input mono" id="ue-uid" value="${u && u.server_uid != null ? u.server_uid : ''}" placeholder="1003"><span class="hint">${isNew ? '' : '清空会解除绑定'}</span></div></div>
    <div class="field"><label>${isNew ? '初始密码' : '重设密码'}</label><input class="input" id="ue-pw" type="password" autocomplete="new-password" placeholder="${isNew ? '至少 6 位' : '留空不修改'}"></div><div id="ue-warn"></div>`,
    foot: `<button class="btn" data-x="modal">取消</button><button class="btn pri" id="ue-ok">${isNew ? '添加' : '保存'}</button>` });
  qsa('#ue-role button', m).forEach((b) => b.onclick = () => { role = b.dataset.v; qsa('#ue-role button', m).forEach((x) => x.classList.toggle('on', x === b)); });
  if (isNew) $('ue-name').oninput = () => { const ex = (ADMIN._users || []).some((x) => x.username === $('ue-name').value.trim()); $('ue-warn').innerHTML = ex ? `<div class="callout warn">${ic('alert')}<span>这个账号已存在，继续会覆盖它的密码、角色和 UID。</span></div>` : ''; };
  qs('#ue-ok', m).onclick = async () => {
    const uid = $('ue-uid').value.trim();
    try {
      if (isNew) await api('POST', '/api/v1/hub/users', { username: $('ue-name').value.trim(), password: $('ue-pw').value, role, server_username: $('ue-su').value.trim() || null, server_uid: uid ? parseInt(uid, 10) : null });
      else await api('POST', `/api/v1/hub/users/${encodeURIComponent(u.username)}`, { new_username: $('ue-name').value.trim(), role, server_username: $('ue-su').value.trim(), server_uid: uid ? parseInt(uid, 10) : null, password: $('ue-pw').value || null });
      closeModal(); toast(isNew ? '已添加' : '已保存'); ADMIN.users();
    } catch (e) { fail(e); }
  };
};
ACT.uenable = async (el) => { const v = el.dataset.v === '1'; if (!v && !await confirmBox({ title: `禁用 ${esc(el.dataset.u)}？`, body: '禁用后不能登录，已经在跑的实验不受影响。', ok: '禁用', danger: true })) return;
  try { await api('POST', `/api/v1/hub/users/${encodeURIComponent(el.dataset.u)}`, { enabled: v }); toast(v ? '已启用' : '已禁用'); ADMIN.users(); } catch (e) { fail(e); } };

/* ---- 配置与升级 (GET/POST /hub/nodes/{id}/deploy) ---- */
ACT.deploy = async (el) => {
  const nid = el.dataset.n; let spec; try { spec = await api('GET', `/api/v1/hub/nodes/${encodeURIComponent(nid)}/deploy`); } catch (e) { fail(e); return; }
  const st = { root: spec.root_dir, cloud: spec.cloud_container, auto: spec.auto_start };
  const m = openModal({ title: `配置与升级 · ${esc(nid)}`, sub: `当前版本 ${esc(((S.overview && (S.overview.nodes.find((n) => n.node_id === nid) || {}).info) || {}).platform_version || '?')} · ${spec.cloud_container ? '云容器' : '多用户'}模式`, wide: true, body: `
    <div class="grid2"><div class="field"><label>备注</label><input class="input" id="dp-desc" value="${esc(spec.description || '')}"></div><div class="field"><label>存储根目录</label><input class="input mono" id="dp-root" value="${esc(spec.root_dir)}"><span class="hint">当前 ${esc(spec.current_root_dir)}</span></div></div>
    <div style="display:flex;gap:18px;flex-wrap:wrap"><button class="sw ${st.cloud ? 'on' : ''}" id="dp-cloud"><span class="tg"></span>云租卡容器模式</button><button class="sw ${st.auto ? 'on' : ''}" id="dp-auto"><span class="tg"></span>调度器开机自启</button></div>
    <div class="sec"><h4>升级 / 重启命令（在节点上执行）</h4><div id="dp-cmds"></div></div>
    <div class="sec"><h4>${ic('link', 'xs')}Hub 托管 SSH 隧道 ${spec.ssh_tunnel.enabled ? `<span class="tag ${spec.ssh_tunnel.connected ? 'ok' : 'warn'}">${spec.ssh_tunnel.connected ? '已连接' : '未连接'}</span>` : '<span class="tag">未启用</span>'}</h4>
      ${spec.ssh_tunnel.last_error ? `<div class="callout warn">${ic('alert')}<span class="mono">${esc(spec.ssh_tunnel.last_error)}</span></div>` : ''}
      <div class="grid2"><div class="field"><label>SSH 登录命令</label><input class="input mono" id="dp-ssh" value="${esc(spec.ssh_tunnel.ssh_command || '')}" placeholder="ssh -p 21595 root@connect.example.com"></div><div class="field"><label>SSH 密码</label><input class="input" type="password" id="dp-pass" placeholder="${spec.ssh_tunnel.has_password ? '已保存，留空不变' : '免密可留空'}" autocomplete="new-password"></div></div>
      <div style="display:flex;gap:8px;margin-top:10px"><button class="btn sm" id="dp-recon">${ic('refresh', 'xs')}保存并重连</button></div></div>
    <div id="dp-out"></div>`,
    foot: `${spec.has_ssh_tunnel ? `<button class="btn" id="dp-restart">${ic('rotate')}远程重启</button><button class="btn" id="dp-upgrade">${ic('up')}远程升级</button>` : '<span class="faint" style="font-size:12px;margin-right:auto">没有 SSH 隧道，升级需要在节点上手动执行命令</span>'}<button class="btn pri" id="dp-save">保存备注</button>` });
  const cmds = async () => { const p = new URLSearchParams({ root_dir: st.root, cloud_container: st.cloud ? '1' : '0', auto_start: st.auto ? '1' : '0' }); try { const s2 = await api('GET', `/api/v1/hub/nodes/${encodeURIComponent(nid)}/deploy?${p}`); $('dp-cmds').innerHTML = `<div style="display:flex;flex-direction:column;gap:8px">${codeBox(s2.upgrade_command)}${codeBox(s2.restart_command)}</div>`; } catch (e) { $('dp-cmds').innerHTML = `<div class="callout bad">${ic('alert')}<span>${esc(e.message)}</span></div>`; } };
  let t; $('dp-root').oninput = () => { clearTimeout(t); t = setTimeout(() => { st.root = $('dp-root').value.trim(); cmds(); }, 400); };
  $('dp-cloud').onclick = () => { st.cloud = !st.cloud; $('dp-cloud').classList.toggle('on', st.cloud); cmds(); };
  $('dp-auto').onclick = () => { st.auto = !st.auto; $('dp-auto').classList.toggle('on', st.auto); cmds(); };
  $('dp-save').onclick = async () => { try { await api('POST', `/api/v1/hub/nodes/${encodeURIComponent(nid)}/deploy`, { description: $('dp-desc').value }); toast('已保存'); } catch (e) { fail(e); } };
  $('dp-recon').onclick = async () => { try { await api('POST', `/api/v1/hub/nodes/${encodeURIComponent(nid)}/deploy`, { remote_action: 'reconnect_ssh', ssh_command: $('dp-ssh').value.trim(), ssh_password: $('dp-pass').value, remote_port: spec.port }); toast('隧道已重连'); closeModal(); refreshAfterNodeChange(); } catch (e) { fail(e); } };
  const remote = async (action) => {
    if (!await confirmBox({ title: action === 'upgrade' ? `远程升级 ${esc(nid)}？` : `远程重启 ${esc(nid)}？`, body: `<div class="callout warn">${ic('alert')}<span>节点守护进程会重启约 10 秒。在跑的实验进程不受影响，调度在重启后恢复。</span></div>`, ok: action === 'upgrade' ? '升级' : '重启' })) { ACT.deploy(el); return; }
    const mm = openModal({ title: `${action === 'upgrade' ? '升级' : '重启'} ${esc(nid)}`, body: '<div class="faint">正在通过 SSH 执行，最长 2 分钟…</div>' });
    try { const r = await api('POST', `/api/v1/hub/nodes/${encodeURIComponent(nid)}/deploy`, { remote_action: action, root_dir: st.root, cloud_container: st.cloud, auto_start: st.auto, description: $('dp-desc') ? $('dp-desc').value : undefined });
      qs('.mb', mm).innerHTML = `<div class="callout ok">${ic('check')}<span>执行完成</span></div><div class="code" style="max-height:50vh;overflow:auto">${esc(r.execution.stdout)}${r.execution.stderr ? `\n<span class="e">${esc(r.execution.stderr)}</span>` : ''}</div>`;
    } catch (e) { qs('.mb', mm).innerHTML = `<div class="callout bad">${ic('alert')}<span class="mono" style="white-space:pre-wrap">${esc(e.message)}</span></div>`; }
  };
  if ($('dp-upgrade')) { $('dp-upgrade').onclick = () => remote('upgrade'); $('dp-restart').onclick = () => remote('restart'); }
  cmds();
};
