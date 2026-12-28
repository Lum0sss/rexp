# REXP Central Hub 生产部署指南

本目录提供将 **REXP Central Hub**（中央控制面 + 内嵌轻量化 Web UI）一键部署到独立 Linux 管理服务器的脚本 `install-lab-hub.sh`。

> Central Hub 无需 GPU，任意一台 1 核 1G 的 Linux 小主机、虚拟机或 WSL 即可运行。

## 一键部署

```bash
sudo bash tools/lab-hub/install-lab-hub.sh \
  --admin labadmin \
  --admin-password "请改为强密码" \
  --host 0.0.0.0 --port 8800 --allow-http
```

### 可选参数
- 跨公网暴露请使用 `--tls-cert <cert.pem> --tls-key <key.pem>`（或前置 Nginx/Caddy HTTPS 反代），替代 `--allow-http`。
- 如需定时备份，可追加 `--nas-backup-dir <备份目录>`：自动注册 `systemd timer`，每天 03:30 通过 SQLite 在线备份 API 导出快照（默认保留最近 14 份）；`hub.db` 本体始终保存在本机盘 `/var/lib/rexp-hub/hub.db`。
- 服务配置了 `Restart=always`，异常退出 3 秒内自动拉起；且 Hub 重启期间不会影响任何算力节点上正在运行的实验。

## 日常运维

```bash
sudo systemctl status rexp-lab-hub
sudo journalctl -u rexp-lab-hub -f
sudo systemctl list-timers rexp-lab-hub-backup.timer
```

## 多用户 Slurm 提交提权配置（需管理员确认后手动执行）

开启 `forward-auth` 多用户登录后，Hub 进程默认以普通系统用户（如 `arc`）运行，Slurm 按提交者的真实数字 UID 调度计算节点进程。为使成员作业具备各自 `0750` 目录读写权限且不授予 Hub `root` 权限，请在 **Hub 所在主机** 经管理员确认后按以下步骤配置：

1. **配置最小权限 sudoers**（新建 `/etc/sudoers.d/rexp-lab-hub`，权限 `0440`）：
   ```sudoers
   arc ALL=(ALL, !root) NOPASSWD: SETENV: /usr/bin/sbatch, /usr/bin/scancel, /usr/bin/scontrol
   ```
   > 仅允许 `arc` 以**非 `root`** 用户身份执行 `sbatch`、`scancel` 与 `scontrol`（排队作业修改）。

2. **在 Hub 主机创建占位账号（与计算节点 UID 对齐，推荐 `2000+` 避开系统账号）**：
   ```bash
   # 例：为 UID=2001 的成员创建无家目录、禁止登录的占位号
   sudo useradd -M -s /usr/sbin/nologin -u 2001 rexp_u2001
   ```
   - 也可以在 Web UI **「插件与节点 → 用户与节点 UID 绑定」** 中点击 **「探测 UID」** 自动查出节点 UID 并复制对应的 `useradd` 命令；
   - （可选）若后续希望由管理员在 Web UI 一键创建占位号，可在确认安全后另行部署受限包装脚本 `/usr/local/sbin/rexp-ensure-uid`（仅放行 `UID >= 2000` 且拒绝已存在非占位号），并在 sudoers 中单独放行该脚本，**切勿直接向 `arc` 放行无约束的 `useradd`**。
