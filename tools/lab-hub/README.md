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
