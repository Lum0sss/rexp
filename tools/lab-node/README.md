# 实验室新算力节点标准化接入指南

本目录提供面向 Linux 多用户 GPU/NPU 服务器的标准化一键接入脚本 `install-lab-node.sh`。

## 接入一台新服务器的步骤

1. **确认前提**：
   - Linux 宿主机，已装好 GPU/NPU 驱动（`nvidia-smi` / `npu-smi` / `mthreads-gmi`）与 `python3-venv`；
   - 实验室成员已有各自独立的 Linux 账号（全集群用户名一致）；
   - 如挂载了实验室 NAS，确认挂载路径（如 `/mnt/nas/models`）已就绪。

2. **以 root 执行安装与初始化**：
   ```bash
   sudo bash tools/lab-node/install-lab-node.sh \
     --node-id gpu-server-02 \
     --host 10.0.0.12 --port 8787 --allow-http \
     --shared-root nas_models=/mnt/nas/models \
     --shared-root nas_datasets=/mnt/nas/datasets
   ```
   - 跨公网或非受控网络请使用 `--tls-cert ... --tls-key ...` 替代 `--allow-http`；
   - 默认不自动开启开机自启，也不自动拉起调度器；如需启用可显式加 `--enable-boot` / `--start-scheduler`；
   - 离线或内部验收环境可通过 `--package /path/to/rexprun-*.whl` 指定本地 wheel。

3. **获取节点注册信息**：
   - 脚本验证节点健康后，会在 `/srv/rexp-lab/.platform/node-registration.json`（仅 root 可读 `0600`）写入 `node_instance_id` 和一次性 Bearer 凭据，由管理员登记到中央控制面；
   - 成员通过自己的 SSH 账号执行一次即可接入本机 broker：
     ```bash
     /opt/rexp-lab/runtime/bin/rexp lab connect --socket /run/rexp-lab-node/control.sock
     /opt/rexp-lab/runtime/bin/rexp lab info
     ```

4. **日常运维**：
   - 查看服务：`sudo systemctl status rexp-lab-node`
   - 优雅停止：`sudo systemctl stop rexp-lab-node`（`SIGTERM` 会先请求在跑实验保存 checkpoint 再退出）
   - 轮换凭据：`sudo PLATFORM_ROOT=/srv/rexp-lab /opt/rexp-lab/runtime/bin/rexp api rotate-token`
   - 增删 NAS 挂载路径：`sudo PLATFORM_ROOT=/srv/rexp-lab /opt/rexp-lab/runtime/bin/rexp api storage-add <name> --path <abs_path>`
