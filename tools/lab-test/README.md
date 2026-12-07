# 内部多人测试节点安装包

仅供内部验收，不上传 PyPI，不更新现有平台。程序安装到 `/opt/rexp-lab-test`，数据放 `/srv/rexp-lab-test`，节点 API 监听 `127.0.0.1:18787`，另建 `rexp-test-a` 和 `rexp-test-b`。账号无密码、无 sudo；实验运行时下降到提交者的 Linux 身份。不要将成员可写的环境用于 root 平台服务。

包中包含内部 wheel、SHA-256 校验表、安装脚本。本地先验证 wheel，再将该内部包交给部署管理员；若原先约定禁止 SSH 上传包，需要用户明确同意本次内部测试的例外，不能自行上传。本包不是对线上版本的更新。

管理员检查 `install-node.sh` 后，在 Ubuntu 解压目录执行：

```bash
sudo bash ./install-node.sh
```

依赖从 PyPI 安装，平台本体使用旁边的内部 wheel。需要系统 Python 的 venv/pip 支持；失败时检查输出后处理，脚本不会自动安装系统软件。已有同名目录、账号或占用端口时会退出，避免覆盖；中途失败后保留现场，不自动删除账号/数据，不要盲目重复执行。

服务启动后不启动调度器、不设置开机自启。中央 Web 通过 SSH 隧道连接 API，管理员在网页配置该节点后手动启动测试调度器。节点管理凭据仅保存在 `/srv/rexp-lab-test/.platform/web-connection.json`，由部署管理员在本机查看后写入 Web 后端；不要发到对话或公开文件里。

成员命令使用独立绝对入口，例如：

```bash
sudo -u rexp-test-a env REXP_LAB_SOCKET=/run/rexp-lab-test/control.sock /opt/rexp-lab-test/runtime/bin/rexp lab info
```

不修改原用户的 PATH、`~/.rexp`、命令链接、实验目录和软件环境。两个调度器不协调设备，测试 GPU 实验期间原平台不要同时派发任务。CPU、GPU 实验和权限测试由后续验收执行，不把 API 健康检查当成 GPU 多用户测试完成。

停止测试服务：`sudo systemctl stop rexp-lab-test.service`。这会中断此测试节点的 API/broker 及所属进程，先暂停测试实验。原平台不受此命令影响。清理账号和数据前应单独核对，不自动删除。
