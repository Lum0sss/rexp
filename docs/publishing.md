# 发布与安装（公共分发）

平台以两个 PyPI 包发布，一个仓库、两个分发物：

| 包 | 安装场景 | 内容 | 依赖 |

> PyPI/npm 上 `rexp` 已被占用，发行名采用 `rexp-server` + `rexp-client` 配对；代码 import 包仍为 `rexp`。
|---|---|---|---|
| `rexp-server` | 跑实验的机器（服务端） | 平台完整功能 + 本地 CLI（`lab`）+ HTTP API + 客户端薄封装 | pyyaml/pydantic/typer/rich + `rexp-client` |
| `rexp-client` | 不跑实验的机器（MacBook/Agent） | 轻量远程客户端 CLI（`rexp-client`）+ MCP Server | mcp + pyyaml |

`rexp-server` 依赖 `rexp-client`：装服务端 = 服务端 + 客户端 + MCP 全功能；
`rexp-client` 自带 MCP SDK，Agent 装完即可用 `rexp-client mcp`。

## 本机构建

```bash
pip install build
python -m build                      # 生成 rexp 的 sdist/wheel（仓库根）
python -m build ./client             # 生成 rexp-client 的 sdist/wheel
```

## 通过 GitHub 发布（推荐）

仓库内置 GitHub Actions，push 代码后即可自动构建并发布，不需要本机 twine。

1. 在 GitHub 创建仓库（公开或私有均可），把本仓库推上去：

   ```bash
   git remote add origin https://github.com/<你的账号>/<仓库名>.git
   git push -u origin master
   ```

2. 生成 PyPI API Token：
   - PyPI → Account settings → API tokens → Add API token（scope 可选"整个账号"或仅两个项目）；
   - TestPyPI 同样生成一个（可选）。

3. 把 Token 加到仓库 Secrets（Settings → Secrets and variables → Actions）：
   - `PYPI_TOKEN`（发布到正式 PyPI）
   - `TEST_PYPI_TOKEN`（发布到 TestPyPI，可选）

4. 发布方式二选一：
   - **打标签自动发布**：`git tag v0.1.0 && git push --tags` → workflow 自动构建两个包并发布到 PyPI；
   - **手动触发**：Actions → Publish to PyPI → Run workflow → target 选 `testpypi` 或 `pypi`。

5. 版本管理：服务端与客户端可独立发版。修改服务端时更新根 `pyproject.toml` 与
   `rexp/version.py`；修改客户端时更新 `client/pyproject.toml`。若服务端需要新版客户端，
   同步提高 `rexp-client` 依赖下限。发布后建议补一个 git tag 对齐。

> CI（`python -m unittest`）也会在每个 push/PR 上自动运行。

> 远程访问：HTTP API 基于 TCP，兼容 UU 等仅支持 TCP 端口映射的工具（服务端绑 0.0.0.0，
> 客户端使用映射后的公网地址）。

## 发布（PyPI）

```bash
pip install twine
twine upload dist/*                  # 仓库根的 dist
twine upload client/dist/*           # client 的 dist
```

（走 GitHub Actions 后，本机 twine 步骤不再需要。）

## 用户安装

```bash
pip install rexp-server      # 服务端/完整平台（自动带客户端 + MCP）
pip install rexp-client      # 仅远程客户端 + MCP（MacBook / Agent）
```

`rexp-server` 直接依赖 `rexp-client`，无需 extra；`rexp-client` 自带 MCP SDK。

## 配置全部用户化（无写死信息）

- 平台根目录：`lab init --root <dir>` 或环境变量 `PLATFORM_ROOT`
- 服务端 host/port：`lab init --host/--port`，运行期 `lab server set-host/set-port`；
  本机配置保存在 `~/.rexp/config.yaml`（目录可用 `REXP_HOME` 覆盖）
- 客户端服务端地址：`lab client config set --url http://<host>:<port>`（存 `~/.rexp/client.yaml`，
  可用 `REXP_CLIENT_CONFIG` 覆盖路径）
- 实验环境：`lab node env add <name> --conda-env <env>` 或 `--python <path>`
- 模型/数据集路径：实验 config 中相对 `PLATFORM_ROOT` 或绝对路径
- 节点 schedule、模型加载显存上限等均在配置中设置

## 说明

- 公开发行物不包含个人提示词与个人环境问题记录（见 MANIFEST.in）。
- npm 发布为未来 JS 客户端/UI 的选项，当前 Python 客户端即远程接口。
