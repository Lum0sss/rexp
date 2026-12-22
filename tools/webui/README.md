# Hub Web UI 源码

Hub 只提供 `rexp/hub/web/index.html` 这一个文件（见 `rexp/hub/http_api.py`），所以样式、脚本和模拟接口都要内联进去。这里是拆开的源码，改完运行：

```bash
python tools/webui/build.py   # 生成 rexp/hub/web/index.html
```

**不要直接改 `rexp/hub/web/index.html`**，下次构建会把它覆盖。

| 文件 | 内容 |
|---|---|
| `src/shell.html` | 页面骨架，构建时 `/*STYLES*/`、`/*MOCK*/`、`/*APP*/` 三处会被替换成对应文件的内容 |
| `src/styles.css` | 浅色和深色两套设计变量，以及全部样式 |
| `src/core.js` | `api()`、会话、路由、弹窗、抽屉、提示条、身份色、MCP / CLI 接入 |
| `src/cluster.js` | 集群页：卡格子、队列、找卡、节点操作 |
| `src/runs.js` | 实验页、实验详情抽屉、各种操作（含调整顺位、优先让位） |
| `src/tune.js` | 参数搜索列表、Tune Studio |
| `src/settings.js` | 通知；节点与成员（节点、接入、成员、操作记录）；配置与升级 |
| `src/mock.js` | 模拟 Hub，路径、字段和业务规则都照后端移植 |
| `src/init.js` | 启动入口 |

## 不启动 Hub 也能看界面

以下两种方式会启用内置的模拟数据：

- 直接用浏览器打开 `rexp/hub/web/index.html`（file:// 方式）；
- 在 Hub 地址后面加 `?mock=1`。

模拟数据只存在于当前页面的内存里，不会请求真实 Hub。正常访问 Hub 时，模拟层不会生效。

## 接口约定

完整对照见 `docs/webui-api-contract.md`。这份文档是从 `rexp/hub/*` 和 `rexp/server/*` 的代码整理出来的。界面没有新增任何接口。后端改了返回字段时，要同时改这里的界面和 `src/mock.js`。

## 旧界面

改版前的界面保留在 `legacy-webui` 分支的 `rexp/hub/web/index.html`。
