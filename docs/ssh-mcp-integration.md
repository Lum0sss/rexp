# SSH MCP 集成

当前采用声明式通用 CLI 插件，具体配置与操作以 [Agent 接入指南](agent-mcp.md) 为准。
platform 保持独立发布，通过 rexp skills 提供当前版本说明；SSH MCP 经同一 SSH 连接执行 rexp，
SFTP 负责文件。插件和 SSH 服务器配置保存在 MCP 宿主机个人配置目录。

旧专用 JavaScript 适配器属于历史接入方式，现有 Web 暂时保留独立兼容运行目录。
新 Agent 接入使用 plugin-list / plugin-activate / plugin-skill / plugin-run。
