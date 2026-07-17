# MCP 工具注册到全局 _REGISTRY，与 @tool 工具完全平等

MCP Tool Pool 发现的外部工具注册到 `agent_harness.tools._REGISTRY`（经 `register_external_tool` 入口），和 `@tool` 装饰器注册的内置工具共享同一个 registry。不建立独立的 MCP schema 列表或 handler map。

## 考虑的替代方案

**MCPToolPool 独立维护自己的 schema 列表和 handler map**：`get_schemas()` 时合并 `_REGISTRY` 的 schema + MCPToolPool 的 schema。代价：两处要合并、两处要过滤 exclude、两处要查 readonly——全是重复逻辑。Sub-Agent / Team Member 的 exclude 要改两个地方。loop.py 的 `is_readonly` 和 `get_handler` 要感知 MCPToolPool 的存在，破坏了"loop 不知道工具有哪些"的隔离。

**全局 `EXTERNAL_SCHEMAS` 列表 + `EXTERNAL_HANDLERS` dict**：改造 `get_schemas` / `get_handler` / `is_readonly` 同时查 `_REGISTRY` 和外部列表。介于上述两者之间，仍是两套数据源，仍要改三处查询函数。

## 选择理由

_REGISTRY 的数据结构已经是 `{handler, schema, readonly}`——MCP 工具 handler 虽是闭包不是 Python 函数，但存进 dict 里没有区别。`@tool` 装饰器只是注册的入口之一，不是唯一入口。加一个 `register_external_tool(name, schema, handler, readonly)` 函数直接往 `_REGISTRY` 塞 dict 即可。

零重复：`get_schemas(exclude)`、`get_handler(name)`、`is_readonly(name)` 全部直接可用，不改。Sub-Agent 的 `exclude="spawn_subagent"` 和 Team Member 的 `exclude={'spawn_subagent', 'add_teammate'}` 自动覆盖 MCP 工具名——如果一个 MCP 工具叫 `filesystem__write_file`，要排除它只需加进 exclude set。loop.py 完全不感知 MCP 的存在，保持 Agent Loop 是系统最稳定的部分不随功能增加而改动。

命名空间化（`server_name__tool_name`）保证 MCP 工具名和内置工具名不冲突。MCP 工具一律标 `readonly=False`（side-effect），走串行执行 + 权限检查路径，和内置 side-effect 工具行为一致。
