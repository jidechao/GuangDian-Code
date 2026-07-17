# 后台 Event Loop 线程桥接同步 Harness 与异步 MCP Client

fastmcp 库的 MCP Client 全部是 async API（`async with client:` + `await client.list_tools()` + `await client.call_tool()`）。整个 Agent Harness 从 `run_turn` 到 tool handler 到 `execute_tool_with_recovery` 全链路是同步的。MCP 工具的 handler 是 `_make_handler` 返回的闭包，被同步的 recovery 层调用。本 ADR 记录如何桥接这两个世界。

## 考虑的替代方案

**每次 `asyncio.run()`**：handler 内部 `asyncio.run(client.call_tool(...))`，每次调用创建+销毁一个 event loop。stdio transport 的 MCP server 需要长连接（spawn 子进程、维持 stdio pipe），每次新建 event loop 意味着每次调用都重新连接 server——stdio 模式下等于反复 spawn 子进程，不可接受。HTTP 模式下每次新建 HTTP 会话也不理想。

**整个 Agent Loop 改成 async**：`run_turn` 变成 `async def`，所有 tool handler 变 async，18 个模块、318 个测试全受影响。这是 Phase A-D 全部代码的根本性重构，违反 surgical changes 原则。

## 选择理由

后台 event loop 线程恰好匹配 fastmcp Client 的设计——`Client` 是上下文管理器，期望在连接生命周期内复用。`register_server` 时在 loop 里建立 client 连接，之后所有 `call_tool` 通过 `asyncio.run_coroutine_threadsafe(coro, loop).result()` 复用该连接。

和项目已有模式一致：Phase B 的 BackgroundTaskManager 已经用 daemon 线程做后台执行，event loop 线程是同一思路的延伸。对现有同步架构零侵入——handler 从外面看和其他工具一样是同步函数。

连接生命周期：`register_server` 时立即建连（`async with` 在 loop 线程内维持），SessionContext 退出时（SessionEnd hook 或 finally）关闭所有连接、停止 loop 线程。
