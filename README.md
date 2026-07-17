# Agent Harness

从零搭建的生产级 Agent 底座（Python），还原《Agent = 模型 + Harness》一文的 20 个核心机制。

模型服务：MiniMax-M3（Anthropic 兼容 API），回退 MiniMax-M2.7。运行时：Python 3.11.9（`.venv`）。
产品名称：**GuangDian Code v1.1**。

## 架构总览

```
用户输入
  │
  ▼
┌──────────────────────────────────────────────────┐
│  Agent Loop (run_turn)                           │
│  ┌──────────┐  ┌──────────┐  ┌───────────────┐  │
│  │ Prompt 组装 │→│ 模型调用   │→│ 工具调度       │  │
│  └──────────┘  └────┬─────┘  └───────┬───────┘  │
│                     │ model 回复       │ tool_use   │
│                     ▼                ▼           │
│              ┌────────────┐  ┌──────────────┐    │
│              │ 结果回填     │←│ 权限检查      │    │
│              └────────────┘  └──────────────┘    │
│                     │                            │
│        ┌────────────┼────────────┐               │
│        ▼            ▼            ▼               │
│   ┌─────────┐ ┌──────────┐ ┌──────────┐          │
│   │ 内置工具  │ │ MCP 工具池 │ │ Sub-Agent │          │
│   └─────────┘ └──────────┘ └──────────┘          │
│        │            │            │               │
│        ▼            ▼            ▼               │
│   ┌─────────────────────────────────────┐        │
│   │        共享 _REGISTRY 工具注册表      │        │
│   └─────────────────────────────────────┘        │
│                   │                              │
│     ┌─────────────┼─────────────┐                │
│     ▼             ▼             ▼                │
│  ┌──────┐  ┌───────────┐  ┌──────────┐          │
│  │ Hook │  │ Permission │  │ Recovery │          │
│  └──────┘  └───────────┘  └──────────┘          │
└──────────────────────────────────────────────────┘
```

### 20 个机制（分 5 个阶段）

| 阶段 | 机制 | 对应模块 |
|------|------|---------|
| A (1-5) | Agent Loop、文件工具、只读并发、上下文压缩（截断/snippet/微摘要）、错误恢复 | `loop.py`, `tools/builtin.py`, `compression.py`, `recovery.py` |
| B (6-9) | 权限三层（黑名单/规则/会话记忆）、Todo 管理、Background Task、Hook 扩展 | `permissions.py`, `todo.py`, `background.py`, `hooks.py` |
| C (10-12) | Sub-Agent 隔离、TaskGraph（SQLite）、Cron 定时任务 | `subagent.py`, `task_graph.py`, `cron.py` |
| D (13-17) | Worktree 隔离、Team Member、Message Bus、记忆系统（FTS5）、Prompt 组装器 | `worktree.py`, `team.py`, `message_bus.py`, `memory.py`, `prompt.py` |
| E (18-20) | Skill Manifest、MCP Tool Pool、端到端集成验证 | `skill_manifest.py`, `mcp_pool.py` |

## 快速开始

### 1. 环境准备

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install anthropic pydantic python-dotenv croniter fastmcp pytest
```

### 2. 配置模型

在项目根目录创建 `.env`：

```ini
ANTHROPIC_API_KEY=你的密钥
ANTHROPIC_BASE_URL=https://api.minimaxi.com/anthropic
ANTHROPIC_DEFAULT_MODEL=MiniMax-M3
ANTHROPIC_FALLBACK_MODEL=MiniMax-M2.7
```

### 3. 启动 REPL

```powershell
.\.venv\Scripts\python.exe -m agent_harness
```

启动后显示蓝色边框欢迎界面，包含产品名称、模型、工作目录、MCP/Skill 统计信息：

```
╭── GuangDian Code v1.1 ────────────────╮
│           │ Tips for getting started    │
│  (\__/)   │   /scheduler  cron jobs     │
│  > o <    │   Ctrl+C      exit          │
│  > w \    │ ─────────────────────────── │
│ (_/  \_)  │ Environment                 │
│           │   Builtin Tools: 15         │
│ Welcome!  │   MCP Servers: 3 (30 tools) │
│ MiniMax-M3│   Skills: 4 loaded          │
│ ...Harness│                             │
╰──────────────────────────────────────╯

────────────────────────────────────
❯ 读取 AGENTS.md 并总结前三条 Coding Rules
────────────────────────────────────
```

输入消息后，模型自主选择工具、执行、回填结果。模型正文满亮度显示，思考过程（`»`）和工具调用（`→`、`✓`/`✗`）以灰色 dim 降级展示，主次分明。

## 运行模式

### 交互模式（默认）

```powershell
python -m agent_harness
```

REPL 循环：欢迎界面 → 输入消息（上下蓝色分隔线 + `❯`）→ 模型调用工具 → 流式输出回复 → 下一个输入框。输入 `/scheduler` 管理定时任务。

### Cron 定时模式

```powershell
python -m agent_harness --cron
```

无人值守：每 60 秒检查 `.agent_cron.json` 中到期的任务，自动用 `run_turn` 执行。

## 内置工具

| 工具 | 类型 | 说明 |
|------|------|------|
| `read_file` | 只读 | 读取文件内容，支持 `max_lines` 截断 |
| `glob` | 只读 | 按 pattern 匹配文件路径 |
| `grep` | 只读 | 正则搜索文件内容 |
| `write_file` | 写入 | 创建/覆盖文件 |
| `edit_file` | 写入 | 精确字符串替换 |
| `bash` | 执行 | 运行命令，支持 `timeout` 和 `background` |
| `create_task` | 写入 | 在 TaskGraph 中创建任务 |
| `get_tasks` | 只读 | 查看任务列表 |
| `complete_task` | 写入 | 标记任务完成 |
| `spawn_subagent` | 写入 | 派发隔离 Sub-Agent 执行子任务 |
| `add_teammate` | 写入 | 添加 Team Member（独立 worktree + drain 循环） |
| `send_message_to_teammate` | 写入 | Agent 间结构化消息（request/response） |
| `load_skill` | 只读 | 按需加载 Skill 的 SKILL.md 全文 |

只读工具并发执行，写入工具串行执行并经过权限检查。

## 权限系统

三层防线，所有工具调用（含 MCP）统一经过：

1. **黑名单** — 硬编码拦截危险操作：`rm -rf /`、`DROP TABLE`、`fork bomb`、`del /f /s /q` 等，不可绕过。
2. **上下文规则** — 可扩展的 `PermissionRule` 列表：
   - 写入 workspace 外的文件 → 询问
   - 写入系统目录（`C:\Windows`、`/etc` 等）→ 拒绝
   - bash 执行 `UPDATE`/`DELETE` SQL → 询问
3. **会话记忆** — 用户批准过的（工具, 路径）组合自动放行，同目录下不再重复询问。

扩展方式：往 `permissions.context_rules` 追加规则即可。

## Skill Manifest

在 `workspace_root/.agent_skills/` 下放置标准 skill 目录：

```
.agent_skills/
  code-review/
    SKILL.md
  deploy/
    SKILL.md
```

每个 `SKILL.md` 带 YAML front-matter：

```markdown
---
name: code-review
description: 审查代码变更，报告 bug 和风险
---
（正文：skill 的完整指令）
```

- 启动时自动扫描，已注册的 skill 以 `- name: description` 清单注入 system prompt。
- 无 skill 时不注入该段，不消耗 context。
- 模型判断需要某个 skill 时，调用 `load_skill` 工具加载全文 + 目录绝对路径，可通过 `read_file`/`glob`/`grep` 访问 skill 内的 bundled resources。
- 每轮 `assemble_system_prompt` 实时重扫描目录，新增的 skill 立即可见，无需重启。

## MCP Tool Pool

通过 `.agent_mcp.json`（项目根目录，已 gitignore）接入外部 MCP server：

```json
{
  "mcpServers": {
    "web-reader": {
      "type": "http",
      "url": "https://open.bigmodel.cn/api/mcp/web_reader/mcp",
      "headers": {"Authorization": "Bearer YOUR_TOKEN"}
    },
    "filesystem": {
      "type": "stdio",
      "command": "cmd",
      "args": ["/c", "npx", "-y", "@modelcontextprotocol/server-filesystem", "C:/Users/你/Desktop"],
      "env": {}
    }
  }
}
```

| 传输类型 | 适用场景 | 关键字段 |
|---------|---------|---------|
| `http` | 远程 HTTP MCP server（streamable-http） | `url`, `headers` |
| `stdio` | 本地 stdio MCP server（npx / 子进程） | `command`, `args`, `env` |

行为特性：

- **命名空间**：每个工具注册为 `server_name__tool_name`，和内置工具共享同一个 `_REGISTRY`，不存在命名冲突。
- **来源标注**：description 前缀 `[来自 server_name]`，让模型从工具名感知来源。
- **异常隔离**：某个 server 连不上时返回 0 个工具，不影响其他 server 注册。
- **权限复用**：MCP 工具一律 `readonly=False`（side-effect），走现有的三层权限检查 + 串行执行路径。黑名单扫描覆盖所有参数值。
- **Sub-Agent / Team Member 兼容**：MCP 工具自动出现在子 Agent 的工具集中，不被 `exclude` 逻辑排除。
- **生命周期**：启动时 `register_server` 建连 + 发现工具；退出时（`SessionEnd` hook / `__main__` finally）`shutdown()` 关闭所有连接 + 停止 event loop 线程。
- **错误处理**：MCP 调用异常时，服务端错误信息原样返回给模型（不冒泡到 recovery 重试），模型可据此调整。

没有 `.agent_mcp.json` 时启动正常，不报错。

## 多 Agent 协作

### Sub-Agent（隔离执行）

模型调用 `spawn_subagent(task="...")` 派发一个隔离 Sub-Agent。Sub-Agent 拥有独立的 `messages` 列表和 `agent_id`，但共享同一 `ctx`（含工具、权限、TaskGraph）。执行完毕后结果回传父 Agent。

### Team Member（并行协作）

`add_teammate(role="reviewer", initial_task="...")` 创建一个 Team Member：
- 独立 worktree（git worktree 隔离）
- 独立 event loop / drain 循环
- 通过 Message Bus 与主 Agent 交换结构化消息

Team Member 的工具集自动排除 `spawn_subagent` 和 `add_teammate`（防止无限递归），但保留所有 MCP 工具。

## 记忆系统

- 会话结束时（`SessionEnd` hook）自动触发记忆提取。
- 关键词筛测（`最终原因`、`结论`、`解决方案` 等）判断是否值得记忆，纯字符串匹配，不调用模型。
- SQLite FTS5 + trigram 分词存储，BM25 排序检索。
- 检索结果作为 PromptSection 注入 system prompt。

## 上下文压缩

三层密度管理，在每次模型调用前由 `auto_compact` 执行：

| 层 | 触发阈值 | 行为 |
|----|---------|------|
| 截断 | 单条 tool_result > 10000 token | 截断尾部，附加 `[已截断]` 提示 |
| Snippet | context 达 50% | 旧 tool_result 替换为占位符 |
| 微摘要 | context 达 75% | 模型摘要旧历史 |

## 定时任务（Cron）

```powershell
# REPL 中输入 /scheduler 进入管理界面
you > /scheduler

scheduler> add
cron expression: 0 9 * * *
task description: 每天早上检查 PR 状态
```

或直接编辑 `.agent_cron.json`（已 gitignore），`--cron` 模式下自动 `sync_from_config`。

Cron 模式下权限自动降级：所有 `ask` 规则变为 `deny`（无人值守时不需要交互确认）。

## 测试

```powershell
# 全量回归（默认排除 slow）
$env:PYTHONIOENCODING='utf-8'; .\.venv\Scripts\python.exe -m pytest tests/ -q

# 仅运行 slow 冒烟测试（需真实 API key + 网络）
$env:PYTHONIOENCODING='utf-8'; .\.venv\Scripts\python.exe -m pytest tests/ -v -m slow
```

当前：416 passed, 7 deselected。

## 配置文件汇总

| 文件 | 用途 | Git |
|------|------|-----|
| `.env` | API 密钥、模型名、base URL | 忽略 |
| `.agent_mcp.json` | MCP server 配置 | 忽略 |
| `.agent_cron.json` | Cron 定时任务定义 | 忽略 |
| `.agent_tasks.db` | TaskGraph SQLite 数据库 | 忽略 |
| `.agent_skills/` | Skill 目录 | 提交 |
| `.scratch/` | 本地 issue tracker（草稿区） | 忽略 |

## 程序化调用

不用 REPL，直接在代码中调用：

```python
from agent_harness.config import load_config
from agent_harness.loop import run_turn
from agent_harness.permissions import register as register_permissions, reset_session
from agent_harness.tools import builtin  # noqa: F401 -- 注册内置工具
from agent_harness import memory       # noqa: F401 -- 注册 SessionEnd hook
from agent_harness import subagent     # noqa: F401 -- 注册 spawn_subagent
from agent_harness import skill_manifest  # noqa: F401 -- 注册 load_skill + prompt section

reset_session()
register_permissions()
ctx = load_config()

messages = [{"role": "user", "content": "读取 README.md 并总结"}]
rounds = run_turn(ctx, messages)

print(f"跑了 {rounds} 轮")

# 退出时清理 MCP 连接
if ctx.mcp_pool:
    ctx.mcp_pool.shutdown()
```

`run_turn` 会修改传入的 `messages` 列表（追加 assistant 回复和 tool_result），调用后可直接读取。

## 目录结构

```
agent_harness/
  __main__.py        # CLI 入口（REPL + cron 模式）
  loop.py            # Agent Loop 核心循环
  config.py          # .env 加载 + SessionContext 构建 + MCP 加载
  prompt.py          # PromptSection 组装器
  compression.py     # 三层上下文压缩
  recovery.py        # 模型调用重试 + 工具错误恢复
  permissions.py     # 三层权限系统
  hooks.py           # Hook 注册与触发
  todo.py            # Todo 管理
  background.py      # Background Task 执行器
  task_graph.py      # TaskGraph（SQLite）
  cron.py            # Cron 定时调度
  subagent.py        # Sub-Agent 隔离执行
  team.py            # Team Member 并行协作
  team_message.py    # Agent 间消息工具
  message_bus.py     # Message Bus（SQLite）
  memory.py          # 跨会话记忆（FTS5）
  worktree.py        # Git Worktree 隔离（自动探测 main/master/trunk 主分支）
  skill_manifest.py  # Skill 发现 + 按需加载
  mcp_pool.py        # MCP Tool Pool（外部工具接入）
  tools/
    __init__.py      # @tool 装饰器 + _REGISTRY + register_external_tool
    builtin.py       # 内置工具实现
tests/
  test_*.py          # 单元测试 + 集成测试 + slow 冒烟测试
docs/
  adr/               # 架构决策记录
  agents/            # Agent 工作流文档
```

## 设计文档

- [ADR 0001](docs/adr/0001-hook-mounted-extensions.md) — Hook 挂载扩展
- [ADR 0002](docs/adr/0002-per-task-worktree-isolation.md) — Worktree 隔离
- [ADR 0003](docs/adr/0003-async-bridge-for-mcp-via-event-loop-thread.md) — MCP 异步桥接
- [ADR 0004](docs/adr/0004-mcp-tools-share-registry-with-builtin-tools.md) — MCP 共享 Registry

## 许可证

本项目用于学习和研究 Agent 底座架构。
