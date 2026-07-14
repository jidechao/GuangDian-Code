# Agent Harness

一个工业级智能体底座（Agent Harness），基于"Agent = 模型 + Harness"理念从零构建。Harness 是模型之外的所有工程基础设施——工具、权限、钩子、循环、压缩、记忆等。模型负责"想"，Harness 负责"做"以及"怎么安全地做"。

下面定义本项目的领域术语，供所有 Agent 和文档统一引用。

## Language

**Harness**:
模型之外的完整工程体系——循环、工具系统、权限控制、钩子机制、上下文管理、记忆、任务系统等。不是单个功能，而是支撑 Agent 运行的底座。
_Avoid_: framework, runtime

**Agent Loop**:
驱动模型调用的核心循环。每轮：组装 prompt，调用模型，解析 tool_use，执行工具，回填结果，检查终止条件。是整个系统最稳定的部分，几乎不随功能增加而改动。
_Avoid_: main loop, event loop

**Tool**:
Agent 可以调用的能力单元。每个工具有名称、描述（给模型看）、参数 schema、执行函数、readonly 标记。工具是纯增量——加新工具不改循环。
_Avoid_: function, action

**Readonly Tool**:
没有副作用的工具（read_file、glob、grep）。可以被并发执行。由 @tool(readonly=True) 标记驱动分类。
_Avoid_: query tool, safe tool

**Side-effect Tool**:
有副作用的工具（write_file、edit_file、bash）。必须串行执行，且经过权限检查。
_Avoid_: mutating tool, dangerous tool

**Hook**:
循环关键节点上的事件触发点。外部代码挂载到这些点上，不修改循环本身。事件包括 UserPromptSubmit、PreToolUse（可阻止执行）、PostToolUse、Stop。
_Avoid_: callback, middleware

**Permission Rule**:
检查工具调用是否被允许的规则。分三层：硬黑名单（正则，永不允许）、上下文规则（基于 workspace_root 判断 allow/deny/ask）、会话级记住。作为 PreToolUse 钩子挂载。
_Avoid_: access control, guard

**Session**:
一次连续对话的上下文——从用户启动 Agent 到退出。Session 持有 messages 历史、workspace_root、权限记住列表。一旦结束，会话内的上下文随之消失（跨会话知识由 Memory 系统管理）。
_Avoid_: conversation, context（context 在本项目里特指上下文窗口里的 messages）

**Context**（上下文）:
模型 API 调用时的 messages 历史 + system prompt。有容量上限（context window），超出后需要压缩。和 Session 是不同概念——一个 Session 内的 Context 会随对话增长和压缩而变化。
_Avoid_: 等同于 Session 使用

**workspace_root**:
Agent 操作的文件系统边界。由启动时的当前工作目录决定。工具的所有文件操作都以此为根；权限系统据此判断写入路径是否越界。
_Avoid_: project root, repo root

**Sub-Agent**:
主 Agent 派生的临时、用完即弃的 Agent 实例，拥有独立的 messages 历史。用于处理高细节密度的子任务，完成后只把结论带回来。和 Team Member（常驻、有自己任务队列的 Agent 实例）是不同概念。
_Avoid_: worker, child agent

**Task Graph**:
持久化的任务依赖图。每个 Task 有状态和 blocked_by 依赖关系。支持跨会话、跨重启的长任务管理。get_runnable_tasks 列出当前可被认领的任务。
_Avoid_: job queue, task list

**Skill Manifest**:
技能清单——每个技能一句话描述，完整内容通过 load_skill 工具按需加载。避免把所有知识塞进 system prompt。
_Avoid_: plugin, module

**MCP Tool Pool**:
通过 MCP 协议从外部系统接入的工具池。命名空间化（server_name__tool_name）避免冲突。
_Avoid_: external tools, integration layer
