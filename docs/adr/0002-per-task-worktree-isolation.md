# 每个 Task 独立 Git Worktree 实现文件隔离

Phase D 的 Team Member 在执行每个认领到的 Task 时，为其创建独立的 git worktree（从 main 分叉），执行完成后合并回 main 并清理。任务失败或合并冲突时不清理 worktree 和分支，保留为"犯罪现场"供人工检查。

## 考虑的替代方案

**Per-worker worktree**：每个 Team Member 生命周期内使用同一个 worktree。但同一 Worker 认领的多个 task 的改动会累积污染，且无法保证 task 粒度的文件隔离。

**无 worktree（直接在主 workspace 下工作）**：多个 Worker 同时写同一份文件时，消息协作和任务认领机制无法防止文件层面的竞争写，必然产生冲突。

**合并冲突时自动 abort 或自动解决**：abort 会丢失冲突标记，让人工检查困惑"到底改了什么"；自动解决在 Phase D 没有可靠依据（需要模型参与，但 Worker 完成任务后就退出了）。

## 选择理由

Per-task worktree 保证不同 task 的文件操作在物理上不可能互相覆盖，与 Phase A 的权限规则（write-outside-ask）天然联动——workspace_root 指向 worktree 后，权限系统自动把写入限制在 worktree 内，不需要额外加锁逻辑。

从 main 分叉 + 完成后合并回 main 是最简单的线性流程。TaskGraph 的 blocked_by 保证有文件依赖的 task 按顺序执行——前序 task 合并回 main 之后，后序 task 从 main 分叉时能拿到前者的改动。

合并冲突时不自动处理而是保留现场，是诚实的做法：两个无依赖的 task 修改同一文件，合并冲突是正确行为而非 bug。冲突输出写入 mark_failed 的 error 信息，人工或主 Agent 拿到后可以手动介入。

TaskGraph 启动时自动归还所有 in_progress 的 task（重置为 pending），保证进程崩溃后不会留下永远卡住的 task。worktree 文件和分支不自动清理，保留为犯罪现场。
