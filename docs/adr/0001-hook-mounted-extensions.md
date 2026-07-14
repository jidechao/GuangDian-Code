# 权限与扩展挂载于 Hook 系统，不侵入主循环

权限检查、日志、监控、自动提交等横切需求，全部作为 PreToolUse / PostToolUse / UserPromptSubmit / Stop 钩子实现。主循环里只有 trigger_hooks() 调用点，不知道也不关心具体规则。

## 考虑的替代方案

文章《Agent = 模型 + Harness》的叙事顺序是先在循环里硬编码 if-else 权限检查，后面 Hooks 关卡再重构为钩子。我们已知终点，先写再搬浪费一次改动且有漏迁风险。

直接在循环里加 if tool_name == "write_file": check_permission(...) 的写法简单直接，但每加一个横切需求（日志、监控、去重检测）都要改循环，最终循环变成条件分支的大杂烩。

## 选择理由

文章核心设计理念——"工具是纯增量的、权限是独立的钩子、扩展不碰主循环"——正是这个决策的依据。权限是第一个挂在 PreToolUse 上的钩子，验证 Hook 系统设计是否成立。PreToolUse 钩子的返回值有"阻止执行"的干预能力（{"block": True}），这是它区别于纯观察型 callback 的关键。

后续 Phase B 至 E 的每个新机制（todo 过期提醒、记忆注入、自动压缩触发）都能在现有 Hook 事件里找到挂载点，不需要改循环。
