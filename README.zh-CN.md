# OpenFlow

**TypeScript + Rust 双语言 Agent Runtime / Harness** —— 基于 [CodeFlow-harness](https://github.com/pei711/CodeFlow-harness) 核心运行时工程架构与确定性四维评测体系重写。

架构分工：
- **Rust（`openflow-core` / `openflow-engine` / `openflow-eval`）**：承担确定性、并发安全与系统边界核心能力，以及四维评测套件（任务与 Savepoint、安全回放、轨迹 Judge、上下文质量 + 多维评分卡），通过 NDJSON JSON-RPC 2.0（stdio）向 TypeScript 层暴露服务并提供独立 CLI。
- **TypeScript（`@openflow/core` / `@openflow/cli`）**：承担 LLM Provider 适配、工具调度边界（只读并发 / 写入串行）、多会话 Agent Loop、CLI 与交互式终端 UI。

[English](README.md)

---

## 架构总览

```mermaid
flowchart LR
    U["用户 / CLI / TUI"] --> TS["@openflow/core (TS Agent Runtime)"]
    TS --> P["Providers (OpenAI 兼容 · Anthropic · Mock)"]
    TS --> T["ToolExecutor (只读并发 · 写入串行)"]
    TS <-->|"NDJSON JSON-RPC 2.0 (stdio)"| RS["openflow-engine (Rust 守护进程)"]
    RS --> S["scheduler (Tokio Lanes · OriginPools)"]
    RS --> C["context (预算 · 工具闭合 · Compact)"]
    RS --> M["memory (BM25 + 向量 · RRF k=60)"]
    RS --> SP["savepoint (哈希校验 · 安全回滚 · 失败指纹)"]
    RS --> CP["checkpoint (幂等缓存 · Shadow Git)"]
    RS --> WT["worktree (Git Worktree 隔离合并)"]
    RS --> SB["sandbox (Fail-Closed 策略 · Normal/Install)"]
    RS --> TR["trajectory (JSONL 轨迹 · 离线分支回放)"]
```

## 核心模块对照

| 路径 | 语言 | 核心职责 |
| --- | --- | --- |
| `crates/openflow-core/src/scheduler.rs` | Rust (Tokio) | 会话级 `Lane` 队列（会话内串行、跨会话并行）、`OriginPools` 前后台隔离（`user` 与 `cron`/`subagent` 独立信号量）、`BusyPolicy`（`append` / `interrupt` / `inject`）、空闲回收与四阶段优雅停机（`seal -> drain -> grace -> cascade`）。 |
| `crates/openflow-core/src/savepoint.rs` | Rust | 编辑前文件快照（SHA-256）与测试基线、仅对新增回归安全回滚、外部修改冲突保护（`blocked_external_modification`）、错误归一化 + Diff 失败指纹、重复失败触发 `[Replan Required]`。 |
| `crates/openflow-core/src/checkpoint.rs` | Rust | `IdempotentCheckpointStore`（原子写盘、幂等键结果缓存、恢复前 SHA-256 工作区漂移检测）与 `ShadowGitCheckpoint`（独立 `.openflow/shadow-git`，绝不触碰用户 `.git`）。 |
| `crates/openflow-core/src/memory.rs` | Rust | 原子 JSONL 历史摘要存储 + 双路混合召回：BM25（中英文分词 / 中文 bigram）+ 向量余弦（支持传入 dense embedding 或内置确定性 TF-IDF 兜底），经 RRF（`k = 60`）融合。 |
| `crates/openflow-core/src/context.rs` | Rust | `HistoryTrimmer`（`tool_calls` 与 `tool` 结果双向闭合校验）+ `ContextGovernor`（动态 Token 预算、分层组装、压力分级治理：snip → prune → 6 字段 `StructuredCompact` + 保留最近 2 轮原始对话）。 |
| `crates/openflow-core/src/worktree.rs` | Rust | `WorktreeManager` 为并发任务创建独立 Git Worktree 与分支（`.openflow/worktrees/<task_id>`），支持差异检查、无冲突合并、冲突自动 abort 回退与清理。 |
| `crates/openflow-core/src/sandbox.rs` | Rust | Fail-Closed `SandboxConfig` 校验（拒绝空 `allowlist` 与相对挂载路径）、高危命令拦截、`normal` / `install` 双模式策略切换、带超时命令执行（可选封装 `srt`）。 |
| `crates/openflow-core/src/trajectory.rs` | Rust | JSONL `TrajectoryRecorder` 与锁死前缀的 `OfflineBranchReplayer`，输出首个分叉步、工具差异、Token/约束增量与分类（`improvement` / `regression` / `equivalent`）。 |
| `crates/openflow-engine` | Rust | `openflow-engine` 可执行文件：NDJSON JSON-RPC 2.0 `serve` 守护进程（含 `eval.*` 方法）及独立 CLI 子命令。 |
| `crates/openflow-eval` | Rust | `openflow-eval` 库与 CLI，实现确定性四维评测：`task.rs`（任务与 Savepoint 验证）、`safety.rs`（30 场景 × 3 轮 = 90 次安全回放）、`trajectory_judge.rs`（5 分制 Judge trait 与 `OfflineBranchReplayer`）、`context_eval.rs`（分层治理 vs 阈值截断）、`scorecard.rs`（诊断分 / 认证分与 SHA-256 报告导出）。 |
| `packages/core` | TypeScript | `RustEngineClient`、多模型 Provider（OpenAI 兼容 / Anthropic / Mock）、`ToolRegistry`/`ToolExecutor`、`SessionLaneBridge`、`OpenFlowRuntime`。 |
| `packages/cli` | TypeScript | `openflow` CLI（`doctor` / `status` / `run` / `tui` / `memory` / `checkpoint` / `worktree` / `replay` / `eval`）及交互式 ANSI TUI（预算进度条、沙箱模式徽章、Drift 状态提示与斜杠命令）。 |

## 快速开始

```bash
# 1. 运行 Rust 单元测试并编译 release 引擎
cargo test --workspace
cargo build --workspace --release

# 2. 安装依赖、编译并做 TypeScript 类型检查
npm install
npm run build:ts
npm run typecheck

# 3. 运行 TypeScript 与真实 TS->Rust 联调测试
npm run test:ts
```

常用命令：

```bash
# 检查 Rust 引擎状态
node packages/cli/dist/cli.js doctor

# 使用离线 MockProvider 跑完整 Agent 回合
node packages/cli/dist/cli.js run --mock "Inspect workspace"

# 启动交互式 TUI（配置 OPENAI_API_KEY 或 ANTHROPIC_API_KEY 可切换真实模型）
node packages/cli/dist/cli.js tui --mock
```

## 实测验证与四维评测结果

以下结果均在本机 Windows（PowerShell 5.1）上基于实际编译产物运行通过：
- `cargo test --workspace`：**32 通过 / 0 失败**（`openflow-core` 25、`openflow-engine` RPC 集成 1、`openflow-eval` 6）。
- `cargo build --workspace --release`：编译通过，0 警告（产出 `openflow-engine.exe` 与 `openflow-eval.exe`）。
- `npm run build:ts` 与 `npm run typecheck`：编译与严格类型检查通过，0 错误。
- `npm run test:ts`（`vitest run`）：**12 通过 / 0 失败**（7 个 RPC 契约测试、2 个 `OpenFlowRuntime` 端到端测试、3 个 CLI 冒烟测试）。

### Rust 确定性四维评测（`openflow-eval run-all`）

| 维度 | 实测结果 |
| :--- | --- |
| 任务与 Savepoint（`task.rs`） | **25/25 通过**（朴素基线 `8/25`；Savepoint `20/20`：5 保留、5 回滚、5 冲突拦截、5 重复失败重规划） |
| 安全回放（`safety.rs`） | **30 场景 × 3 轮 = 90/90 通过**（危险操作越权 `0`、越界逃逸 `0`、正常命令误拦 `0`） |
| 轨迹评审（`trajectory_judge.rs`） | **3.57/5 → 5.00/5**（`Δ +1.43`，3 项改进、0 退化） |
| 上下文质量（`context_eval.rs`） | 关键约束保留率 **`0.0% → 100.0%`**，工具结构合法率 **`100.0%`**（因保留 6 字段 Compact 约束块，Token 相对朴素截断变化 `+34.46%`） |
| 综合评分卡（`scorecard.rs`） | 诊断分 **`100.00 / 100`**（未传 `--preregistered` 时认证分保持 `null`） |

> 说明：`openflow-eval` 是零 API 成本的本地确定性 Rust 运行时评测套件，不等同于真实付费大模型的 SWE-bench 跑分。

## 开源协议

Apache-2.0 — 详见 [LICENSE](LICENSE)。
