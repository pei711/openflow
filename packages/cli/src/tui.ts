import readline from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import type { GovernedContext, OpenFlowRuntime, RuntimeEvent, ShellMode } from "@openflow/core";

const C = {
  reset: "\x1b[0m",
  bold: "\x1b[1m",
  dim: "\x1b[2m",
  blue: "\x1b[34m",
  cyan: "\x1b[36m",
  green: "\x1b[32m",
  yellow: "\x1b[33m",
  red: "\x1b[31m",
};

function renderBudgetMeter(used: number, max: number, width = 18): string {
  const ratio = max > 0 ? Math.min(1, used / max) : 0;
  const filled = Math.round(ratio * width);
  const color = ratio > 0.85 ? C.red : ratio > 0.65 ? C.yellow : C.green;
  return `${color}${"█".repeat(filled)}${C.dim}${"░".repeat(width - filled)}${C.reset} ${used}/${max}`;
}

function renderBanner(opts: {
  sessionKey: string;
  workspace: string;
  provider: string;
  model: string;
  mode: ShellMode;
  driftDetected: boolean;
  lastContext: GovernedContext | null;
}): string {
  const modeBadge =
    opts.mode === "install"
      ? `${C.yellow}[INSTALL]${C.reset}`
      : `${C.green}[NORMAL]${C.reset}`;
  const driftBadge = opts.driftDetected
    ? `${C.red}DRIFT!${C.reset}`
    : `${C.green}CLEAN${C.reset}`;
  const meter = opts.lastContext
    ? `${renderBudgetMeter(opts.lastContext.estimated_tokens, opts.lastContext.max_prompt_tokens)} (${opts.lastContext.pressure_stage})`
    : `${C.dim}(idle)${C.reset}`;

  return [
    `${C.blue}╭──────────────────────────────────────────────────────────────────╮${C.reset}`,
    `${C.blue}│${C.reset} ${C.bold}OpenFlow${C.reset} ${C.dim}TS + Rust Agent Runtime${C.reset}              ${modeBadge}  ${driftBadge} ${C.blue}│${C.reset}`,
    `${C.blue}│${C.reset} Session: ${C.cyan}${opts.sessionKey}${C.reset}  Model: ${opts.provider}/${opts.model}`,
    `${C.blue}│${C.reset} Workspace: ${C.dim}${opts.workspace}${C.reset}`,
    `${C.blue}│${C.reset} Context Budget: ${meter}`,
    `${C.blue}╰──────────────────────────────────────────────────────────────────╯${C.reset}`,
    `${C.dim}Commands: /help  /status  /memory <q>  /checkpoint  /mode normal|install  /worktree  /clear  /quit${C.reset}`,
    "",
  ].join("\n");
}

function formatEvent(ev: RuntimeEvent): string | null {
  switch (ev.type) {
    case "drift_detected":
      return `${C.red}[drift]${C.reset} External changes detected: ${ev.driftedFiles.join(", ")}`;
    case "memory_recalled":
      return ev.hits.length > 0
        ? `${C.cyan}[memory]${C.reset} Recalled ${ev.hits.length} RRF summary hit(s)`
        : null;
    case "context_governed":
      return ev.context.pressure_stage !== "normal"
        ? `${C.yellow}[context]${C.reset} Stage=${ev.context.pressure_stage} (${ev.context.estimated_tokens}/${ev.context.max_prompt_tokens} tok)`
        : null;
    case "tool_batch":
      return `${C.dim}[tools:${ev.mode}]${C.reset} ${ev.names.join(", ")}`;
    case "tool_result":
      return `${ev.ok ? C.green : C.red}[tool]${C.reset} ${ev.name}${ev.cached ? " (cached)" : ""}`;
    case "savepoint_rollback":
      return `${C.yellow}[savepoint]${C.reset} ${ev.outcome.status}${ev.outcome.replan_required ? " [REPLAN REQUIRED]" : ""}`;
    case "snapshot_created":
      return `${C.dim}[shadow-git]${C.reset} ${ev.snapshot.commit_id} (${ev.snapshot.changed_files.length} file(s))`;
    default:
      return null;
  }
}

export async function startTui(runtime: OpenFlowRuntime, sessionKey: string): Promise<void> {
  let mode: ShellMode = "normal";
  let lastContext: GovernedContext | null = null;

  const health = await runtime.engine.health();
  mode = health.sandbox_mode;
  const resume = await runtime.engine.verifyResume(sessionKey);

  console.log(
    renderBanner({
      sessionKey,
      workspace: runtime.workspace,
      provider: runtime.provider.name,
      model: runtime.provider.model,
      mode,
      driftDetected: resume.drift_detected,
      lastContext,
    }),
  );

  const rl = readline.createInterface({ input, output });
  try {
    while (true) {
      let line: string;
      try {
        line = (await rl.question(`${C.blue}openflow>${C.reset} `)).trim();
      } catch {
        break;
      }
      if (!line) continue;

      if (line === "/quit" || line === "/exit") {
        break;
      }
      if (line === "/help") {
        console.log(
          [
            "  /status               Show Rust engine & scheduler status",
            "  /memory <query>       Search turn summaries (BM25 + Vector RRF)",
            "  /checkpoint           Verify checkpoint & SHA-256 drift",
            "  /mode normal|install  Switch sandbox shell policy mode",
            "  /worktree             List managed OpenFlow git worktrees",
            "  /clear                Clear local session history",
            "  /quit                 Exit interactive TUI",
          ].join("\n"),
        );
        continue;
      }
      if (line === "/status") {
        const st = await runtime.engine.health();
        console.log(JSON.stringify(st, null, 2));
        continue;
      }
      if (line.startsWith("/memory ")) {
        const q = line.slice("/memory ".length).trim();
        const hits = await runtime.engine.searchMemory(q, 3);
        if (hits.length === 0) {
          console.log(`${C.dim}(no matching memories)${C.reset}`);
        } else {
          for (const h of hits) {
            console.log(`${C.cyan}[rrf=${h.rrf_score.toFixed(4)}]${C.reset} ${h.text}`);
          }
        }
        continue;
      }
      if (line === "/checkpoint") {
        const res = await runtime.engine.verifyResume(sessionKey);
        console.log(JSON.stringify(res, null, 2));
        continue;
      }
      if (line.startsWith("/mode ")) {
        const next = line.slice("/mode ".length).trim();
        if (next === "normal" || next === "install") {
          await runtime.setSandboxMode(next);
          mode = next;
          console.log(`Sandbox mode set to ${mode.toUpperCase()}`);
        } else {
          console.log("Usage: /mode normal|install");
        }
        continue;
      }
      if (line === "/worktree") {
        const list = await runtime.engine.listWorktrees();
        console.log(list.length ? JSON.stringify(list, null, 2) : "(no active worktrees)");
        continue;
      }
      if (line === "/clear") {
        runtime.clearHistory(sessionKey);
        console.log("Cleared session history.");
        continue;
      }

      const res = await runtime.runTurn({ sessionKey, prompt: line });
      const ctx = await runtime.engine.governContext({
        system_rules: "status",
        active_request: "",
        history: runtime.getHistory(sessionKey),
      });
      lastContext = ctx;
      console.log(`\n${res.output}\n`);
      console.log(
        `${C.dim}steps=${res.steps} tokens=${res.totalInputTokens} budget=${renderBudgetMeter(ctx.estimated_tokens, ctx.max_prompt_tokens)}${C.reset}\n`,
      );
    }
  } finally {
    rl.close();
  }
}

export { formatEvent };
