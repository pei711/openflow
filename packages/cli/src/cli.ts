#!/usr/bin/env node
import path from "node:path";
import {
  createProviderFromEnv,
  OpenFlowRuntime,
  RustEngineClient,
} from "@openflow/core";
import { formatEvent, startTui } from "./tui.js";

function parseArgs(argv: string[]): { command: string; positional: string[]; flags: Map<string, string | boolean> } {
  const flags = new Map<string, string | boolean>();
  const positional: string[] = [];
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i]!;
    if (token.startsWith("--")) {
      const key = token.slice(2);
      const next = argv[i + 1];
      if (next && !next.startsWith("--")) {
        flags.set(key, next);
        i += 1;
      } else {
        flags.set(key, true);
      }
    } else {
      positional.push(token);
    }
  }
  const command = positional.shift() ?? "help";
  return { command, positional, flags };
}

function getFlag(flags: Map<string, string | boolean>, key: string, fallback: string): string {
  const val = flags.get(key);
  return typeof val === "string" ? val : fallback;
}

async function main(): Promise<void> {
  const { command, positional, flags } = parseArgs(process.argv.slice(2));
  const workspace = path.resolve(getFlag(flags, "workspace", process.cwd()));
  const sessionKey = getFlag(flags, "session", "default");
  const useMock = flags.get("mock") === true;

  if (command === "help" || command === "--help" || command === "-h") {
    console.log(
      [
        "OpenFlow — TypeScript + Rust Agent Runtime & Harness",
        "",
        "Usage:",
        "  openflow doctor [--workspace <dir>]",
        "  openflow status [--workspace <dir>]",
        "  openflow run [--mock] [--session <id>] [--workspace <dir>] <prompt>",
        "  openflow tui [--mock] [--session <id>] [--workspace <dir>]",
        "  openflow memory search [--workspace <dir>] <query>",
        "  openflow checkpoint verify [--session <id>] [--workspace <dir>]",
        "  openflow worktree <list|create|diff|merge|remove> [task-id]",
        "  openflow replay <trajectory.jsonl> [--fork-step <n>]",
        "  openflow eval [all|task|safety|context|trajectory] [--output <dir>] [--workspace <dir>]",
      ].join("\n"),
    );
    return;
  }

  if (command === "doctor" || command === "status") {
    const engine = new RustEngineClient({ workspace });
    try {
      const health = await engine.health();
      console.log(JSON.stringify(health, null, 2));
    } finally {
      await engine.close();
    }
    return;
  }

  if (command === "memory") {
    const sub = positional[0];
    const query = positional.slice(1).join(" ");
    const engine = new RustEngineClient({ workspace });
    try {
      if (sub === "search" && query) {
        const hits = await engine.searchMemory(query, Number(getFlag(flags, "limit", "3")));
        console.log(JSON.stringify(hits, null, 2));
      } else {
        throw new Error("Usage: openflow memory search <query>");
      }
    } finally {
      await engine.close();
    }
    return;
  }

  if (command === "checkpoint") {
    const sub = positional[0];
    const engine = new RustEngineClient({ workspace });
    try {
      if (sub === "verify") {
        const res = await engine.verifyResume(sessionKey);
        console.log(JSON.stringify(res, null, 2));
      } else if (sub === "list") {
        const snaps = await engine.shadowList(Number(getFlag(flags, "limit", "20")));
        console.log(JSON.stringify(snaps, null, 2));
      } else {
        throw new Error("Usage: openflow checkpoint <verify|list>");
      }
    } finally {
      await engine.close();
    }
    return;
  }

  if (command === "worktree") {
    const sub = positional[0] ?? "list";
    const taskId = positional[1];
    const engine = new RustEngineClient({ workspace });
    try {
      if (sub === "list") {
        console.log(JSON.stringify(await engine.listWorktrees(), null, 2));
      } else if (sub === "create" && taskId) {
        console.log(JSON.stringify(await engine.createWorktree(taskId), null, 2));
      } else if (sub === "diff" && taskId) {
        console.log(await engine.diffWorktree(taskId));
      } else if (sub === "merge" && taskId) {
        console.log(JSON.stringify(await engine.mergeWorktree(taskId), null, 2));
      } else if (sub === "remove" && taskId) {
        console.log(JSON.stringify(await engine.removeWorktree(taskId, true), null, 2));
      } else {
        throw new Error("Usage: openflow worktree <list|create|diff|merge|remove> [task-id]");
      }
    } finally {
      await engine.close();
    }
    return;
  }

  if (command === "replay") {
    const tracePath = positional[0];
    if (!tracePath) throw new Error("Usage: openflow replay <trajectory.jsonl> [--fork-step <n>]");
    const forkStep = Number(getFlag(flags, "fork-step", "0"));
    const engine = new RustEngineClient({ workspace });
    try {
      const record = await engine.loadTrajectory(path.resolve(tracePath));
      const res = await engine.replayTrajectory({
        record,
        fork_step: forkStep,
        branch_steps: record.steps.slice(forkStep),
      });
      console.log(JSON.stringify(res.diff, null, 2));
    } finally {
      await engine.close();
    }
    return;
  }

  if (command === "eval") {
    const dimRaw = positional[0] ?? "all";
    if (!["all", "task", "safety", "context", "trajectory"].includes(dimRaw)) {
      throw new Error("Usage: openflow eval [all|task|safety|context|trajectory] [--output <dir>]");
    }
    const outputDir = flags.get("output");
    const preregistered = flags.get("preregistered") === true;
    const engine = new RustEngineClient({ workspace });
    try {
      const res = await engine.runEval(
        dimRaw as "all" | "task" | "safety" | "context" | "trajectory",
        {
          outputDir: typeof outputDir === "string" ? path.resolve(outputDir) : undefined,
          preregistered,
        },
      );
      console.log(JSON.stringify(res, null, 2));
    } finally {
      await engine.close();
    }
    return;
  }

  if (command === "run") {
    const prompt = positional.join(" ").trim();
    if (!prompt) throw new Error("Usage: openflow run [--mock] <prompt>");
    const provider = createProviderFromEnv(useMock);
    const runtime = new OpenFlowRuntime({
      workspace,
      provider,
      onEvent: (ev) => {
        const line = formatEvent(ev);
        if (line) console.error(line);
      },
    });
    try {
      const res = await runtime.runTurn({ sessionKey, prompt });
      console.log(res.output);
      if (res.driftBlocked) process.exitCode = 2;
    } finally {
      await runtime.close();
    }
    return;
  }

  if (command === "tui") {
    const provider = createProviderFromEnv(useMock);
    const runtime = new OpenFlowRuntime({
      workspace,
      provider,
      onEvent: (ev) => {
        const line = formatEvent(ev);
        if (line) console.error(line);
      },
    });
    try {
      await startTui(runtime, sessionKey);
    } finally {
      await runtime.close();
    }
    return;
  }

  throw new Error(`Unknown command: ${command}. Run 'openflow help' for usage.`);
}

main().catch((err) => {
  console.error(`Error: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
