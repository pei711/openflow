import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { RuntimeEvent } from "../src/protocol.js";
import { MockProvider } from "../src/providers.js";
import { OpenFlowRuntime } from "../src/runtime.js";

describe("OpenFlowRuntime end-to-end", () => {
  let ws: string;

  beforeEach(async () => {
    ws = await mkdtemp(path.join(os.tmpdir(), "openflow-rt-"));
    await writeFile(path.join(ws, "a.txt"), "hello A\n", "utf8");
    await writeFile(path.join(ws, "b.txt"), "hello B\n", "utf8");
  });

  afterEach(async () => {
    await rm(ws, { recursive: true, force: true });
  });

  it("batches read-only tools in parallel, edits serially, records trajectory & snapshot", async () => {
    const events: RuntimeEvent[] = [];
    const provider = new MockProvider((_msgs, _tools, idx) => {
      if (idx === 0) {
        return {
          content: "Reading files and writing output.",
          toolCalls: [
            { id: "r1", name: "read_file", arguments: { path: "a.txt" } },
            { id: "r2", name: "read_file", arguments: { path: "b.txt" } },
            { id: "w1", name: "write_file", arguments: { path: "out.txt", content: "merged\n" } },
          ],
          inputTokens: 150,
          outputTokens: 40,
        };
      }
      return {
        content: "Done merging files.",
        toolCalls: [],
        inputTokens: 220,
        outputTokens: 20,
      };
    });

    const runtime = new OpenFlowRuntime({
      workspace: ws,
      provider,
      onEvent: (e) => events.push(e),
    });
    try {
      const res = await runtime.runTurn({ sessionKey: "s-main", prompt: "merge a and b" });
      expect(res.driftBlocked).toBe(false);
      expect(res.output).toBe("Done merging files.");
      expect(res.steps).toBe(2);
      expect(res.snapshotCommit).toBeTruthy();
      expect(res.trajectoryPath).toBeTruthy();
      expect(await readFile(path.join(ws, "out.txt"), "utf8")).toBe("merged\n");

      const batchEvents = events.filter((e) => e.type === "tool_batch");
      expect(batchEvents.some((e) => e.type === "tool_batch" && e.mode === "parallel_read" && e.names.length === 2)).toBe(true);
      expect(batchEvents.some((e) => e.type === "tool_batch" && e.mode === "serial_write" && e.names[0] === "write_file")).toBe(true);

      // Verify drift guard blocks resume when a tracked file changes externally.
      await writeFile(path.join(ws, "a.txt"), "external user edit!\n", "utf8");
      const drifted = await runtime.runTurn({ sessionKey: "s-main", prompt: "continue" });
      expect(drifted.driftBlocked).toBe(true);
      expect(drifted.driftedFiles).toContain("a.txt");
    } finally {
      await runtime.close();
    }
  });

  it("serializes same-session turns while parallelizing distinct sessions", async () => {
    const timeline: string[] = [];
    let active = 0;
    let maxActive = 0;

    const provider = new MockProvider(async (msgs) => {
      const prompt = [...msgs].reverse().find((m) => m.role === "user")?.content ?? "";
      active += 1;
      maxActive = Math.max(maxActive, active);
      timeline.push(`start:${prompt}`);
      await new Promise((r) => setTimeout(r, 50));
      timeline.push(`end:${prompt}`);
      active -= 1;
      return { content: `ok:${prompt}`, toolCalls: [], inputTokens: 10, outputTokens: 5 };
    });

    const runtime = new OpenFlowRuntime({ workspace: ws, provider, userPool: 4 });
    try {
      const [a1, a2, b1] = await Promise.all([
        runtime.runTurn({ sessionKey: "sess-a", prompt: "a1", saveSnapshot: false }),
        runtime.runTurn({ sessionKey: "sess-a", prompt: "a2", saveSnapshot: false }),
        runtime.runTurn({ sessionKey: "sess-b", prompt: "b1", saveSnapshot: false }),
      ]);
      expect(a1.output).toBe("ok:a1");
      expect(a2.output).toBe("ok:a2");
      expect(b1.output).toBe("ok:b1");
      expect(maxActive).toBeGreaterThanOrEqual(2);
      expect(timeline.indexOf("end:a1")).toBeLessThan(timeline.indexOf("start:a2"));
    } finally {
      await runtime.close();
    }
  });
});
