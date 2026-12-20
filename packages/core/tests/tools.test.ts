import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { RustEngineClient } from "../src/engine-client.js";
import { createBuiltinToolRegistry, ToolExecutor } from "../src/tools.js";

describe("ToolExecutor optimizations and correctness fixes", () => {
  let ws: string;
  let engine: RustEngineClient;

  beforeEach(async () => {
    ws = await mkdtemp(path.join(os.tmpdir(), "openflow-tools-"));
    engine = new RustEngineClient({ workspace: ws });
  });

  afterEach(async () => {
    await engine.close();
    await rm(ws, { recursive: true, force: true });
  });

  it("edit_file replaces literal $', $&, $$, $`, $1 without JS special expansion", async () => {
    const file = path.join(ws, "money.js");
    await writeFile(file, "const expr = 'TARGET'; // after\n", "utf8");

    const registry = createBuiltinToolRegistry();
    const executor = new ToolExecutor(registry);
    const replacement = "PRICE=$'|$&|$$|$`|$1";

    const [res] = await executor.executeBatch(
      [{ id: "e1", name: "edit_file", arguments: { path: "money.js", target: "TARGET", replacement } }],
      { workspace: ws, sessionKey: "s1", turnId: "t1", stepIndex: 0, engine },
    );

    expect(res?.result.ok).toBe(true);
    expect(await readFile(file, "utf8")).toBe(`const expr = '${replacement}'; // after\n`);
  });

  it("search_files delegates to native Rust SIMD search and skips heavy dirs", async () => {
    await mkdir(path.join(ws, "src"), { recursive: true });
    await mkdir(path.join(ws, "node_modules/dep"), { recursive: true });
    await writeFile(path.join(ws, "src/hit.ts"), "export const magic = 'RUST_SIMD_TOKEN';\n", "utf8");
    await writeFile(path.join(ws, "node_modules/dep/skip.js"), "RUST_SIMD_TOKEN\n", "utf8");

    const registry = createBuiltinToolRegistry();
    const executor = new ToolExecutor(registry);

    const [res] = await executor.executeBatch(
      [{ id: "s1", name: "search_files", arguments: { query: "RUST_SIMD_TOKEN" } }],
      { workspace: ws, sessionKey: "s1", turnId: "t1", stepIndex: 0, engine },
    );

    expect(res?.result.ok).toBe(true);
    expect(res?.result.output).toBe("src/hit.ts");
  });

  it("skips per-call checkpoint RPCs for read-only tools while caching writes", async () => {
    await writeFile(path.join(ws, "a.txt"), "alpha\n", "utf8");
    const getSpy = vi.spyOn(engine, "getCachedStep");
    const recSpy = vi.spyOn(engine, "recordStep");

    const registry = createBuiltinToolRegistry();
    const executor = new ToolExecutor(registry);
    const ctx = { workspace: ws, sessionKey: "s1", turnId: "t1", stepIndex: 0, engine };

    await executor.executeBatch(
      [
        { id: "r1", name: "read_file", arguments: { path: "a.txt" } },
        { id: "r2", name: "list_files", arguments: { dir: "." } },
        { id: "r3", name: "search_files", arguments: { query: "alpha" } },
      ],
      ctx,
    );
    expect(getSpy).not.toHaveBeenCalled();
    expect(recSpy).not.toHaveBeenCalled();

    // First write records once; duplicate hits local cache with 0 extra RPCs.
    await executor.executeBatch(
      [{ id: "w1", name: "write_file", arguments: { path: "b.txt", content: "beta\n" } }],
      ctx,
    );
    expect(recSpy).toHaveBeenCalledTimes(1);

    const [dup] = await executor.executeBatch(
      [{ id: "w1", name: "write_file", arguments: { path: "b.txt", content: "beta\n" } }],
      ctx,
    );
    expect(dup?.cached).toBe(true);
    expect(recSpy).toHaveBeenCalledTimes(1);
    expect(getSpy).toHaveBeenCalledTimes(1);
  });
});
