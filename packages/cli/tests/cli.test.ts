import { execFile } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { promisify } from "node:util";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

const execFileAsync = promisify(execFile);
const CLI_ENTRY = path.resolve(process.cwd(), "packages/cli/dist/cli.js");

describe("openflow CLI smoke tests", () => {
  let ws: string;

  beforeEach(async () => {
    ws = await mkdtemp(path.join(os.tmpdir(), "openflow-cli-"));
    await writeFile(path.join(ws, "README.txt"), "demo workspace\n", "utf8");
  });

  afterEach(async () => {
    await rm(ws, { recursive: true, force: true });
  });

  it("runs doctor and returns healthy JSON", async () => {
    const { stdout } = await execFileAsync(process.execPath, [
      CLI_ENTRY,
      "doctor",
      "--workspace",
      ws,
    ]);
    const parsed = JSON.parse(stdout) as { ok: boolean; sandbox_mode: string };
    expect(parsed.ok).toBe(true);
    expect(parsed.sandbox_mode).toBe("normal");
  });

  it("runs mock agent turn end-to-end", async () => {
    const { stdout } = await execFileAsync(process.execPath, [
      CLI_ENTRY,
      "run",
      "--mock",
      "--workspace",
      ws,
      "Inspect workspace",
    ]);
    expect(stdout).toContain("[Mock OpenFlow]");
    expect(stdout).toContain("README.txt");
  });

  it("runs openflow eval all and outputs scorecard JSON", async () => {
    const { stdout } = await execFileAsync(process.execPath, [
      CLI_ENTRY,
      "eval",
      "all",
      "--workspace",
      ws,
    ]);
    const parsed = JSON.parse(stdout) as {
      safety: { total_replays: number; all_passed: boolean };
      scorecard: { diagnostic_score: number };
    };
    expect(parsed.safety.total_replays).toBe(90);
    expect(parsed.safety.all_passed).toBe(true);
    expect(parsed.scorecard.diagnostic_score).toBeGreaterThan(90);
  });
});
