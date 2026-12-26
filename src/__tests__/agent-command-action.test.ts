import { mkdtempSync, mkdirSync, readFileSync, realpathSync, renameSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { commandPolicies, prepareCommand } from "../agent-command-action.js";
import { protectedCommands, routeProtectedCommand } from "../agent-command-routes.js";
import { AgentLocalServer } from "../agent-local-server.js";
import { commandPathsForMode } from "../command-catalog.js";
import { agentWorkflowScenarios } from "../eval/agent-workflows.js";
import { conversation } from "./workflows/scenarios/fixture.js";
import { createBackgroundRunStore } from "../local-runtime/background-runs.js";

let root: string;
const request = { command: "datasets redact", args: ["in.jsonl", "--patterns-only", "--output", "out/data.jsonl"], save_as: "summary.json" };
const tool = "prepare_tt_command";

beforeEach(() => {
  root = realpathSync.native(mkdtempSync(join(tmpdir(), "tt-command-")));
  vi.stubEnv("TUNED_TENSOR_HOME", join(root, "home"));
  writeFileSync(join(root, "in.jsonl"), "private");
  mkdirSync(join(root, "out"));
});
afterEach(() => {
  vi.unstubAllEnvs();
  rmSync(root, { recursive: true, force: true });
});

it("requires exactly one explicit execution policy per public command", () => {
  expect([...commandPolicies.keys(), ...protectedCommands.keys()].sort()).toEqual([...commandPathsForMode()].sort());
});

it.each([
  ["local", []], ["pipeline supervise", []], ["shell", ["status"]], ["status", ["--json"]],
  ["models activate", ["base"]], ["runs get", ["folder/id"]], ["upgrade", ["org/repo"]],
  ["validate", ["../secret"]], ["validate", ["/etc/passwd"]], ["validate", ["in.jsonl;ls"]],
  ["init", ["--output", ".git/config"]], ["init", ["--force"]], ["init", ["--output", "in.jsonl"]],
  ["hardware", ["--quick", "--quick"]], ["datasets redact", ["in.jsonl", "--output", "new.jsonl"]],
  ["pipeline run", ["--dry-run"]], ["runs benchmark", ["out", "--port", "0", "--model", "x"]],
] as [string, string[]][])("refuses unsafe or unsupported direct execution of %s %j", async (command, args) => {
  await expect(prepareCommand(root, { command, args })).rejects.toThrow();
});

it("blocks symlinks and rejects unknown request properties", async () => {
  symlinkSync(join(root, "in.jsonl"), join(root, "link"));
  await expect(prepareCommand(root, { command: "validate", args: ["link"] })).rejects.toThrow(/symlink/i);
  await expect(prepareCommand(root, { ...request, cwd: "/" })).rejects.toThrow();
});

it.each(["approve", "reject", "input", "destination", "parent", "argv", "workspace"])("enforces one-shot review on %s", async scenario => {
  const stdout = JSON.stringify({ source_rows: 1, private: "secret contents" });
  const runner = vi.fn(async () => ({ exitCode: 0, stdout }));
  const c = conversation(root, [{ tool, args: request }, "Done."], runner);
  const { id } = await c.client.createThread();
  const { actions: [action] } = await c.client.runTurn(id, "Mask it", vi.fn());
  expect(action).toMatchObject({ operation: "execute_tt_command", preview: { argv: ["tt", "datasets", "redact", ...request.args] } });
  expect(runner).not.toHaveBeenCalled();
  const approve = () => c.newClient().approveAction(action.id, vi.fn());
  if (scenario === "reject") await c.client.rejectAction(action.id);
  if (scenario === "input") writeFileSync(join(root, "in.jsonl"), "changed");
  if (scenario === "destination") writeFileSync(join(root, request.save_as), "exists");
  if (scenario === "parent") {
    renameSync(join(root, "out"), join(root, "old"));
    mkdirSync(join(root, "out"));
  }
  if (scenario === "argv") {
    const state = await c.store.load(id);
    (state.actions[0].arguments as { request: typeof request }).request.args[3] = "other.jsonl";
    await c.store.save(state);
  }
  if (scenario === "workspace") {
    await expect(c.client.approveAction(action.id, vi.fn(), undefined, { workspaceRoot: join(root, "out") })).rejects.toThrow(/workspace/i);
    expect((await c.store.load(id)).actions[0].status).toBe("proposed");
    expect(runner).not.toHaveBeenCalled();
  }
  const allowed = scenario === "approve" || scenario === "workspace";
  if (allowed) {
    await approve();
    expect(runner).toHaveBeenCalledWith(["datasets", "redact", ...request.args], expect.objectContaining({ cwd: root, captureJson: true }));
    expect(readFileSync(join(root, request.save_as), "utf8")).toBe(stdout);
    await c.client.runTurn(id, "Status?", vi.fn());
    const note = JSON.stringify(c.contexts.at(-1)?.messages.at(-1));
    expect(note).toContain("source_rows");
    expect(note).not.toContain("secret contents");
  }
  await expect(approve()).rejects.toThrow();
  await expect(approve()).rejects.toThrow();
  expect(runner).toHaveBeenCalledTimes(allowed ? 1 : 0);
});

it("routes dry runs to the dedicated operation and cannot skip the completed-preview gate", async () => {
  writeFileSync(join(root, "tunedtensor.json"), agentWorkflowScenarios.find(s => s.id === "spec-review")!.specSource);
  const launch = vi.fn();
  const runner = vi.fn();
  const c = conversation(root, [
    { tool, args: { command: "pipeline run", args: ["--dry-run"] } },
    { tool, args: { command: "pipeline start", args: ["--reason", "Test"] } }, "Stopped.",
  ], runner, { store: createBackgroundRunStore(join(root, "runs")), maxParallel: () => 1, launch, sampleUsage: vi.fn() });
  const { id } = await c.client.createThread();
  const preview = await c.client.runTurn(id, "Preview", vi.fn());
  expect(preview.actions[0]).toMatchObject({ operation: "run_local_pipeline", arguments: { dry_run: true } });
  const real = await c.client.runTurn(id, "Start", vi.fn());
  expect(real.actions).toEqual([]);
  expect(launch).not.toHaveBeenCalled();
  expect(runner).not.toHaveBeenCalled();
  await expect(routeProtectedCommand({ command: "models activate", args: ["base"] }, [])).rejects.toThrow(/reviewed/);
  await expect(routeProtectedCommand({ command: "pipeline run", args: ["--dry-run", "--force", "yes"] }, [])).rejects.toThrow(/Unsupported/);
});

it("resumes a requested sequence only on success and asks again before the next command", async () => {
  const runner = vi.fn(async () => ({ exitCode: 0, stdout: '{"source_rows":2}' }));
  const c = conversation(root, [
    { tool, args: request },
    { tool, args: { command: "status" } }, "Review second.",
  ], runner);
  let prompts = 0;
  c.session.setApprovalPrompter(async () => ++prompts === 1 ? "approve" : "reject");
  await c.session.send("Redact then check status");
  expect(c.errors).toEqual([]);
  expect(prompts).toBe(2);
  expect(runner).toHaveBeenCalledTimes(1);
  expect(c.output.join("")).toContain("summary.json");
  expect(JSON.stringify(c.contexts[1].messages.at(-1))).toContain("source_rows");
});

it("builds the exact argv for every direct route and rejects extra flags", async () => {
  writeFileSync(join(root, "tunedtensor.json"), "{}");
  writeFileSync(join(root, "out", "resolved-workflow.json"), JSON.stringify({ spec: { engine: "decision" } }));
  const examples: Record<string, string[]> = {
    init: ["--output", "example.json"],
    "runs benchmark": ["out", "--batch-size", "1"],
    "models quantize": ["out", "--output", "compact", "--check-holdout", "--format", "onnx-int8"],
    "models reply": ["out", "--prompt", "Two plus two?", "--max-tokens", "16"],
    "models predict": ["out", "--input", "in.jsonl", "--min-confidence", "0.8"],
    "datasets redact": request.args,
    "datasets prepare": ["in.jsonl", "--spec", "tunedtensor.json", "--output", "next.json"],
    "agent configure": ["--provider", "local", "--model", "qwen"],
    "assets path": ["example/data@revision"],
  };
  for (const [command, policy] of commandPolicies) {
    const args = examples[command] ?? (policy.optional ? [] : policy.positional?.map(kind => kind === "file" ? "in.jsonl" : "a1b2c3d4") ?? []);
    const proposal = await prepareCommand(root, { command, args });
    expect(proposal.preview.argv).toEqual(["tt", ...command.split(" "), ...args]);
    await expect(prepareCommand(root, { command, args: [...args, "--unknown"] })).rejects.toThrow();
  }
});

it("delegates each protected command through the matching typed handler with its actual schema", async () => {
  const { createTunedTensorTools } = await import("../agent-tools.js");
  const tools = createTunedTensorTools({ propose: vi.fn() }, {
    workspaceRoot: root,
    backgroundRuns: { store: createBackgroundRunStore(join(root, "runs")), maxParallel: () => 1, launch: vi.fn(), sampleUsage: vi.fn() },
    localServer: new AgentLocalServer(),
  });
  const id = "a034d7b6-7023-4b65-a567-83afcfe491d9";
  const examples: Record<string, string[]> = {
    "pipeline run": ["--dry-run"], "pipeline start": ["--reason", "Test"],
    "pipeline cancel": [id, "--reason", "Stop"],
    "datasets split": ["in.jsonl", "--output", "new"],
    "models activate": ["local-" + id], "models serve": [id], serve: [id, "--port", "8080"],
  };
  for (const [command, name] of protectedCommands) {
    const handler = tools.find(t => t.name === name)!;
    const execute = vi.spyOn(handler, "execute").mockResolvedValue({
      content: [{ type: "text", text: JSON.stringify({ name }) }], details: {},
    });
    await expect(routeProtectedCommand({ command, args: examples[command] ?? [] }, tools)).resolves.toEqual({ name });
    expect(execute).toHaveBeenCalledOnce();
    execute.mockRestore();
  }
});

it("stops continuation after a failed child and never replays an uncertain outcome", async () => {
  const runner = vi.fn(async () => ({ exitCode: 1 }));
  const c = conversation(root, [{ tool, args: request }], runner);
  c.session.setApprovalPrompter(async () => "approve");
  await c.session.send("Run both steps");
  expect(c.contexts).toHaveLength(1);
  const [thread] = await c.store.list();
  const [action] = thread.actions;
  expect(action.status).toBe("outcome_unknown");
  await expect(c.client.approveAction(action.id, vi.fn())).rejects.toThrow();
  expect(runner).toHaveBeenCalledOnce();
});

it("keeps a saved command result separate from a pipeline recipe", async () => {
  await expect(prepareCommand(root, {
    command: "pipeline init", args: ["--file", "recipe.json"], save_as: "./recipe.json",
  })).rejects.toThrow(/distinct/);
});

it.each([
  { command: "datasets prepare", args: ["in.jsonl", "--spec", "in.jsonl", "--output", "spec.json"],
    summary: { source_rows: 2, retained: 2, groups: null } },
  { command: "runs benchmark", args: ["out", "--model", "test", "--predictions", "in.jsonl"],
    summary: { count: 2, challenger: { performance: { rows_per_second: null } } } },
])("records a successful $command when an optional metric is unavailable", async ({ command, args, summary }) => {
  const runner = vi.fn(async () => ({ exitCode: 0, stdout: JSON.stringify({ ...summary, private: "raw text" }) }));
  const c = conversation(root, [{ tool, args: { command, args } }], runner);
  const { id } = await c.client.createThread();
  const { actions: [action] } = await c.client.runTurn(id, "Run command", vi.fn());
  await c.client.approveAction(action.id, vi.fn());
  const [saved] = (await c.store.load(id)).actions;
  expect(saved.status).toBe("completed");
  expect(saved.result).toEqual({ operation: "execute_tt_command", command, summary });
});

it("binds quantization approval to the checkpoint and the new bundle directory", async () => {
  writeFileSync(join(root, "out", "config.json"), "{}");
  const args = ["out", "--output", "compact"];
  const command = "models quantize";
  const runner = vi.fn();
  const c = conversation(root, [{ tool, args: { command, args } }], runner);
  const { id } = await c.client.createThread();
  const { actions: [action] } = await c.client.runTurn(id, "Quantize out", vi.fn());
  expect(action!.preview).toMatchObject({
    argv: ["tt", "models", "quantize", ...args, "--format", "q4_k_m"],
    quantization: { backend: "gguf", format: "q4_k_m" },
  });
  writeFileSync(join(root, "out", "model.safetensors"), "changed");
  await expect(c.client.approveAction(action!.id, vi.fn())).rejects.toThrow();
  expect(runner).not.toHaveBeenCalled();
  await expect(prepareCommand(root, { command, args, save_as: "out/report.json" })).rejects.toThrow(/outside/);
  for (const extra of [["--output", "../escape"], ["--output", "out"], ["--output", "out/model"], ["--output", "new", "--format", "invalid"], []]) {
    await expect(prepareCommand(root, { command, args: ["out", ...extra] })).rejects.toThrow();
  }
});

it("refuses an unapproved default even when it produces a known format", async () => {
  const { quantizeModel } = await import("../local-runtime/quantize.js");
  const selection = vi.spyOn(quantizeModel, "resolve").mockResolvedValue({ backend: "replacement", format: "q4_k_m" });
  try {
    await expect(prepareCommand(root, { command: "models quantize", args: ["out", "--output", "compact"] }))
      .rejects.toThrow(/not approved/);
  } finally { selection.mockRestore(); }
});

it("requires a fresh approval if the resolved default changes before execution", async () => {
  writeFileSync(join(root, "out", "config.json"), "{}");
  const { quantizeModel } = await import("../local-runtime/quantize.js");
  const runner = vi.fn();
  const c = conversation(root, [{ tool, args: { command: "models quantize", args: ["out", "--output", "compact"] } }], runner);
  const { id } = await c.client.createThread();
  const { actions: [action] } = await c.client.runTurn(id, "Quantize out", vi.fn());
  expect(action.arguments).toMatchObject({ quantization: { backend: "gguf", format: "q4_k_m" } });
  const selection = vi.spyOn(quantizeModel, "resolve").mockResolvedValue({ backend: "gguf", format: "q8_0" });
  try {
    await expect(c.newClient().approveAction(action.id, vi.fn())).rejects.toThrow(/changed/);
    expect(runner).not.toHaveBeenCalled();
  } finally { selection.mockRestore(); }
});

it("runs the displayed format and returns only approved summary fields", async () => {
  writeFileSync(join(root, "out", "config.json"), "{}");
  const result = { backend: "gguf", format: "q4_k_m", model_bytes: 4, source_bytes: 10, reduction_percent: 60 };
  const runner = vi.fn(async () => ({ exitCode: 0, stdout: JSON.stringify({ ...result, secret: "private" }) }));
  const c = conversation(root, [{ tool, args: { command: "models quantize", args: ["out", "--output", "compact"] } }], runner);
  const { id } = await c.client.createThread();
  const { actions: [action] } = await c.client.runTurn(id, "Quantize out", vi.fn());
  await c.newClient().approveAction(action.id, vi.fn());
  expect(runner).toHaveBeenCalledWith(["models", "quantize", "out", "--output", "compact", "--format", "q4_k_m"], expect.anything());
  expect((await c.store.load(id)).actions[0]?.result).toEqual({ operation: "execute_tt_command", command: "models quantize", summary: result });
});
