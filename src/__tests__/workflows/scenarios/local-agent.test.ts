import { mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { conversation } from "./fixture.js";
import { agentWorkflowScenarios } from "../../../eval/agent-workflows.js";
import { createBackgroundRunStore } from "../../../local-runtime/background-runs.js";
import { LocalAgentStore } from "../../../agent-store.js";

let root: string;
const read = { tool: "get_local_spec", args: {} };
const unknown = { tool: "nonexistent", args: {} };

beforeEach(() => {
  root = realpathSync.native(mkdtempSync(join(tmpdir(), "tt-scenario-")));
  vi.stubEnv("TUNED_TENSOR_HOME", join(root, "home"));
  writeFileSync(join(root, "tunedtensor.json"), agentWorkflowScenarios.find(s => s.id === "spec-review")!.specSource);
});
afterEach(() => {
  vi.unstubAllEnvs();
  rmSync(root, { recursive: true, force: true });
});

it.each([[16384, 4096, 2048], [32768, 16384, 4096]])(
  "handles a greeting and spec review with a %i-token window and %i maximum output", async (contextWindow, maxTokens, reply) => {
    const c = conversation(root, ["Hello", read, "Two examples."], undefined, {
      store: createBackgroundRunStore(join(root, "runs")), maxParallel: () => 1,
      launch: vi.fn(), sampleUsage: vi.fn(),
    }, { contextWindow, maxTokens });
    const { id } = await c.client.createThread();
    expect((await c.client.runTurn(id, "Hi", vi.fn())).response).toBe("Hello");
    expect((await c.newClient().runTurn(id, "Review my spec", vi.fn())).response).toBe("Two examples.");
    expect(c.contexts[2].messages.at(-1)).toMatchObject({ role: "toolResult", isError: false });
    expect(c.streamSimple.mock.calls.map(args => args[2]?.maxTokens)).toEqual([reply, reply, reply]);
    expect(c.streamSimple.mock.calls[0][2]?.identity?.attribution?.name).toBe("Tuned Tensor");
    const saved = await c.store.load(id);
    expect(saved.actions).toEqual([]);
    expect(saved.messages.find(m => (m as {role: string}).role === "toolResult")).not.toHaveProperty("details");
  });

it.each([
  { batch: [unknown], requests: 12 },
  { batch: [{ tool: "get_local_spec", args: { unexpected: true } }], requests: 12 },
  { batch: [unknown, read], requests: 6 },
  { batch: [...Array(12).fill(unknown), { tool: "prepare_pipeline_run", args: {} }], requests: 1 },
])("stops invalid and mixed calls after $requests requests", async ({ batch, requests }) => {
  const c = conversation(root, (_, n) => n < 14 ? batch : "Should never continue");
  const { id } = await c.client.createThread();
  const event = vi.fn();
  const turn = await c.client.runTurn(id, "Review", event);
  expect(turn.status).toBe("failed");
  expect(event).toHaveBeenCalledWith({ type: "error", payload: { message: expect.stringContaining("12 tool calls") } });
  expect(c.streamSimple).toHaveBeenCalledTimes(requests);
  expect((await c.store.load(id)).actions).toEqual([]);
});

it("keeps a valid proposal visible when the same batch exhausts the budget", async () => {
  const c = conversation(root, [[{ tool: "prepare_pipeline_run", args: {} }, ...Array(11).fill(unknown)]]);
  const { id } = await c.client.createThread();
  const event = vi.fn();
  const result = await c.client.runTurn(id, "Preview", event);
  expect(result.status).toBe("failed");
  expect(result.actions).toHaveLength(1);
  expect(event).toHaveBeenCalledWith({ type: "approval_required", payload: { action: result.actions[0] } });
  expect((await c.store.load(id)).actions).toEqual(result.actions);
});

it.each(["provider", "cancel", "context"])("retries an undelivered outcome after %s failure without replaying a run", async reason => {
  const run = vi.fn(async () => ({ exitCode: 0 }));
  const c = conversation(root, [{ tool: "prepare_pipeline_run", args: {} }, "Review first."], run);
  const { id } = await c.client.createThread();
  const proposed = await c.client.runTurn(id, "Dry-run", vi.fn());
  await c.client.approveAction(proposed.actions[0].id, vi.fn());
  const broken = conversation(root, [{ error: "Offline" }], run, undefined,
    reason === "context" ? { contextWindow: 4096, maxTokens: 4096 } : undefined);
  const event = vi.fn();
  const failed = await broken.client.runTurn(id, "Status?", event, reason === "cancel" ? AbortSignal.abort() : undefined);
  expect(failed.status).toBe(reason === "cancel" ? "cancelled" : "failed");
  if (reason === "context") {
    expect(broken.streamSimple).not.toHaveBeenCalled();
    expect(event).toHaveBeenCalledWith({ type: "error", payload: { message: expect.stringContaining("larger") } });
  }
  expect((await c.store.load(id)).actions[0].result_reported).toBeUndefined();
  const retry = conversation(root, ["Completed", "Hi"], run);
  await retry.client.runTurn(id, "Try again", vi.fn());
  const delivery = retry.contexts[0].messages.at(-1);
  expect(delivery).toMatchObject({ role: "user", content: [
    { type: "text", text: expect.stringContaining("Action outcomes") }, { type: "text", text: "Try again" },
  ] });
  expect((await c.store.load(id)).actions[0].result_reported).toBe(true);
  await retry.newClient().runTurn(id, "Hi", vi.fn());
  expect(JSON.stringify(retry.contexts[1].messages).match(/Action outcomes/g)).toHaveLength(1);
  expect(run).toHaveBeenCalledOnce();
});

it.each([{ maxMessages: 3 }, { maxThreadBytes: 1500 }])("keeps complete turns under quota %o", async quota => {
  const store = new LocalAgentStore(root, quota);
  const c = conversation(root, []);
  const { id } = await c.client.createThread();
  const state = await c.store.load(id);
  const request = { role: "user", content: "Review" };
  const exchange = [
    { role: "assistant", content: ["a", "b"].map(id => ({ type: "toolCall", id, name: "read", arguments: {} })) },
    ...["a", "b"].map(toolCallId => ({ role: "toolResult", toolCallId, toolName: "read", content: [{ type: "text", text: "x".repeat(1500) }] })),
  ];
  const reply = { role: "assistant", content: [{ type: "text", text: "Done" }] };
  state.messages = [request, ...exchange, reply];
  state.actions = [{ id: "pending", status: "proposed", title: "Preview", summary: "", risk: "medium" }];
  await store.save(state);
  expect((await store.load(id)).messages).toEqual([request, reply]);
  state.messages.push(request, reply);
  state.summary = { text: "Prior turn", messageCount: 5, usageStart: 6 };
  await store.save(state);
  expect(await store.load(id)).toMatchObject({
    actions: state.actions, messages: [request, reply], summary: { messageCount: 0, usageStart: 1 },
  });
});

it("rejects malformed saved tool results before calling a provider", async () => {
  const c = conversation(root, ["Unexpected call"]);
  const { id } = await c.client.createThread();
  const state = await c.store.load(id);
  state.messages = [{ role: "toolResult", content: [{ type: "text", text: "Missing identifiers" }] }];
  await c.store.save(state);
  await expect(c.client.runTurn(id, "Continue", vi.fn())).rejects.toThrow(/malformed/);
  expect(c.streamSimple).not.toHaveBeenCalled();
});

it("does not acknowledge a completed action if the reply cannot be saved", async () => {
  const c = conversation(root, ["Done"]);
  const { id } = await c.client.createThread();
  const state = await c.store.load(id);
  state.actions = [{ id: "done", status: "completed", title: "Preview", summary: "", risk: "medium" }];
  await c.store.save(state);
  vi.spyOn(c.store, "save").mockRejectedValueOnce(new Error("Disk full"));
  await expect(c.client.runTurn(id, "What happened?", vi.fn())).rejects.toThrow("Disk full");
  expect((await c.store.load(id)).actions[0].result_reported).toBeUndefined();
});
