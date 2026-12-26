import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createPiModelRuntime, getAgentAuthPath } from "../agent-model.js";
import { getAgentSelection } from "../config.js";
import { startInteractiveShell } from "../shell.js";
import { terminalModelDialog } from "../model-dialog.js";
import { modelItems, pickModel, signIn } from "../model-menu.js";

const roots: string[] = [];
async function setup() {
  const root = mkdtempSync(join(tmpdir(), "tt-model-dialog-"));
  roots.push(root);
  vi.stubEnv("TUNED_TENSOR_HOME", root);
  vi.stubEnv("PI_OFFLINE", "1");
  vi.stubEnv("OPENAI_API_KEY", "");
  return createPiModelRuntime();
}

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
});

describe("Pi model and login dialogs", () => {
  it("searches a partial ID, signs in inline and keeps keys out of scrollback and chat", async () => {
    const runtime = await setup();
    const input = Object.assign(new PassThrough(), { isTTY: true, setRawMode() {} });
    const output = Object.assign(new PassThrough(), { isTTY: true, columns: 72, rows: 18 });
    let text = "";
    output.on("data", chunk => { text += chunk; });
    const chat = vi.fn(async (_input: string) => "continue" as const);
    const shell = startInteractiveShell({
      input, output, error: output, runner: vi.fn(), agentModelRuntime: async () => runtime,
      agent: { busy: false, handleLine: chat, interrupt: () => false },
    });
    const wait = (part: string) => vi.waitFor(() => expect(text).toContain(part));
    try {
      await wait("/help");
      input.write("/model openai/gpt-6.3\r");
      await wait("gpt-6.3-astra");
      input.write("\r");
      await wait("Sign in with ChatGPT");
      input.write("\x1b[B\r");
      await wait("Input hidden");
      input.write("  synthetic-key-only  \r");
      await wait("Agent model: openai/gpt-6.3-astra");
      expect(getAgentSelection({})?.model).toBe("gpt-6.3-astra");
      expect(JSON.parse(readFileSync(getAgentAuthPath(), "utf8")).openai).toEqual({
        type: "api_key", key: "synthetic-key-only",
      });
      expect(text).not.toContain("synthetic-key-only");
      expect(text).not.toContain("pi:fc");
      text = "";
      input.write("/login\r");
      await wait("Connect a provider");
      input.write("openai\x03");
      await vi.waitFor(() => expect(input.listenerCount("close")).toBe(0));
      input.write("hello\r");
      await vi.waitFor(() => expect(chat).toHaveBeenCalledTimes(1));
      expect(chat.mock.calls[0]?.[0]).toBe("hello");
    } finally {
      input.end();
      await shell;
      output.destroy();
    }
  });

  it("uses Pi’s provider-specific login and stable device ID, without a real sign-in", async () => {
    const runtime = await setup();
    const ids: string[] = [];
    const login = vi.spyOn(runtime, "login").mockImplementation(async (provider, type, interaction, options) => {
      expect([provider, type]).toEqual(["openai", "oauth"]);
      ids.push(options!.getDeviceId!());
      interaction.notify({ type: "device_code", verificationUri: "https://example.test", userCode: "test" });
      return { type: "oauth", refresh: "test", access: "test", expires: 1 };
    });
    const dialog = { pick: vi.fn(async () => "openai/oauth"), prompt: vi.fn(), notify: vi.fn() };
    await signIn(runtime, dialog, "openai");
    await signIn(runtime, dialog);
    expect(ids[0]).toMatch(/^[\da-f-]{36}$/);
    expect(ids[1]).toBe(ids[0]);
    expect(dialog.notify).toHaveBeenCalledTimes(2);
    await expect(signIn(runtime, dialog, "missing")).rejects.toThrow(/Unknown provider/);
    expect(login).toHaveBeenCalledTimes(2);
  });

  it("refreshes a scoped picker through Pi and restores newly discovered models offline", async () => {
    await setup();
    vi.stubEnv("PI_OFFLINE", undefined);
    const runtime = await createPiModelRuntime();
    await runtime.setRuntimeApiKey("openai", "synthetic-key");
    const newer = { ...runtime.getModels("openai")[0], id: "test-catalog-addition", name: "New model" };
    const fetch = vi.fn(async () => Response.json([newer], {
      headers: { "Last-Modified": "Fri, 01 Jan 2100 00:00:00 GMT" },
    }));
    vi.stubGlobal("fetch", fetch);
    const input = new PassThrough();
    const output = new PassThrough();
    let text = "";
    output.on("data", chunk => { text += chunk; });
    await terminalModelDialog(input, output)(async dialog => {
      const pending = pickModel(runtime, dialog, undefined, "openai", newer.id);
      expect(text).toContain("refreshing");
      await vi.waitFor(() => expect(text).toContain("→ test-catalog-addition"));
      input.emit("keypress", "\r", { sequence: "\r" });
      expect(await pending).toBe("openai/test-catalog-addition");
    });
    expect(fetch).toHaveBeenCalledTimes(1);
    vi.stubEnv("PI_OFFLINE", "1");
    const restored = await createPiModelRuntime();
    expect(restored.getModel("openai", newer.id)).toBeDefined();
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it("handles out-of-band callbacks and cancels without leaving a secret in readline", async () => {
    const input = new PassThrough();
    const output = new PassThrough();
    let text = "";
    output.on("data", chunk => { text += chunk; });
    const parent = vi.fn();
    input.on("keypress", parent);
    await terminalModelDialog(input, output)(async dialog => {
      const callback = new AbortController();
      const manual = dialog.prompt({ type: "manual_code", message: "Paste code", signal: callback.signal });
      input.emit("keypress", "", { sequence: "synthetic-redirect" });
      callback.abort();
      await expect(manual).rejects.toThrow();
      const key = dialog.prompt({ type: "secret", message: "Key" });
      input.emit("keypress", "", { sequence: "\r" });
      await expect(key).rejects.toThrow(/empty/);
      expect(dialog.signal?.aborted).toBe(false);
    });
    expect(text).not.toContain("synthetic-redirect");
    expect(parent).not.toHaveBeenCalled();
    expect(input.listeners("keypress")).toEqual([parent]);
  });

  it("lists newer versions first, with the base model ahead of equally ranked variants", async () => {
    const runtime = await setup();
    const model = runtime.getModels("openai")[0]!;
    vi.spyOn(runtime, "getModels").mockReturnValue(
      ["demo-9", "demo-10-mini", "demo-10"].map(id => ({ ...model, id })),
    );
    expect(modelItems(runtime, undefined, "openai").map(item => item.label))
      .toEqual(["demo-10", "demo-10-mini", "demo-9"]);
  });

  it("keeps the active model first and respects provider-specific access", async () => {
    const runtime = await setup();
    await runtime.setRuntimeApiKey("openai", "synthetic-key");
    const model = runtime.getModels("openai")[0]!;
    vi.spyOn(runtime, "getAvailableSnapshot").mockReturnValue([model]);
    expect(modelItems(runtime, `openai/${model.id}`, "openai").map(item => item.value))
      .toEqual([`openai/${model.id}`]);
  });
});
