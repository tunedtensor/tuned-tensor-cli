import { getAttributionHeaders } from "@earendil-works/pi-ai";
import { afterEach, describe, expect, it, vi } from "vitest";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import {
  createPiModelRuntime,
  TT_IDENTITY,
  resolveAgentModelDefinition,
  getAgentAuthPath,
  getAgentModelsPath,
  readStoredProviderSecrets,
  resolveAgentModel,
  type AgentModelRuntime,
} from "../agent-model.js";
import { FEATURED_AGENT_PROVIDERS } from "../agent-control.js";

const originalConfigHome = process.env.TUNED_TENSOR_HOME;
const originalPiAgentDir = process.env.PI_CODING_AGENT_DIR;

afterEach(() => {
  if (originalConfigHome === undefined) delete process.env.TUNED_TENSOR_HOME;
  else process.env.TUNED_TENSOR_HOME = originalConfigHome;
  if (originalPiAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
  else process.env.PI_CODING_AGENT_DIR = originalPiAgentDir;
});

const model = {
  id: "claude-sonnet-4-5",
  provider: "anthropic",
  name: "Claude Sonnet 4.5",
  reasoning: true,
};

function runtime(overrides: Partial<AgentModelRuntime> = {}): AgentModelRuntime {
  return {
    getProviders: vi.fn(() => [{ id: "anthropic", name: "Anthropic" }]),
    getModels: vi.fn(() => [model]),
    getModel: vi.fn(() => model),
    hasConfiguredAuth: vi.fn(() => true),
    ...overrides,
  };
}

function isolatedConfigHome(): string {
  const root = mkdtempSync(join(tmpdir(), "tt-agent-runtime-"));
  process.env.TUNED_TENSOR_HOME = root;
  return root;
}

function ttModelsPath(xdg: string): string {
  return join(xdg, "agent", "models.json");
}

function writeTtModels(xdg: string, contents: string): string {
  const modelsPath = ttModelsPath(xdg);
  mkdirSync(dirname(modelsPath), { recursive: true });
  writeFileSync(modelsPath, contents);
  return modelsPath;
}

describe("local agent model resolution", () => {
  it("selects a configured model without accepting or returning credentials", () => {
    const result = resolveAgentModel(runtime(), {
      provider: "anthropic",
      model: "claude-sonnet-4-5",
      thinking: "high",
    });

    expect(result).toEqual({ model, thinking: "high" });
    expect(result).not.toHaveProperty("apiKey");
  });

  it("gives an actionable error when provider auth is missing", () => {
    expect(() => resolveAgentModel(runtime({
      hasConfiguredAuth: vi.fn(() => false),
    }), {
      provider: "anthropic",
      model: "claude-sonnet-4-5",
      thinking: "medium",
    })).toThrow(/Sign in with \/login anthropic.*\/model/i);
  });

  it("rejects a thinking level unsupported by the selected model", () => {
    expect(() => resolveAgentModel(runtime({
      getModel: vi.fn(() => ({ ...model, reasoning: false })),
    }), {
      provider: "anthropic",
      model: "claude-sonnet-4-5",
      thinking: "high",
    })).toThrow(/does not support thinking/i);
  });

  it("loads the production provider catalog without credentials or network", async () => {
    const xdg = isolatedConfigHome();
    try {
      const fetchSpy = vi.spyOn(globalThis, "fetch");
      const productionRuntime = await createPiModelRuntime();
      expect(productionRuntime.getProviders().length).toBeGreaterThan(0);
      expect(productionRuntime.getModels().length).toBeGreaterThan(0);
      const providerIds = productionRuntime.getProviders().map((provider) => provider.id);
      expect(providerIds).toEqual(expect.arrayContaining([...FEATURED_AGENT_PROVIDERS]));
      expect(productionRuntime.getProvider("openai")?.auth.oauth).toBeDefined();
      expect(productionRuntime.getProvider("openai")?.auth.apiKey?.login).toBeDefined();
      expect(fetchSpy).not.toHaveBeenCalled();
    } finally {
      rmSync(xdg, { recursive: true, force: true });
    }
  });

  it("stores provider files under the TT config dir, not Pi's agent dir", async () => {
    const xdg = isolatedConfigHome();
    const piDir = mkdtempSync(join(tmpdir(), "tt-pi-agent-"));
    process.env.PI_CODING_AGENT_DIR = piDir;
    try {
      await createPiModelRuntime();
      expect(getAgentModelsPath()).toBe(ttModelsPath(xdg));
      expect(existsSync(ttModelsPath(xdg))).toBe(false);
      expect(readdirSync(piDir)).toEqual([]);
    } finally {
      rmSync(xdg, { recursive: true, force: true });
      rmSync(piDir, { recursive: true, force: true });
    }
  });

  it("uses Pi attribution without creating a provider configuration", () => {
    expect(getAttributionHeaders({ provider: "openrouter", baseUrl: "https://openrouter.ai/api/v1" }, TT_IDENTITY))
      .toEqual({ "HTTP-Referer": "https://tunedtensor.com", "X-OpenRouter-Title": "Tuned Tensor", "X-OpenRouter-Categories": "cli-agent" });
  });

  it("respects unavailable thinking levels even for reasoning models", () => {
    const rt = runtime({ getModel: () => ({ ...model, thinkingLevelMap: { off: null, minimal: null, medium: null } }) });
    const selection = { provider: model.provider, model: model.id, thinking: "off" as const };
    expect(() => resolveAgentModel(rt, selection)).toThrow(/Supported levels: low, high/);
    expect(resolveAgentModelDefinition(rt, selection, true).thinking).toBe("low");
    expect(resolveAgentModel(rt, selection, true).thinking).toBe("low");
  });

  it("preserves existing models.json including custom OpenRouter headers", async () => {
    const xdg = isolatedConfigHome();
    try {
      const modelsPath = writeTtModels(
        xdg,
        JSON.stringify({
          providers: {
            openrouter: {
              headers: {
                "X-Custom": "keep-me",
                "http-referer": "https://user.example",
                "x-OpenRouter-title": "User title",
                "X-OPENROUTER-CATEGORIES": "general-chat",
                "x-title": "Legacy user title",
              },
            },
            ollama: { baseUrl: "http://localhost:11434/v1" },
          },
        }),
      );
      const before = readFileSync(modelsPath, "utf-8");
      const runtime = await createPiModelRuntime();
      expect(readFileSync(modelsPath, "utf-8")).toBe(before);
      const modelsJson = JSON.parse(before);
      const openRouterModel = runtime.getModels("openrouter")[0];
      expect(openRouterModel).toBeDefined();
      await runtime.setRuntimeApiKey("openrouter", "synthetic-test-key");
      const auth = await runtime.getAuth(openRouterModel!);
      expect(auth?.auth.headers).toEqual(modelsJson.providers.openrouter.headers);
      expect(modelsJson.providers.ollama.baseUrl).toBe(
        "http://localhost:11434/v1",
      );
    } finally {
      rmSync(xdg, { recursive: true, force: true });
    }
  });

  it("leaves an unparseable models.json untouched", async () => {
    const xdg = isolatedConfigHome();
    try {
      const modelsPath = writeTtModels(xdg, "{ not json");
      await createPiModelRuntime();
      expect(readFileSync(modelsPath, "utf-8")).toBe("{ not json");
    } finally {
      rmSync(xdg, { recursive: true, force: true });
    }
  });

  it("reads API keys and OAuth tokens from auth.json for thread redaction", () => {
    const xdg = isolatedConfigHome();
    try {
      const authPath = join(xdg, "agent", "auth.json");
      mkdirSync(dirname(authPath), { recursive: true });
      writeFileSync(authPath, JSON.stringify({
        openai: { type: "api_key", key: "sk-login-openai-key" },
        openrouter: { type: "oauth", access: "or-access-token-value", refresh: "or-refresh-token-value", expires: 1 },
        groq: { type: "api_key", key: "short" },
        broken: "not-an-object",
      }));
      expect(readStoredProviderSecrets()).toEqual([
        "sk-login-openai-key",
        "or-access-token-value",
        "or-refresh-token-value",
        "short",
      ]);
    } finally {
      rmSync(xdg, { recursive: true, force: true });
    }
  });

  it("returns no stored secrets when auth.json is missing or unreadable", () => {
    const xdg = isolatedConfigHome();
    try {
      expect(readStoredProviderSecrets()).toEqual([]);
      const authPath = join(xdg, "agent", "auth.json");
      mkdirSync(dirname(authPath), { recursive: true });
      writeFileSync(authPath, "{ not json");
      expect(readStoredProviderSecrets()).toEqual([]);
    } finally {
      rmSync(xdg, { recursive: true, force: true });
    }
  });

  it("uses Pi to persist an API key without clobbering other providers", async () => {
    const xdg = isolatedConfigHome();
    try {
      const authPath = getAgentAuthPath();
      mkdirSync(dirname(authPath), { recursive: true });
      writeFileSync(authPath, JSON.stringify({
        openai: { type: "api_key", key: "sk-keep-openai" },
        groq: { type: "oauth", access: "groq-access-token", refresh: "groq-refresh-token", expires: 1 },
      }));
      const pi = await createPiModelRuntime();
      await pi.login("openrouter", "api_key", { prompt: async () => "sk-or-persisted", notify() {} });
      expect(pi.hasConfiguredAuth("openrouter")).toBe(true);
      expect(JSON.parse(readFileSync(authPath, "utf-8"))).toEqual({
        openai: { type: "api_key", key: "sk-keep-openai" },
        groq: { type: "oauth", access: "groq-access-token", refresh: "groq-refresh-token", expires: 1 },
        openrouter: { type: "api_key", key: "sk-or-persisted" },
      });
      await pi.login("openrouter", "api_key", { prompt: async () => "sk-or-replaced", notify() {} });
      expect(JSON.parse(readFileSync(authPath, "utf-8")).openrouter).toEqual({
        type: "api_key",
        key: "sk-or-replaced",
      });
      if (process.platform !== "win32") expect(statSync(authPath).mode & 0o777).toBe(0o600);
    } finally {
      rmSync(xdg, { recursive: true, force: true });
    }
  });

  it("refuses to clobber an unparseable auth.json", async () => {
    const xdg = isolatedConfigHome();
    try {
      const authPath = getAgentAuthPath();
      mkdirSync(dirname(authPath), { recursive: true });
      writeFileSync(authPath, "{ not json");
      const pi = await createPiModelRuntime();
      await expect(pi.login("openrouter", "api_key", { prompt: async () => "sk-or-new", notify() {} })).rejects.toThrow();
      expect(readFileSync(authPath, "utf-8")).toBe("{ not json");
    } finally {
      rmSync(xdg, { recursive: true, force: true });
    }
  });
});
