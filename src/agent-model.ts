import { normalizeContext, createInitialSystemMessage, getSupportedThinkingLevels, clampThinkingLevel, type ClientIdentity, type Api, type Model } from "@earendil-works/pi-ai";
import type { StreamFn } from "@earendil-works/pi-agent-core";
import { ModelRuntime } from "@earendil-works/pi-coding-agent";
import { chmodSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import {
  getAgentConfigDir,
  type AgentSelection, type AgentThinkingLevel,
} from "./config.js";

export interface AgentProviderInfo {
  id: string;
  name?: string;
}

// Catalog-only callers and test doubles need just the public model metadata.
// The production runtime returns Pi's full model, including provider settings.
export type AgentModelInfo = Pick<Model<Api>, "id" | "provider"> & Partial<Model<Api>>;

export const TT_IDENTITY = {
  attribution: { name: "Tuned Tensor", url: "https://tunedtensor.com", categories: ["cli-agent"] },
} satisfies ClientIdentity;

export function thinkingLevels(model: AgentModelInfo) {
  return getSupportedThinkingLevels(model as Model<Api>);
}

export interface AgentModelRuntime {
  streamSimple?: StreamFn;
  getProviders(): readonly AgentProviderInfo[];
  getModels(provider?: string): readonly AgentModelInfo[];
  getModel(provider: string, model: string): AgentModelInfo | undefined;
  hasConfiguredAuth(provider: string): boolean;
  setRuntimeApiKey?(provider: string, apiKey: string): Promise<void>;
  registerOpenRouterModel?(model: string): void;
}

export function missingProviderAuthMessage(): string {
  return "No API key is saved for the selected model. Run /login, or /model to pick a different one.";
}

export function unknownAgentProviderMessage(provider: string, hint = "Use /login <id> or /model <id>."): string {
  if (provider === "azure-openai-responses") {
    return `Pi renamed provider "azure-openai-responses" to "azure". Rename the provider key in ${getAgentAuthPath()} and ${getAgentModelsPath()} if present, then run \`tt agent configure --provider azure --model <model>\`. If TUNED_TENSOR_AGENT_PROVIDER is set, update it to azure too. Keep the api field "azure-openai-responses" and AZURE_OPENAI_* environment variables unchanged.`;
  }
  return `Unknown provider "${provider}". ${hint}`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function pushSecret(secrets: string[], value: unknown): void {
  if (typeof value !== "string") return;
  const secret = value.trim();
  if (!secret) return;
  if (!secrets.includes(secret)) secrets.push(secret);
}

/**
 * Write a provider API key into TT's agent `auth.json` (Pi's on-disk format).
 * Merges with existing providers. Pi's `setRuntimeApiKey` is in-memory only.
 */
export function persistProviderApiKey(provider: string, apiKey: string, authPath = getAgentAuthPath()): void {
  const key = apiKey.trim();
  if (!key) {
    throw new Error("API key cannot be empty.");
  }
  let stored: Record<string, unknown> = {};
  if (existsSync(authPath)) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(readFileSync(authPath, "utf-8"));
    } catch (error) {
      throw new Error(
        `Failed to read ${authPath}: ${error instanceof Error ? error.message : String(error)}`,
      );
    }
    if (!isRecord(parsed)) {
      throw new Error(`Invalid auth.json: expected an object at ${authPath}`);
    }
    stored = parsed;
  }
  stored[provider] = { type: "api_key", key };
  writePrivateJson(authPath, stored);
}

/** API keys and OAuth tokens from TT's agent auth file, for thread redaction. */
export function readStoredProviderSecrets(authPath = getAgentAuthPath()): string[] {
  if (!existsSync(authPath)) return [];
  let parsed: unknown;
  try {
    parsed = JSON.parse(readFileSync(authPath, "utf-8"));
  } catch {
    return [];
  }
  if (!isRecord(parsed)) return [];
  const secrets: string[] = [];
  for (const credential of Object.values(parsed)) {
    if (!isRecord(credential)) continue;
    if (credential.type === "api_key") {
      pushSecret(secrets, credential.key);
    } else if (credential.type === "oauth") {
      pushSecret(secrets, credential.access);
      pushSecret(secrets, credential.refresh);
    }
  }
  return secrets;
}

export interface ResolvedAgentModel {
  model: AgentModelInfo;
  thinking: AgentThinkingLevel;
}

export function resolveAgentModel(
  runtime: AgentModelRuntime,
  selection: AgentSelection,
): ResolvedAgentModel {
  const resolved = resolveAgentModelDefinition(runtime, selection);
  if (!runtime.hasConfiguredAuth(selection.provider)) {
    throw new Error(missingProviderAuthMessage());
  }
  return resolved;
}

export function resolveAgentModelDefinition(
  runtime: AgentModelRuntime,
  selection: AgentSelection,
  adjustThinking = false,
): ResolvedAgentModel {
  const provider = runtime.getProviders().find(
    (candidate) => candidate.id === selection.provider,
  );
  if (!provider) {
    throw new Error(
      unknownAgentProviderMessage(selection.provider, "Run `tt agent models --all` to list providers and models."),
    );
  }
  if (selection.provider === "openrouter" && !runtime.getModel(selection.provider, selection.model)) {
    runtime.registerOpenRouterModel?.(selection.model);
  }
  const model = runtime.getModel(selection.provider, selection.model);
  if (!model) {
    throw new Error(
      `Unknown model "${selection.provider}/${selection.model}". Run \`tt agent models --provider ${selection.provider} --all\`.`,
    );
  }
  const levels = thinkingLevels(model);
  const thinking = adjustThinking ? clampThinkingLevel(model as Model<Api>, selection.thinking) : selection.thinking;
  if (!levels.includes(thinking)) {
    throw new Error(
      `Model "${selection.provider}/${selection.model}" does not support thinking level ${thinking}. Supported levels: ${levels.join(", ")}.`,
    );
  }
  return { model, thinking };
}

export function getAgentAuthPath(): string {
  return join(getAgentConfigDir(), "auth.json");
}

export function getAgentModelsPath(): string {
  return join(getAgentConfigDir(), "models.json");
}

export async function createPiModelRuntime(): Promise<ModelRuntime & AgentModelRuntime> {
  const agentDir = getAgentConfigDir();
  ensurePrivateDir(agentDir);
  const modelsPath = getAgentModelsPath();
  const authPath = getAgentAuthPath();
  const runtime = await ModelRuntime.create({
    authPath,
    modelsPath,
    allowModelNetwork: false,
  });
  if (existsSync(authPath)) chmodSync(authPath, 0o600);
  return Object.assign(runtime, {
    registerOpenRouterModel(id: string): void {
      if (!id.includes("/") || id.length > 256 || /\s|[\u0000-\u001f]/.test(id)) {
        throw new Error("Use an OpenRouter model ID such as vendor/model-name.");
      }
      if (runtime.getModel("openrouter", id)) return;
      // BYO users may choose a model newer than Pi's offline catalog. Let
      // OpenRouter validate the ID; tt applies no model allowlist.
      runtime.registerProvider("openrouter", {
        ...runtime.getRegisteredProviderConfig("openrouter"),
        baseUrl: runtime.getProvider("openrouter")?.baseUrl ?? "https://openrouter.ai/api/v1",
        api: "openai-completions",
        models: [...runtime.getModels("openrouter"), {
          id,
          name: id,
          reasoning: true,
          input: ["text"],
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
          contextWindow: 32_768,
          maxTokens: 4096,
        }],
      });
    },
  });
}

function ensurePrivateDir(dir: string): void {
  if (!existsSync(dir)) mkdirSync(dir, { recursive: true, mode: 0o700 });
  chmodSync(dir, 0o700);
}

function writePrivateJson(path: string, value: unknown): void {
  ensurePrivateDir(dirname(path));
  writeFileSync(path, JSON.stringify(value, null, 2) + "\n", { mode: 0o600 });
  chmodSync(path, 0o600);
}

/** Optional provider request. No workspace data, credentials in prompts or executable tools. */
export async function checkAgentTools(runtime: AgentModelRuntime, selection: AgentSelection) {
  const { model } = resolveAgentModel(runtime, selection);
  if (!runtime.streamSimple) throw new Error("The runtime cannot stream tool calls.");
  const name = "check_connection";
  const system = createInitialSystemMessage("Test tool calling.", [{
    name, description: "Confirm the test connection.",
    parameters: { type: "object", properties: {}, additionalProperties: false },
  }])!;
  const stream = await runtime.streamSimple(model as Model<Api>, normalizeContext({ messages: [
    system, { role: "user", content: "Call check_connection once with no arguments.", timestamp: Date.now() },
  ] }), { identity: TT_IDENTITY, signal: AbortSignal.timeout(60000), maxTokens: 256 });
  const reply = await stream.result();
  if (reply.stopReason !== "toolUse" || !reply.content.some(part => part.type === "toolCall" && part.name === name)) {
    throw new Error("The provider did not return the test tool call. Check connectivity, credentials and model tool support.");
  }
}
