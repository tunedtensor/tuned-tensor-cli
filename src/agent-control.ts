import { fuzzyFilter } from "@earendil-works/pi-tui";
import {
  thinkingLevels,
  resolveAgentModel,
  resolveAgentModelDefinition,
  type AgentModelRuntime,
} from "./agent-model.js";
import {
  AGENT_THINKING_LEVELS,
  getAgentSelection,
  updateConfig,
  type AgentSelection,
  type AgentThinkingLevel,
} from "./config.js";

/**
 * Functions for reading and changing the laptop-local TT agent model. Both
 * the `tt agent ...` commands and the `/model` shell command are thin wrappers
 * over these functions.
 */

/** Prioritize common providers without restricting the catalog. */
export const FEATURED_AGENT_PROVIDERS = [
  "openai",
  "openrouter",
] as const;

const FEATURED_PROVIDER_INDEX = new Map<string, number>(
  FEATURED_AGENT_PROVIDERS.map((id, index) => [id, index]),
);

export interface AgentProviderChoice {
  id: string;
  name: string;
  authenticated: boolean;
}

export interface AgentModelChoice {
  provider: string;
  id: string;
  name: string;
  authenticated: boolean;
  thinking: boolean;
}

export interface AgentModelSummary {
  provider: string;
  providerName?: string;
  model: string;
  modelName?: string;
  thinking: AgentThinkingLevel;
  authenticated: boolean;
  supportsThinking: boolean;
}

export interface SetAgentModelOptions {
  thinking?: AgentThinkingLevel;
  /**
   * When true (the default for quick switching), Pi selects the nearest
   * supported level. When false, an incompatible thinking level
   * raises an error instead.
   */
  adjustThinking?: boolean;
}

export interface SetAgentModelResult {
  selection: AgentSelection;
  adjustedThinking: boolean;
}

export interface ListAgentModelsOptions {
  provider?: string;
  includeUnauthenticated?: boolean;
  /** Free-text filter matched against provider/model/name. */
  query?: string;
  /** Cap the returned list after relevance/alphabetic ordering. */
  limit?: number;
}

function modelKey(model: { provider: string; id: string }): string {
  return `${model.provider}/${model.id}`;
}

export function listAgentProviders(
  runtime: AgentModelRuntime,
): AgentProviderChoice[] {
  return runtime
    .getProviders()
    .map((provider): AgentProviderChoice => ({
      id: provider.id,
      name: provider.name ?? provider.id,
      authenticated: runtime.hasConfiguredAuth(provider.id),
    }))
    .sort((left, right) => {
      const leftRank = FEATURED_PROVIDER_INDEX.get(left.id);
      const rightRank = FEATURED_PROVIDER_INDEX.get(right.id);
      if (leftRank !== undefined || rightRank !== undefined) {
        return (leftRank ?? Number.MAX_SAFE_INTEGER) - (rightRank ?? Number.MAX_SAFE_INTEGER)
          || left.id.localeCompare(right.id);
      }
      return left.id.localeCompare(right.id);
    });
}

export function findAgentProvider(
  runtime: AgentModelRuntime,
  id: string,
): AgentProviderChoice | undefined {
  const needle = id.trim().toLowerCase();
  if (!needle) return undefined;
  return listAgentProviders(runtime).find((provider) => provider.id.toLowerCase() === needle);
}

export function listAgentModels(
  runtime: AgentModelRuntime,
  options: ListAgentModelsOptions = {},
): AgentModelChoice[] {
  const available = runtime.getAvailableSnapshot?.();
  const catalog = available && !options.includeUnauthenticated
    ? available.filter(model => !options.provider || model.provider === options.provider)
    : runtime.getModels(options.provider);
  let models: AgentModelChoice[] = catalog
    .filter((model) =>
      (options.includeUnauthenticated || runtime.hasConfiguredAuth(model.provider))
    )
    .map((model): AgentModelChoice => ({
      provider: model.provider,
      id: model.id,
      name: model.name ?? model.id,
      authenticated: runtime.hasConfiguredAuth(model.provider),
      thinking: thinkingLevels(model).some(level => level !== "off"),
    }));

  models.sort((left, right) => modelKey(left).localeCompare(modelKey(right)));
  if (options.query) {
    models = fuzzyFilter(models, options.query, model => `${modelKey(model)} ${model.name}`);
  }
  if (options.limit !== undefined && options.limit > 0) {
    models = models.slice(0, options.limit);
  }
  return models;
}

export function describeAgentModel(
  runtime: AgentModelRuntime,
  env: Readonly<NodeJS.ProcessEnv>,
): AgentModelSummary | undefined {
  const selection = getAgentSelection(env);
  if (!selection) return undefined;
  const resolved = resolveAgentModelDefinition(runtime, selection, true);
  const providerName = runtime
    .getProviders()
    .find((provider) => provider.id === selection.provider)?.name;
  return {
    provider: selection.provider,
    providerName,
    model: selection.model,
    modelName: resolved.model.name,
    thinking: resolved.thinking,
    authenticated: runtime.hasConfiguredAuth(selection.provider),
    supportsThinking: thinkingLevels(resolved.model).some(level => level !== "off"),
  };
}

export function setAgentModel(
  runtime: AgentModelRuntime,
  env: Readonly<NodeJS.ProcessEnv>,
  provider: string,
  model: string,
  options: SetAgentModelOptions = {},
): SetAgentModelResult {
  const current = getAgentSelection(env);
  const requestedThinking = options.thinking ?? current?.thinking ?? "medium";
  if (!AGENT_THINKING_LEVELS.includes(requestedThinking)) {
    throw new Error(
      `Agent thinking must be one of: ${AGENT_THINKING_LEVELS.join(", ")}`,
    );
  }

  const requested = { provider, model, thinking: requestedThinking };
  const { thinking, model: selected } = resolveAgentModel(runtime, requested, options.adjustThinking ?? true);
  if (selected.contextWindow !== undefined && selected.contextWindow < 8192) {
    throw new Error("TT chat needs at least 8192 tokens for tools and replies. Check the endpoint and models.json contextWindow.");
  }
  const selection = { provider, model, thinking };
  updateConfig({ agent: selection });
  return { selection, adjustedThinking: thinking !== requestedThinking };
}
