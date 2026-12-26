import type { AuthType } from "@earendil-works/pi-ai";
import { SettingsManager } from "@earendil-works/pi-coding-agent";
import { findAgentProvider, listAgentProviders } from "./agent-control.js";
import { unknownAgentProviderMessage, type AgentModelRuntime } from "./agent-model.js";
import { getAgentConfigDir } from "./config.js";
import type { ModelDialog } from "./model-dialog.js";
import { sanitizeTerminalText } from "./terminal-markdown.js";

const clean = (text: string) => sanitizeTerminalText(text).replace(/\s+/g, " ").trim();

export async function signIn(runtime: AgentModelRuntime, dialog: ModelDialog, providerId?: string) {
  const provider = providerId ? findAgentProvider(runtime, providerId) : undefined;
  if (providerId && !provider) throw new Error(unknownAgentProviderMessage(providerId));
  const available = new Map(runtime.getProviders().map(p => [p.id, p.auth]));
  const methods = (provider ? [provider] : listAgentProviders(runtime)).flatMap(choice => {
    const auth = available.get(choice.id);
    const current = choice.authenticated && (runtime.isUsingOAuth?.(choice.id) ? "oauth" : "api_key");
    const method = (type: AuthType, label: string) => ({
      provider: choice.id, type, value: `${choice.id}/${type}`, label: clean(label),
      description: clean(choice.id) + (current === type ? " · configured" : ""),
    });
    return [
      ...(auth?.oauth ? [method("oauth", auth.oauth.loginLabel ?? auth.oauth.name)] : []),
      ...(auth?.apiKey?.login ? [method("api_key", auth.apiKey.name)] : []),
    ];
  });
  if (!runtime.login || !methods.length) throw new Error("No interactive login available. Check the provider’s environment or models.json.");
  const value = methods.length === 1 ? methods[0]!.value
    : await dialog.pick(provider ? `Connect ${provider.name}` : "Connect a provider", methods);
  const selected = methods.find(item => item.value === value)!;
  const dir = getAgentConfigDir();
  await runtime.login(selected.provider, selected.type, dialog, {
    agentName: "Tuned Tensor",
    getDeviceId: () => SettingsManager.create(dir, dir, { projectTrusted: false }).getOrCreateDeviceId(),
  });
  return selected.provider;
}

const normalizedName = (text: string) => text.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
const byVersion = new Intl.Collator("en", { numeric: true });

// Prefer newer versions, but list the base ID before its hyphenated variants.
function compareModelLabels(a: string, b: string) {
  const left = a.split("-");
  const right = b.split("-");
  for (let i = 0; i < Math.min(left.length, right.length); i++) {
    const order = byVersion.compare(right[i]!, left[i]!);
    if (order) return order;
  }
  return left.length - right.length;
}

export function modelItems(runtime: AgentModelRuntime, current?: string, provider?: string) {
  const providers = listAgentProviders(runtime).sort((a, b) => Number(b.authenticated) - Number(a.authenticated));
  const order = new Map(providers.map((p, index) => [p.id, index]));
  const available = runtime.getAvailableSnapshot?.();
  const catalog = runtime.getModels(provider);
  const usable = available && new Set(available.map(m => `${m.provider}/${m.id}`));
  return catalog
    .filter(m => !runtime.hasConfiguredAuth(m.provider) || !usable || usable.has(`${m.provider}/${m.id}`))
    .map(m => {
      const value = `${m.provider}/${m.id}`;
      // Keep related models together, with higher version numbers first.
      const family = m.id.match(/^\D*(?=\d)/)?.[0] ?? "\uffff";
      const signedIn = runtime.hasConfiguredAuth(m.provider);
      const name = m.name && normalizedName(m.name) !== normalizedName(m.id)
        ? clean(m.name) : "";
      return {
        value, label: clean(provider ? m.id : value),
        description: value === current && signedIn ? "active" : name,
        action: signedIn ? "select" : "sign in",
        order: value === current ? -1 : order.get(m.provider) ?? providers.length,
        family, rank: m.rank ?? 0,
      };
    })
    .sort((a, b) => a.order - b.order || a.rank - b.rank
      || byVersion.compare(a.family, b.family) || compareModelLabels(a.label, b.label));
}

export async function pickModel(
  runtime: AgentModelRuntime, dialog: ModelDialog, current?: string, provider?: string, query?: string,
) {
  const items = () => modelItems(runtime, current, provider);
  // Pi manages freshness, provider-specific availability and its on-disk cache.
  // Initial shell startup and ordinary chat stay offline until a request is sent.
  const providers = listAgentProviders(runtime)
    .filter(p => p.authenticated && (!provider || provider === p.id)).map(p => p.id);
  const refresh = runtime.refresh && providers.length > 0 && process.env.PI_OFFLINE === undefined
    ? async (signal: AbortSignal) => {
      const result = await runtime.refresh!({ providers, signal: AbortSignal.any([signal, AbortSignal.timeout(10000)]) });
      return { items: items(), failed: result.aborted || result.errors.size > 0 };
    } : undefined;
  return dialog.pick(provider ? `Choose a model · ${provider}` : "Choose a model", items(), { query, refresh });
}
