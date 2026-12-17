import {
  chmod,
  lstat,
  mkdir,
  readFile,
  readdir,
  stat,
  unlink,
  writeFile,
} from "node:fs/promises";
import { randomUUID } from "node:crypto";
import { renameAtomicFile } from "./local-runtime/atomic-rename.js";
import { join } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { AgentAction, AgentThread } from "./agent-client.js";
import type { ConversationSummary } from "./agent-context.js";

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const DEFAULT_MAX_THREAD_BYTES = 1_000_000;
const DEFAULT_MAX_MESSAGES = 200;
const DEFAULT_MAX_ACTIONS = 200;
const DEFAULT_MAX_THREADS = 100;
const DEFAULT_MAX_CLAIMS = 1_000;

export interface StoredAgentThread {
  thread: AgentThread;
  messages: unknown[];
  actions: AgentAction[];
  summary?: ConversationSummary;
}

export interface LocalAgentStoreOptions {
  secretValues?: readonly string[];
  /** Re-read on each persist so /login keys saved later are still redacted. */
  secretValueProvider?: () => readonly string[];
  maxThreadBytes?: number;
  maxMessages?: number;
  maxActions?: number;
  maxThreads?: number;
  maxClaims?: number;
}

function assertThreadId(id: string): void {
  if (!UUID.test(id)) throw new Error("Invalid local agent thread ID.");
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

// Older threads may lack usage and timestamps. Validate the parts TT
// reads on resume and allow Pi's additional provider-specific fields.
export function isTranscriptMessage(value: unknown): value is AgentMessage {
  if (!isRecord(value)) return false;
  const { role, content } = value;
  if (role === "system" || role === "user") {
    if (typeof content === "string") return true;
  } else if (role === "toolResult") {
    if (typeof value.toolCallId !== "string" || typeof value.toolName !== "string") return false;
  } else if (role !== "assistant") return false;
  return Array.isArray(content) && content.every(part => {
    if (!isRecord(part)) return false;
    switch (part.type) {
      case "text": return typeof part.text === "string";
      case "image": return typeof part.data === "string";
      case "thinking": return role === "assistant" && typeof part.thinking === "string";
      case "toolCall": return role === "assistant" && typeof part.name === "string" && typeof part.id === "string";
      default: return false;
    }
  });
}

function scrub(value: unknown, secrets: readonly string[]): unknown {
  if (typeof value === "string") {
    return secrets.reduce(
      (text, secret) => secret ? text.replaceAll(secret, "[REDACTED]") : text,
      value,
    );
  }
  if (Array.isArray(value)) return value.map((entry) => scrub(entry, secrets));
  if (isRecord(value)) {
    return Object.fromEntries(
      Object.entries(value).map(([key, entry]) => [key, scrub(entry, secrets)]),
    );
  }
  return value;
}

export class LocalAgentStore {
  private readonly threadsDir: string;
  private readonly claimsDir: string;
  private readonly secrets: readonly string[];
  private readonly secretValueProvider: (() => readonly string[]) | undefined;
  private readonly maxThreadBytes: number;
  private readonly maxMessages: number;
  private readonly maxActions: number;
  private readonly maxThreads: number;
  private readonly maxClaims: number;

  constructor(
    private readonly rootDir: string,
    options: LocalAgentStoreOptions = {},
  ) {
    this.threadsDir = join(rootDir, "threads");
    this.claimsDir = join(rootDir, "action-claims");
    this.secrets = options.secretValues?.filter(Boolean) ?? [];
    this.secretValueProvider = options.secretValueProvider;
    this.maxThreadBytes = options.maxThreadBytes ?? DEFAULT_MAX_THREAD_BYTES;
    this.maxMessages = options.maxMessages ?? DEFAULT_MAX_MESSAGES;
    this.maxActions = options.maxActions ?? DEFAULT_MAX_ACTIONS;
    this.maxThreads = options.maxThreads ?? DEFAULT_MAX_THREADS;
    this.maxClaims = options.maxClaims ?? DEFAULT_MAX_CLAIMS;
  }

  redact<T>(value: T): T {
    let extra: readonly string[] = [];
    try {
      extra = this.secretValueProvider?.() ?? [];
    } catch {
      extra = [];
    }
    return scrub(value, [...this.secrets, ...extra]) as T;
  }

  private async ensureDirectories(): Promise<void> {
    await mkdir(this.rootDir, { recursive: true, mode: 0o700 });
    await chmod(this.rootDir, 0o700);
    await mkdir(this.threadsDir, { recursive: true, mode: 0o700 });
    await chmod(this.threadsDir, 0o700);
    await mkdir(this.claimsDir, { recursive: true, mode: 0o700 });
    await chmod(this.claimsDir, 0o700);
  }

  private path(id: string): string {
    assertThreadId(id);
    return join(this.threadsDir, `${id}.json`);
  }

  private serializeWithinQuota(state: StoredAgentThread): string {
    const active = state.actions.filter((action) =>
      action.status === "proposed" || action.status === "executing" || action.status === "outcome_unknown"
    );
    const terminal = state.actions.filter((action) => !active.includes(action));
    // Pi sends content to the model. Do not store a second, parsed copy of it.
    const messages = state.messages.map(message => {
      if (!isRecord(message) || message.role !== "toolResult") return message;
      const { details, ...rest } = message;
      return isRecord(details) && typeof details.actionId === "string"
        ? { ...rest, details: { actionId: details.actionId } } : rest;
    });
    const compact: StoredAgentThread = this.redact({
      thread: state.thread, messages,
      actions: [...active, ...terminal.slice(Math.max(0, state.actions.length - this.maxActions))],
      ...(state.summary ? { summary: state.summary } : {}),
    });
    const serialize = () => JSON.stringify(compact, null, 2) + "\n";
    let serialized = serialize();
    while (compact.messages.length > this.maxMessages || Buffer.byteLength(serialized) > this.maxThreadBytes) {
      if (!compact.messages.length) break;
      // Drop complete turns. If only the latest turn remains, omit its tool
      // exchanges together, preserving the user's request and plain replies.
      const next = compact.messages.findIndex((m, i) => i > 0 && isRecord(m) && m.role === "user");
      const keep = compact.messages.map((message, index) => {
        if (next > 0) return index >= next;
        if (!isRecord(message)) return false;
        if (message.role === "user") return true;
        return message.role === "assistant" && Array.isArray(message.content)
          && !message.content.some(part => isRecord(part) && part.type === "toolCall");
      });
      if (keep.every(Boolean)) {
        throw new Error("The latest request and reply exceed the local storage quota. Use a smaller request or /new.");
      }
      if (compact.summary) {
        const retained = (end: number) => keep.slice(0, end).filter(Boolean).length;
        compact.summary.messageCount = retained(compact.summary.messageCount);
        if (compact.summary.usageStart !== undefined) compact.summary.usageStart = retained(compact.summary.usageStart);
      }
      compact.messages = compact.messages.filter((_, i) => keep[i]);
      serialized = serialize();
    }
    if (Buffer.byteLength(serialized) > this.maxThreadBytes) {
      throw new Error("Local agent state exceeds its bounded storage quota.");
    }
    return serialized;
  }

  private async pruneDirectory(
    directory: string,
    suffix: RegExp,
    maximum: number,
    preserve?: string,
  ): Promise<void> {
    const entries = await Promise.all((await readdir(directory))
      .filter((name) => suffix.test(name) && name !== preserve)
      .map(async (name) => ({ name, modified: (await stat(join(directory, name))).mtimeMs })));
    entries.sort((a, b) => a.modified - b.modified);
    const keepOther = Math.max(0, maximum - (preserve ? 1 : 0));
    for (const entry of entries.slice(0, Math.max(0, entries.length - keepOther))) {
      await unlink(join(directory, entry.name));
    }
  }

  private async pruneThreads(preserve: string): Promise<void> {
    const names = (await readdir(this.threadsDir))
      .filter((name) => /^[0-9a-f-]{36}\.json$/i.test(name));
    if (names.length <= this.maxThreads) return;
    const protectedNames = new Set([preserve]);
    for (const name of names) {
      if (name === preserve) continue;
      try {
        const state = await this.load(name.slice(0, -5));
        if (state.actions.some((action) =>
          action.status === "proposed" ||
          action.status === "executing" ||
          action.status === "outcome_unknown"
        )) {
          protectedNames.add(name);
        }
      } catch {
        // A damaged transcript may still contain outstanding approvals.
        protectedNames.add(name);
      }
    }
    const candidates = await Promise.all(names
      .filter((name) => !protectedNames.has(name))
      .map(async (name) => ({
        name,
        modified: (await stat(join(this.threadsDir, name))).mtimeMs,
      })));
    candidates.sort((a, b) => a.modified - b.modified);
    const keep = Math.max(0, this.maxThreads - protectedNames.size);
    for (const entry of candidates.slice(0, Math.max(0, candidates.length - keep))) {
      await unlink(join(this.threadsDir, entry.name));
    }
  }

  async save(state: StoredAgentThread): Promise<void> {
    assertThreadId(state.thread.id);
    await this.ensureDirectories();
    const destination = this.path(state.thread.id);
    const temporary = join(
      this.threadsDir,
      `.${state.thread.id}.${randomUUID()}.tmp`,
    );
    let serialized: string;
    try {
      serialized = this.serializeWithinQuota(state);
    } catch (error) {
      if (error instanceof Error) throw error;
      throw new Error("Local agent conversation could not be serialized.");
    }
    await writeFile(temporary, serialized, { mode: 0o600, flag: "wx" });
    await chmod(temporary, 0o600);
    await renameAtomicFile(temporary, destination);
    await this.pruneThreads(`${state.thread.id}.json`);
  }

  async claimAction(actionId: string): Promise<void> {
    assertThreadId(actionId);
    await this.ensureDirectories();
    const path = join(this.claimsDir, `${actionId}.claim`);
    try {
      await writeFile(path, `${new Date().toISOString()}\n`, {
        mode: 0o600,
        flag: "wx",
      });
      await chmod(path, 0o600);
      await this.pruneDirectory(
        this.claimsDir,
        /^[0-9a-f-]{36}\.claim$/i,
        this.maxClaims,
        `${actionId}.claim`,
      );
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "EEXIST") {
        throw new Error(`Action ${actionId} is already being or has been settled.`);
      }
      throw error;
    }
  }

  async load(id: string): Promise<StoredAgentThread> {
    const path = this.path(id);
    const info = await lstat(path);
    if (!info.isFile() || info.isSymbolicLink()) {
      throw new Error("Invalid local agent thread file.");
    }
    const parsed = JSON.parse(await readFile(path, "utf8")) as unknown;
    if (!isRecord(parsed) || !isRecord(parsed.thread) || parsed.thread.id !== id ||
      !Array.isArray(parsed.messages) || !Array.isArray(parsed.actions) ||
      !parsed.messages.every(isTranscriptMessage) ||
      !parsed.actions.every(action => isRecord(action) && typeof action.id === "string")) {
      throw new Error("Local agent thread file is malformed.");
    }
    if (parsed.summary !== undefined && (!isRecord(parsed.summary)
      || typeof parsed.summary.text !== "string" || !parsed.summary.text.trim()
      || !Number.isInteger(parsed.summary.messageCount) || (parsed.summary.messageCount as number) < 0
      || (parsed.summary.messageCount as number) > parsed.messages.length
      || (parsed.summary.usageStart !== undefined && (!Number.isInteger(parsed.summary.usageStart)
        || (parsed.summary.usageStart as number) < (parsed.summary.messageCount as number)
        || (parsed.summary.usageStart as number) > parsed.messages.length)))) {
      throw new Error("Local agent conversation summary is malformed.");
    }
    const state = parsed as unknown as StoredAgentThread;
    // Upgrade legacy checkpoints once. Subsequent saves retain this boundary,
    // so newly measured usage remains valid across future resumed turns.
    if (state.summary && state.summary.usageStart === undefined) state.summary.usageStart = state.messages.length;
    return state;
  }

  async list(): Promise<StoredAgentThread[]> {
    await this.ensureDirectories();
    const names = await readdir(this.threadsDir);
    const states: StoredAgentThread[] = [];
    for (const name of names) {
      const match = /^([0-9a-f-]{36})\.json$/i.exec(name);
      if (!match || !UUID.test(match[1]!)) continue;
      try {
        states.push(await this.load(match[1]!));
      } catch {
        // One corrupt entry must not make all durable conversations unavailable.
      }
    }
    return states.sort((a, b) =>
      b.thread.updated_at.localeCompare(a.thread.updated_at)
    );
  }
}
