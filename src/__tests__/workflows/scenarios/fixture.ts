import { createAssistantMessageEventStream } from "@earendil-works/pi-ai";
import { join } from "node:path";
import type { StreamFn } from "@earendil-works/pi-agent-core";
import { vi } from "vitest";
import { TunedTensorAgentSession } from "../../../agent.js";
import { LocalAgentStore } from "../../../agent-store.js";
import { createLocalAgentClient } from "../../../local-agent-client.js";
import type { LocalPipelineCommandRunner } from "../../../local-pipeline-action.js";
import type { BackgroundRunExecutor } from "../../../local-background-run-action.js";

type Context = Parameters<StreamFn>[1];
type Message = Awaited<ReturnType<Awaited<ReturnType<StreamFn>>["result"]>>;
type ToolArgs = Extract<Message["content"][number], { type: "toolCall" }>["arguments"];
type Call = { tool: string; args: ToolArgs };
export type Reply = string | Call | Call[] | { error: string };

// Only the provider stream is scripted. Pi still validates arguments, executes
// the real tools, feeds their results back to the model, and enforces its budget.
export function conversation(
  root: string,
  replies: Reply[] | ((context: Context, call: number) => Reply),
  runCommand?: LocalPipelineCommandRunner,
  backgroundRuns?: BackgroundRunExecutor,
  limits?: { contextWindow: number; maxTokens: number },
) {
  const contexts: Context[] = [];
  const streamSimple = vi.fn((_model: unknown, context: Context, _options?: Parameters<StreamFn>[2]) => {
    const call = contexts.length;
    contexts.push({ ...context, messages: structuredClone(context.messages) });
    const reply = typeof replies === "function" ? replies(context, call) : replies[call];
    if (reply === undefined) throw new Error(`Unexpected model call ${call + 1}`);
    const calls = Array.isArray(reply) ? reply : typeof reply !== "string" && "tool" in reply ? [reply] : [];
    const message: Message = {
      role: "assistant",
      api: "openai-completions",
      provider: "fixture",
      model: "scripted",
      timestamp: Date.now(),
      usage: {
        input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      },
      content: typeof reply === "string"
        ? [{ type: "text", text: reply }]
        : calls.map(({ tool, args }, index) => ({
          type: "toolCall", id: `call-${call}-${index}`, name: tool, arguments: args,
        })),
      stopReason: typeof reply === "string" ? "stop" : calls.length ? "toolUse" : "error",
      ...(typeof reply !== "string" && "error" in reply ? { errorMessage: reply.error } : {}),
    };
    const stream = createAssistantMessageEventStream();
    stream.push({ type: "start", partial: message });
    if (typeof reply === "string") {
      stream.push({ type: "text_delta", contentIndex: 0, delta: reply, partial: message });
    }
    stream.push(message.stopReason === "error"
      ? { type: "error", reason: "error", error: message }
      : { type: "done", reason: typeof reply === "string" ? "stop" : "toolUse", message });
    return stream;
  });
  const store = new LocalAgentStore(join(root, "agent"));
  const newClient = () => createLocalAgentClient({
    store,
    workspaceRoot: root,
    selection: { provider: "fixture", model: "scripted", thinking: "off" },
    modelRuntime: {
      getProviders: () => [{ id: "fixture" }],
      getModels: () => [{ id: "scripted", provider: "fixture" }],
      getModel: () => ({ id: "scripted", provider: "fixture", ...limits }),
      hasConfiguredAuth: () => true,
      streamSimple,
    },
    toolApi: { propose: async (action) => action },
    runPipelineCommand: runCommand,
    backgroundRuns,
  });
  const client = newClient();
  const output: string[] = [];
  const errors: string[] = [];
  const newSession = () => new TunedTensorAgentSession({
    client,
    io: { write: (text) => output.push(text), writeError: (text) => errors.push(text), clear: () => {} },
  });
  return { client, newClient, store, session: newSession(), newSession, output, errors, contexts, streamSimple };
}
