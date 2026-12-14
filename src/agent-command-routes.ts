import { Value } from "typebox/value";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import { datasetSplitOptionsSchema } from "./local-runtime/dataset-split.js";
import { commandRequestSchema } from "./agent-command-action.js";

// Reuse the exact proposal builders and approval operations of high-impact
// tools. These commands must never fall through to the general child runner.
export const protectedCommands = new Map([
  ["pipeline run", "prepare_pipeline_run"], ["pipeline start", "prepare_background_run"],
  ["pipeline cancel", "prepare_cancel_background_run"],
  ["models prefetch", "prepare_download"], ["datasets prefetch", "prepare_download"],
  ["datasets split", "prepare_dataset_split"],
  ["models activate", "prepare_activate_local_model"], ["models rollback", "prepare_rollback_local_model"],
  ["serve", "prepare_serve_local_model"], ["models serve", "prepare_serve_local_model"],
]);

export async function routeProtectedCommand(raw: unknown, tools: AgentTool[], signal?: AbortSignal) {
  const { command, args, save_as } = commandRequestSchema.parse(raw);
  let tool = protectedCommands.get(command);
  if (!tool) return undefined;
  if (save_as) throw new Error("This action already records its outcome. Omit save_as.");
  const options = new Map<string, string>();
  const positional: string[] = [];
  for (let i = 0; i < args.length; i++) {
    const arg = args[i]!;
    if (!arg.startsWith("-")) {
      positional.push(arg);
      continue;
    }
    if (options.has(arg)) throw new Error("Duplicate option.");
    const value = arg === "--dry-run" ? "true" : args[++i];
    if (!value || value.startsWith("-")) throw new Error("Missing option value.");
    options.set(arg, value);
  }
  const take = (key: string) => {
    const value = options.get(key);
    options.delete(key);
    return value;
  };
  const params: Record<string, unknown> = {};
  if (command === "pipeline run" || command === "pipeline start") {
    const spec = take("--spec");
    if (spec) params.spec_path = spec;
    if (command === "pipeline start" || !take("--dry-run")) {
      tool = "prepare_background_run";
      const reason = take("--reason");
      if (!reason) throw new Error("Real training requires an approved dry-run and pipeline start --reason with the user's reason.");
      params.reason = reason;
    }
  } else if (command === "pipeline cancel") {
    params.id = positional.shift();
    params.reason = take("--reason");
  } else if (command.endsWith(" prefetch")) {
    params.kind = command.startsWith("models") ? "base_model" : "dataset";
    if (positional.length) params.spec_path = positional.shift();
    const repo = take("--repo");
    if (repo) {
      const source: Record<string, string> = { repo };
      for (const key of ["revision", "training", "validation", "test"]) {
        const value = take("--" + key);
        if (value) source[key] = value;
      }
      params.source = source;
    }
  } else if (command === "datasets split") {
    const split: Record<string, unknown> = { file: positional.shift() };
    for (const key of ["output", "train", "validation", "test", "seed", "method", "group-by", "stratify-by"]) {
      const value = take("--" + key);
      if (value) split[key.replace("-", "_")] = ["train", "validation", "test"].includes(key) ? Number(value) : value;
    }
    Object.assign(params, datasetSplitOptionsSchema.parse(split));
  } else if (command !== "models rollback") {
    const model = positional.shift();
    if (!model || !/^(?:local-)?[0-9a-f-]{36}$/i.test(model)) throw new Error("Use the exact reviewed adapter run ID or local-<run ID>.");
    params.run_id = model.replace(/^local-/, "");
    if (tool === "prepare_serve_local_model") {
      const port = take("--port");
      if (port) params.port = Number(port);
      const spec = take("--spec");
      if (spec) params.spec_path = spec;
    }
  }
  if (options.size || positional.length) throw new Error("Unsupported argument for a protected action. Use its dedicated tool.");
  const handler = tools.find(t => t.name === tool);
  if (!handler) throw new Error("The required agent capability is unavailable in this session.");
  if (!Value.Check(handler.parameters, params)) throw new Error("Invalid arguments for " + tool + ".");
  const result = await handler.execute("command-route", params, signal);
  const part = result.content[0];
  if (part?.type !== "text") throw new Error("Missing proposal receipt.");
  return JSON.parse(part.text) as unknown;
}
