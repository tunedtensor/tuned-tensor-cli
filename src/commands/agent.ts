import { Command } from "commander";
import type { AgentModelRuntime } from "../agent-model.js";
import type { AgentThinkingLevel } from "../config.js";
import { isJsonMode } from "../output.js";

export interface AgentCommandsOptions {
  env: NodeJS.ProcessEnv;
  output: NodeJS.WritableStream;
  getRuntime(): Promise<AgentModelRuntime>;
}

export function registerAgentCommands(parent: Command, options: AgentCommandsOptions): void {
  const agent = parent.command("agent").description("Configure the laptop-local TT agent");

  agent.command("status").description("Show the inference provider, model, thinking, and authentication state")
    .action(async () => {
      const runtime = await options.getRuntime();
      const { describeAgentModel } = await import("../agent-control.js");
      const summary = describeAgentModel(runtime, options.env);
      if (!summary) {
        throw new Error(
          "The agent is not configured. Choose your own provider and model with `tt agent configure --provider <provider> --model <model>`, or /login and /model in the tt shell. Workflow commands need no agent.",
        );
      }
      const value = {
        execution: "local",
        provider: summary.provider,
        provider_name: summary.providerName,
        model: summary.model,
        model_name: summary.modelName,
        thinking: summary.thinking,
        authenticated: summary.authenticated,
        supports_thinking: summary.supportsThinking,
      };
      const modelLabel = summary.modelName && summary.modelName !== summary.model
        ? `${summary.modelName} (${summary.provider}/${summary.model})`
        : `${summary.provider}/${summary.model}`;
      options.output.write(isJsonMode()
        ? `${JSON.stringify(value, null, 2)}\n`
        : `Local agent: ${modelLabel} (thinking: ${value.thinking}, auth: ${value.authenticated ? "configured" : "required"})\n`);
    });

  agent.command("models").description("List provider models available to the local agent")
    .option("--provider <provider>", "Filter by provider ID")
    .option("--all", "Include models whose provider auth is not configured")
    .action(async (commandOptions: { provider?: string; all?: boolean }) => {
      const runtime = await options.getRuntime();
      const { listAgentModels } = await import("../agent-control.js");
      const { unknownAgentProviderMessage } = await import("../agent-model.js");
      if (commandOptions.provider && !runtime.getProviders().some((provider) => provider.id === commandOptions.provider)) {
        throw new Error(unknownAgentProviderMessage(commandOptions.provider, "Run `tt agent models --all` to list providers and models."));
      }
      const models = listAgentModels(runtime, {
        provider: commandOptions.provider,
        includeUnauthenticated: commandOptions.all,
      });
      if (isJsonMode()) {
        options.output.write(`${JSON.stringify({ data: models }, null, 2)}\n`);
        return;
      }
      if (models.length === 0) {
        options.output.write("No matching authenticated models. Use --all to inspect the full catalog.\n");
        return;
      }
      for (const model of models) {
        options.output.write(`${model.provider}/${model.id}${model.thinking ? "  thinking" : ""}${model.authenticated ? "" : "  auth required"}\n`);
      }
    });

  agent.command("configure").description("Select your model provider, model, and thinking level")
    .requiredOption("--provider <provider>", "Provider ID")
    .requiredOption("--model <model>", "Model ID")
    .option("--thinking <level>", "off, minimal, low, medium, high, xhigh, or max")
    .option("--check-tools", "Send one synthetic tool request to the selected provider before saving")
    .action(async (commandOptions: { provider: string; model: string; thinking?: string; checkTools?: boolean }) => {
      const { setAgentModel } = await import("../agent-control.js");
      const runtime = await options.getRuntime();
      const thinking = (commandOptions.thinking || "medium") as AgentThinkingLevel;
      if (commandOptions.checkTools) {
        const { checkAgentTools } = await import("../agent-model.js");
        await checkAgentTools(runtime, { provider: commandOptions.provider, model: commandOptions.model, thinking });
      }
      const result = setAgentModel(
        runtime,
        options.env,
        commandOptions.provider,
        commandOptions.model,
        { thinking, adjustThinking: false },
      );
      const value = { execution: "local", ...result.selection,
        context_window: runtime.getModel(result.selection.provider, result.selection.model)?.contextWindow,
        ...(commandOptions.checkTools ? { tool_call_verified: true } : {}),
      };
      options.output.write(isJsonMode()
        ? `${JSON.stringify(value, null, 2)}\n`
        : `Configured local agent: ${result.selection.provider}/${result.selection.model} (thinking: ${result.selection.thinking}).\n`);
    });
}
