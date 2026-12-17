import { Command } from "commander";
import type { AgentModelRuntime } from "./agent-model.js";
import type { LocalCommandRuntime } from "./commands/local.js";
import chalk from "chalk";
import { isJsonMode, setJsonMode } from "./output.js";
import { registerSpecCommands } from "./commands/spec.js";
import { registerLocalCommands } from "./commands/local.js";
import { registerAgentCommands } from "./commands/agent.js";
import { registerPipelineCommands } from "./commands/pipeline.js";
import { registerUpgradeCommand } from "./commands/upgrade.js";
import {
  discoverShellContext,
  formatShellContext,
  formatShellStatus,
} from "./shell-context.js";

export function childEnvironment(
  root: { color?: boolean },
  base: NodeJS.ProcessEnv,
): NodeJS.ProcessEnv {
  return {
    ...base,
    ...(root.color === false ? { FORCE_COLOR: "0" } : {}),
  };
}

interface CommandRuntime extends Partial<LocalCommandRuntime> {
  argv?: string[];
  openShell?(): Promise<void>;
  getModelRuntime?(): Promise<AgentModelRuntime>;
}

async function unavailable(): Promise<never> {
  throw new Error("No runtime is bound to this command description.");
}

/** Build the same public tree for execution and introspection. Registration never calls an action. */
export function registerCommandTree(program: Command, version: string, runtime: CommandRuntime): Command {
  const { env = process.env, cwd = process.cwd(), invokeLocal = unavailable,
    getModelRuntime = unavailable, openShell = unavailable } = runtime;
  program
    .name("tt")
    .description("Tuned Tensor — converse, train, and inspect from one local terminal")
    .version(version)
    .option("--json", "Output raw JSON")
    .option("--no-color", "Disable colors")
    .showSuggestionAfterError()
    .hook("preAction", () => {
      const root = program.opts<{ json?: boolean; color?: boolean }>();
      if (root.json) setJsonMode(true);
      if (root.color === false) {
        process.env.FORCE_COLOR = "0";
        chalk.level = 0;
      }
    });

  registerLocalCommands(program, {
    invokeLocal,
    cwd,
    env,
    stdin: runtime.stdin ?? process.stdin,
    stdout: runtime.stdout ?? process.stdout,
    stderr: runtime.stderr ?? process.stderr,
  });
  const commands = program.command("commands").description("List public commands and contracts for the installed CLI");
  const describe = async (path?: string) => {
    const { describeCommands } = await import("./command-catalog.js");
    const result = describeCommands(version, path);
    const output = runtime.stdout ?? process.stdout;
    if (isJsonMode()) output.write(JSON.stringify(result, null, 2) + "\n");
    else if ("command" in result) output.write([result.command.usage, result.command.description, ...result.command.options].join("\n") + "\n");
    else output.write(result.commands.map(entry => entry.path + "  " + entry.description).join("\n") + "\n");
  };
  commands.action(() => describe());
  commands.command("describe <path...>").description("Show the contract for an exact command path")
    .action((path: string[]) => describe(path.join(" ")));
  registerSpecCommands(program, cwd);
  registerPipelineCommands(program);
  registerUpgradeCommand(program, {
    version,
    entrypoint: runtime.argv?.[1] ?? process.argv[1],
    env,
  });
  registerAgentCommands(program, {
    get env() { return childEnvironment(program.opts(), env); },
    output: runtime.stdout ?? process.stdout,
    getRuntime: getModelRuntime,
  });

  program
    .command("status")
    .description("Show local and project context")
    .action(async () => {
      const root = program.opts<{ color?: boolean }>();
      const context = await discoverShellContext({
        cwd,
        env: childEnvironment(root, env),
      });
      const output = runtime.stdout ?? process.stdout;
      if (isJsonMode()) {
        output.write(`${JSON.stringify({ context }, null, 2)}\n`);
        return;
      }
      output.write(`${chalk.bold.hex("#8B5CF6")("Tuned Tensor status")}\n`);
      output.write(`${formatShellStatus(context).join("\n")}\n\n`);
      output.write(`${chalk.bold("Context")}\n`);
      output.write(`${formatShellContext(context).join("\n")}\n`);
    });

  program
    .command("shell")
    .description("Open the conversational terminal")
    .action(openShell);

  program.addHelpText(
    "after",
    `
Examples:
  tt                     Open the conversational terminal (TTY only)
  tt hardware
  tt doctor tunedtensor.json
  tt pipeline run --spec tunedtensor.json --dry-run
  tt serve active
  tt runs list
  tt agent configure --provider openrouter --model <model>
`,
  );

  return program;
}
