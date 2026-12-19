import { Command } from "commander";
import type { AgentModelRuntime } from "./agent-model.js";
import type { LocalCommandRuntime } from "./commands/local.js";
import chalk from "chalk";
import { isJsonMode, setJsonMode } from "./output.js";
import { registerSpecCommands } from "./commands/spec.js";
import { registerLocalCommands } from "./commands/local.js";
import { registerAgentCommands } from "./commands/agent.js";
import { registerPipelineCommands } from "./commands/pipeline.js";
import { registerBenchmarkCommand } from "./commands/benchmark.js";
import { registerUpgradeCommand } from "./commands/upgrade.js";
import {
  discoverShellContext,
  formatShellContext,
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
  const commands = program.command("commands").description("List commands and their options");
  const describe = async (path?: string) => {
    const { describeCommands, isCommandAlias } = await import("./command-catalog.js");
    const result = describeCommands(version, path);
    const output = runtime.stdout ?? process.stdout;
    if (isJsonMode()) output.write(JSON.stringify(result, null, 2) + "\n");
    else if ("command" in result) output.write([result.command.usage, result.command.description, ...result.command.options].join("\n") + "\n");
    else {
      const groups = new Map<string, string[]>();
      for (const entry of result.commands) {
        if (isCommandAlias(entry.path)) continue;
        const [root, subcommand] = entry.path.split(" ") as [string, string?];
        if (!groups.has(root)) groups.set(root, []);
        if (subcommand) groups.get(root)!.push(subcommand);
      }
      const columns = (output as NodeJS.WriteStream).columns || 80;
      for (const [root, commands] of groups) {
        const description = program.commands.find(command => command.name() === root)?.description();
        const rows = [""];
        for (const command of commands) {
          const line = rows.at(-1)!;
          if (line && line.length + command.length + 14 > columns) rows.push(command);
          else rows[rows.length - 1] = line ? `${line}  ${command}` : command;
        }
        output.write(`${chalk.bold(root.padEnd(12))}${rows.join("\n            ") || description}\n`);
      }
      output.write("\nUse tt <command> --help for options.\n");
    }
  };
  commands.action(() => describe());
  commands.command("describe <path...>").description("Show the contract for an exact command path")
    .action((path: string[]) => describe(path.join(" ")));
  registerSpecCommands(program, cwd);
  registerPipelineCommands(program);
  registerBenchmarkCommand(program, cwd);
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
    .description("Show the project, models and latest run")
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
      output.write(`${chalk.bold("Tuned Tensor status")}\n`);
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
  tt                         Chat or run commands
  tt init                    Create a project
  tt pipeline run --dry-run  Preview training
  tt pipeline run            Train and evaluate
  tt runs list               Inspect results
`,
  );

  return program;
}
