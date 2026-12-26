import { Command } from "commander";
import { registerCommandTree } from "./command-tree.js";
import { SPEC_OPERATIONS } from "./commands/spec.js";
import { COMMAND_DEFINITIONS, COMMAND_GROUPS, type CliCommandDefinition } from "./local-runtime/cli-definitions.js";

export type WorkflowMode = "local";

export type CommandGroup =
  | "Workflow"
  | "Inspect"
  | "Serving";

export interface CatalogCommand {
  path: string;
  description: string;
  usage: string;
  options: string[];
  arguments?: string[];
  aliases?: string[];
  group: CommandGroup;
  modes: readonly WorkflowMode[];
}

const SPEC_HELP: Record<string, string> = {
  view: "Read a formatted spec summary",
  show: "Print the source JSON",
  validate: "Check the spec document",
  diff: "Compare reviewed changes",
  history: "List reviewed edits",
};

function groupFor(path: string): CommandGroup {
  const [root = "", op = ""] = path.split(" ");
  if (root === "models") {
    if (op === "predict") return "Workflow";
    return op === "list" || op === "get" ? "Inspect" : "Serving";
  }
  if (root === "serve") return "Serving";
  if (root === "shell") return "Inspect";
  if (["commands", "runs", "assets", "agent", "hardware", "info", "status", "upgrade"].includes(root)) return "Inspect";
  if (root === "pipeline" && ["list", "status", "logs"].includes(op)) return "Inspect";
  return "Workflow";
}

function localEntry(path: string, definition: CliCommandDefinition): CatalogCommand {
  return {
    path, group: groupFor(path), modes: ["local"],
    description: definition.description, usage: definition.usage,
    options: definition.options.map(({ name, value, description }) =>
      [name, ...(value ? [`<${value}>`] : []), description].join(" ")),
  };
}

/** Read registered metadata only. Never parse argv, invoke a handler or spawn tt for help. */
export function buildCommandCatalog(program: Command): CatalogCommand[] {
  const entries: CatalogCommand[] = [];
  function visit(parent: Command, prefix: string) {
    const visible = parent.createHelp().visibleCommands(parent);
    for (const child of parent.commands) {
      if (!visible.includes(child)) continue;
      const path = prefix + child.name();
      const group = Object.hasOwn(COMMAND_GROUPS, path) ? COMMAND_GROUPS[path] : undefined;
      const definition = Object.hasOwn(COMMAND_DEFINITIONS, path) ? COMMAND_DEFINITIONS[path] : undefined;
      if (group) {
        for (const [name, detail] of Object.entries(group.subcommands)) {
          entries.push(localEntry(path + " " + name, detail));
        }
      } else if (definition) {
        entries.push(localEntry(path, definition));
      } else if (child.commands.length && path !== "commands") {
        visit(child, path + " ");
      } else {
        const help = child.createHelp();
        const entry: CatalogCommand = {
          path, group: groupFor(path), modes: ["local"],
          description: child.description(), usage: ("tt " + path + " " + child.usage()).trim(),
          aliases: child.aliases().map(alias => prefix + alias),
          arguments: child.registeredArguments.map(arg => help.argumentTerm(arg) + " " + help.argumentDescription(arg)),
          options: help.visibleOptions(child).filter(option => child.options.includes(option)).map(option =>
            [option.flags, option.mandatory ? "(required)" : "", help.optionDescription(option)].filter(Boolean).join(" ")),
        };
        entries.push(entry);
        if (child.commands.length) visit(child, path + " ");
        // spec uses an operation argument rather than Commander subcommands.
        if (path === "spec") {
          for (const op of SPEC_OPERATIONS) {
            entries.push({ ...entry, path: path + " " + op, description: SPEC_HELP[op]!,
              usage: `tt spec ${op} [path]`, arguments: entry.arguments?.slice(1) });
          }
        }
      }
    }
  }
  visit(program, "");
  return entries;
}

const tree = registerCommandTree(new Command(), "catalog", {});
export const GLOBAL_OPTIONS = tree.createHelp().visibleOptions(tree).map(o => o.flags + " " + o.description);
export const COMMAND_CATALOG: readonly CatalogCommand[] = buildCommandCatalog(tree);

export const CONVERSATION_COMMANDS = [
  { path: "/new", description: "Start a conversation" },
  { path: "/threads", description: "List recent conversations" },
  { path: "/resume", description: "Continue a conversation by ID", args: "<id>" },
  { path: "/approve", description: "Approve a pending action", args: "[id]" },
  { path: "/reject", description: "Reject a pending action", args: "[id]" },
] as const;

export const SLASH_COMMANDS = [
  { path: "/model", description: "Search models and switch providers" },
  { path: "/login", description: "Sign in or enter an API key" },
  { path: "/spec", description: "Read the spec or inspect a section" },
  { path: "/status", description: "Show project, models and latest run" },
  { path: "/system", description: "Check live usage and training capacity" },
  { path: "/cd", description: "Change directory", args: "<path>" },
  { path: "/clear", description: "Clear the terminal" },
  { path: "/exit", description: "Leave TT" },
  { path: "/help", description: "Find a command", args: "[word]" },
] as const;

// Keep aliases and entry points in the machine contract, out of shell suggestions.
export function isCommandAlias(path: string): boolean {
  const [root, op] = path.split(" ");
  return path === "spec show" || Boolean(op && COMMAND_GROUPS[root!]?.subcommands[op]?.aliasFor);
}

export function suggestInShell(path: string): boolean {
  return path !== "shell" && path !== "status" && !isCommandAlias(path);
}

export function catalogForMode(mode: WorkflowMode = "local"): CatalogCommand[] {
  return COMMAND_CATALOG.filter((command) => command.modes.includes(mode));
}

export function commandPathsForMode(mode: WorkflowMode = "local"): string[] {
  return [...new Set(catalogForMode(mode).map((command) => command.path))]
    .sort((left, right) => left.localeCompare(right));
}

export function groupedCatalog(
  mode: WorkflowMode = "local",
  query?: string,
): Map<CommandGroup, CatalogCommand[]> {
  const normalizedQuery = query?.trim().toLowerCase();
  const matches = catalogForMode(mode).filter((command) => {
    if (!normalizedQuery) return true;
    return command.path.toLowerCase().includes(normalizedQuery)
      || command.description.toLowerCase().includes(normalizedQuery)
      || command.group.toLowerCase().includes(normalizedQuery);
  });
  const groups = new Map<CommandGroup, CatalogCommand[]>();
  for (const command of matches) {
    const group = groups.get(command.group) ?? [];
    group.push(command);
    groups.set(command.group, group);
  }
  return groups;
}

/**
 * A readline completer that replaces the whole command fragment. It performs
 * no filesystem or network work and never expands shell syntax.
 */
export function createCommandCompleter(
  getMode: () => WorkflowMode = () => "local",
): (line: string) => [string[], string] {
  return (line) => {
    const trimmed = line.trimStart();
    if (trimmed.startsWith("/")) {
      const candidates = [...SLASH_COMMANDS, ...CONVERSATION_COMMANDS]
        .map(command => command.path + ("args" in command && command.args.startsWith("<") ? " " : ""));
      const matches = candidates.filter((candidate) => candidate.startsWith(trimmed));
      return [matches.length > 0 ? matches : candidates, line];
    }
    if (trimmed.startsWith("?")) {
      return [["?"], line];
    }

    const leadingWhitespace = line.match(/^\s*/)?.[0] ?? "";
    const fragment = line.slice(leadingWhitespace.length);
    const paths = commandPathsForMode(getMode()).filter(suggestInShell);
    const targetCandidates = paths.map((path) => `${leadingWhitespace}${path}`);
    const normalizedLine = line.trimStart().toLowerCase();
    const matches = targetCandidates.filter((candidate) =>
      candidate.toLowerCase().startsWith(normalizedLine)
    );
    return [matches.length > 0 ? matches : targetCandidates, line];
  };
}

// Machine discovery is independent of the permissions in agent-command-action.
const resultFields: Record<string, string[]> = {
  commands: ["schema_version", "cli_version", "commands"],
  "commands describe": ["schema_version", "cli_version", "command"],
  init: ["ok", "path", "id", "name", "engine", "base_model"],
  validate: ["ok", "scope", "spec", "input_path"],
  "spec show": ["path", "sha256", "validation"],
  "spec validate": ["path", "sha256", "scope", "valid", "errors", "warnings"],
  "pipeline init": ["created", "path", "pipeline"],
  "pipeline migrate": ["migrated", "path"],
  "pipeline validate": ["valid", "scope", "errors"],
  "pipeline logs": ["log"],
  "pipeline status": ["audit", "log_tail"],
  "spec history": ["path", "sha256", "revisions"],
  "spec": ["path", "sha256", "validation"],
  "spec view": ["path", "sha256", "validation"],
  "models verify": ["ok", "model"],
  "assets verify": ["ok", "assets"],
  "assets path": ["data"],
  "agent configure": ["execution", "provider", "model", "thinking"],
  "agent status": ["execution", "provider", "model", "thinking", "authenticated"],
  "pipeline plan": ["version", "steps"],
  "runs report": ["baseline", "candidate"],
  "runs audit": ["verdict"],
  "agent models": ["data"],
  status: ["context"],
};

function valueType(label?: string) {
  if (!label) return "boolean";
  if (["number", "fraction", "count", "port", "ratio", "probability", "n"].includes(label)) return "number";
  return "string";
}

function commandContract(entry: CatalogCommand) {
  const { path } = entry;
  const [root, operation] = path.split(" ") as [string, string?];
  const local = COMMAND_DEFINITIONS[root] ?? COMMAND_GROUPS[root]?.subcommands[operation ?? ""];
  const parent = tree.commands.find(c => c.name() === root)!;
  const command = parent.commands.find(c => c.name() === operation) ?? parent;
  const flags = local ? local.options.map(({ name, value, description, required }) => ({
    name, type: valueType(value), value, description,
    required: required ?? false,
  })) : command.options.filter(option => !option.hidden).map(option => {
    const value = option.flags.match(/[<[]([^>\]]+)/)?.[1];
    const type = valueType(value);
    const fallback = option.defaultValue;
    return { name: option.long ?? option.short, short: option.short, type,
      value, required: option.mandatory, description: option.description,
      default: type === "number" && fallback !== undefined ? Number(fallback) : fallback };
  });
  const positionals = local
    ? Array.from({ length: local.maxPositionals ?? 0 }, (_, i) => ({
      name: local.usage.split(" ").slice(path.split(" ").length + 1)[i]?.replace(/^[<[]|[>\]]$/g, ""),
      type: "string", required: i < (local.minPositionals ?? 0),
    }))
    : command.registeredArguments.slice(root === "spec" && operation ? 1 : 0).map(arg => ({
      name: arg.name(), type: "string", required: arg.required, variadic: arg.variadic, default: arg.defaultValue,
    }));
  const serving = path === "serve" || path === "models serve";
  const validation = path === "spec validate" || path === "pipeline validate";
  const array = ["runs list", "runs events", "models list", "assets list", "pipeline list"].includes(path);
  return {
    ...entry, flags, positionals,
    streams: serving || path === "shell",
    result: {
      type: path === "shell" ? "interactive" : serving ? "stream_or_launch_plan" : array ? "array" : "object",
      fields: resultFields[path],
      ...(path === "pipeline run" ? { variants: {
        dry_run: ["dry_run", "version", "steps"], adapter: ["request", "report", "artifactDir"],
        foundation: ["report_path", "spec"], decision: ["report_path", "spec"],
        compression: ["report_path", "spec", "model_dir", "combined", "training"],
      } } : {}),
    },
    errors: { codes: local ? ["LOCAL_CLI_ERROR", "CLI_ERROR"] : ["CLI_ERROR"],
      ...(validation ? { invalid: { valid: false, errors: "string[]" } } : {}) },
  };
}

export function describeCommands(version: string, path?: string) {
  const metadata = { schema_version: 1, cli_version: version, global_options: GLOBAL_OPTIONS,
    exit_codes: { "0": "success", "1": "failure", "128+signal": "interrupted child" } };
  if (path === undefined) return { ...metadata, commands: COMMAND_CATALOG.map(commandContract) };
  const entry = COMMAND_CATALOG.find(item => item.path === path || item.aliases?.includes(path));
  if (!entry) throw new Error(`Unknown command path "${path}". Run tt commands --json to list exact paths.`);
  return { ...metadata, command: commandContract(entry) };
}
