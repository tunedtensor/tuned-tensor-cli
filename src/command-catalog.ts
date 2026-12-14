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

function groupFor(path: string): CommandGroup {
  const [root = "", op = ""] = path.split(" ");
  if (root === "models") {
    if (op === "predict") return "Workflow";
    return op === "list" || op === "get" ? "Inspect" : "Serving";
  }
  if (root === "serve") return "Serving";
  if (["runs", "assets", "agent", "hardware", "info", "status", "upgrade"].includes(root)) return "Inspect";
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
      } else if (child.commands.length) {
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
        // spec uses an operation argument rather than Commander subcommands.
        if (path === "spec") {
          for (const op of SPEC_OPERATIONS) {
            entries.push({ ...entry, path: path + " " + op, description: `Review behavior spec (${op}).`,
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

export interface SlashCommand {
  path: string;
  description: string;
}

export const SLASH_COMMANDS: readonly SlashCommand[] = [
  { path: "/spec", description: "Readable behavior spec; add a section, show, diff, validate or history." },
  { path: "/system", description: "Live GPU, CPU and memory use, and what this machine can fine-tune." },
  { path: "/help", description: "Show commands; add a word to filter." },
  { path: "/status", description: "Show lightweight workflow status." },
  { path: "/context", description: "Show the current project context." },
  { path: "/model", description: "Show or change the agent's provider and model." },
  { path: "/login", description: "Save an API key for a model provider." },
  { path: "/cd", description: "Change the shell's working directory." },
  { path: "/clear", description: "Clear the terminal." },
  { path: "/exit", description: "Exit the TT shell." },
] as const;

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
      const candidates = [
        ...SLASH_COMMANDS.map((command) => command.path),
        "/new",
        "/threads",
        "/resume ",
        "/approve ",
        "/reject ",
      ];
      const matches = candidates.filter((candidate) => candidate.startsWith(trimmed));
      return [matches.length > 0 ? matches : candidates, line];
    }
    if (trimmed.startsWith("?")) {
      return [["?"], line];
    }

    const leadingWhitespace = line.match(/^\s*/)?.[0] ?? "";
    const fragment = line.slice(leadingWhitespace.length);
    const paths = commandPathsForMode(getMode());
    const targetCandidates = paths.map((path) => `${leadingWhitespace}${path}`);
    const normalizedLine = line.trimStart().toLowerCase();
    const matches = targetCandidates.filter((candidate) =>
      candidate.toLowerCase().startsWith(normalizedLine)
    );
    return [matches.length > 0 ? matches : targetCandidates, line];
  };
}
