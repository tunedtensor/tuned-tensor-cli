import { commandPolicies } from "./agent-command-action.js";
import { COMMAND_CATALOG, GLOBAL_OPTIONS } from "./command-catalog.js";
import { COMMAND_GROUPS } from "./local-runtime/cli-definitions.js";

// Hints point to existing typed capabilities. Adding a CLI command never grants
// permission to execute it. Filter by the tools actually installed this turn.
const relatedTools = new Map<string, string[]>([
  ["hardware", ["examine_hardware"]],
  ["init", ["prepare_create_local_spec"]],
  ["spec", ["get_local_spec"]],
  ["spec show", ["get_local_spec"]],
  ["spec view", ["get_local_spec"]],
  ["spec validate", ["get_local_spec"]],
  ["validate", ["get_local_spec"]],
  ["pipeline plan", ["describe_pipeline", "validate_pipeline"]],
  ["pipeline validate", ["validate_pipeline"]],
  ["pipeline run", ["prepare_pipeline_run", "prepare_background_run"]],
  ["pipeline start", ["prepare_background_run"]],
  ["pipeline list", ["list_background_runs"]],
  ["pipeline status", ["get_background_run"]],
  ["pipeline logs", ["get_background_run"]],
  ["pipeline cancel", ["prepare_cancel_background_run"]],
  ["datasets inspect", ["inspect_dataset_file"]],
  ["datasets split", ["prepare_dataset_split"]],
  ["datasets prefetch", ["prepare_download"]],
  ["models prefetch", ["prepare_download"]],
  ["runs list", ["list_local_runs"]],
  ["runs report", ["inspect_local_run"]],
  ["models activate", ["prepare_activate_local_model"]],
  ["models rollback", ["prepare_rollback_local_model"]],
  ["models serve", ["prepare_serve_local_model"]],
  ["serve", ["prepare_serve_local_model"]],
]);

// Keep the entire vocabulary cheap enough for small local contexts. Flag
// descriptions, defaults and per-command tools are loaded only on demand.
export const commandIndex = COMMAND_CATALOG.map(entry => entry.path).join(", ");

export function lookupCommand(query: string | undefined, available: ReadonlySet<string>) {
  const key = (query ?? "").trim().toLowerCase().replace(/\s+/g, " ")
    .replace(/^tt(?: |$)/, "").replace(/(?:^| )(?:--help|-h)$/, "");
  const entry = COMMAND_CATALOG.find(item => item.path === key || item.aliases?.includes(key));
  if (entry) {
    const { path, description, usage, options, aliases } = entry;
    const policy = available.has("prepare_tt_command") ? commandPolicies.get(path) : undefined;
    return {
      path, description, usage, arguments: entry.arguments, options,
      ...(aliases?.length ? { aliases } : {}),
      global_options: GLOBAL_OPTIONS,
      related_tools: [...(relatedTools.get(path) ?? []), ...(policy ? ["prepare_tt_command"] : [])].filter(name => available.has(name)),
      ...(policy ? { agent_execution: {
        command: path, allowed_flags: Object.keys(policy.flags ?? {}),
        ...(path !== "shell" ? { save_as: "Optional new JSON result file. A top-level tool parameter outside args." } : {}),
      } } : {}),
    };
  }

  if (!key) return { commands: commandIndex, global_options: GLOBAL_OPTIONS };
  const children = COMMAND_CATALOG.filter(item => item.path.startsWith(key + " "));
  const terms = key.split(" ");
  const matches = children.length ? children : COMMAND_CATALOG.filter(item => {
    const text = [item.path, item.description, item.usage, ...item.options, ...(item.arguments ?? [])].join(" ").toLowerCase();
    return terms.every(term => text.includes(term));
  });
  const group = Object.hasOwn(COMMAND_GROUPS, key) ? COMMAND_GROUPS[key] : undefined;
  return {
    ...(group?.defaultSubcommand ? { default_subcommand: group.defaultSubcommand } : {}),
    matches: matches.map(({ path, description }) => ({ path, description })),
    next: matches.length ? "Look up a specific path for syntax and related tools." : "No matching public command. Try a shorter keyword or omit query.",
  };
}
