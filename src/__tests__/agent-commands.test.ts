import { Command, Option } from "commander";
import { describe, expect, it, vi } from "vitest";
import { createProgram } from "../cli.js";
import { buildCommandCatalog, COMMAND_CATALOG, commandPathsForMode } from "../command-catalog.js";
import { commandIndex, lookupCommand } from "../agent-commands.js";
import { createTunedTensorTools } from "../agent-tools.js";
import { COMMAND_DEFINITIONS, COMMAND_GROUPS } from "../local-runtime/cli-definitions.js";

describe("installed TT command discovery", () => {
  it("covers every public CLI leaf and runtime flag in shell completion and agent lookup", () => {
    const program = createProgram("test");
    const paths = commandPathsForMode();
    expect(paths).toHaveLength(COMMAND_CATALOG.length);
    expect(commandIndex.split(", ").sort()).toEqual([...paths].sort());
    const check = (path: string, flags: string[]) => {
      expect(paths).toContain(path);
      const info = lookupCommand(path, new Set());
      if (!("usage" in info)) throw new Error("Missing usage for " + path);
      expect(info.usage).toContain("tt " + path);
      for (const flag of flags) expect(info.options.join("\n")).toContain(flag);
    };
    function visit(parent: Command, prefix = "") {
      for (const child of parent.createHelp().visibleCommands(parent)) {
        if (child.name() === "help") continue;
        const path = prefix + child.name();
        const group = COMMAND_GROUPS[path];
        if (group) {
          for (const [verb, definition] of Object.entries(group.subcommands)) {
            check(path + " " + verb, definition.options.map(o => o.name));
          }
        } else if (child.commands.length) {
          visit(child, path + " ");
        } else {
          check(path, COMMAND_DEFINITIONS[path]?.options.map(o => o.name)
            ?? child.options.filter(o => !o.hidden).map(o => o.flags));
        }
      }
    }
    visit(program);
    expect(paths).toContain("pipeline migrate");
    for (const hidden of ["local", "run", "pipeline supervise"]) expect(paths).not.toContain(hidden);
    expect(commandIndex.length).toBeLessThan(2000);
  });

  it("discovers new registrations and mandatory options without invoking actions or exposing hidden metadata", () => {
    const run = vi.fn();
    const program = new Command("tt");
    const group = program.command("future");
    group.command("check <artifact>").requiredOption("--kind <kind>", "Artifact type")
      .addOption(new Option("--internal").hideHelp()).action(run);
    group.command("private", { hidden: true }).action(run);
    const entries = buildCommandCatalog(program);
    expect(entries).toMatchObject([{
      path: "future check", usage: "tt future check [options] <artifact>",
      options: ["--kind <kind> (required) Artifact type"],
    }]);
    expect(run).not.toHaveBeenCalled();
  });

  it("finds aliases, group defaults, global flags, option names and positional operations", () => {
    const find = (term?: string) => lookupCommand(term, new Set());
    expect(find()).toMatchObject({ global_options: expect.arrayContaining([expect.stringContaining("--json")]) });
    expect(find("tt update --help")).toMatchObject({ path: "upgrade" });
    expect(find("  TT   MODELS  ")).toMatchObject({ default_subcommand: "list" });
    expect(find("--pii-model")).toMatchObject({ matches: expect.arrayContaining([
      expect.objectContaining({ path: "datasets redact" }), expect.objectContaining({ path: "models predict" }),
    ]) });
    expect(find("spec history")).toMatchObject({ usage: "tt spec history [path]" });
    expect(find("pipeline start")).toMatchObject({
      options: expect.arrayContaining([expect.stringContaining("--reason <text> (required)")]),
    });
    expect(find("models predict")).toMatchObject({
      usage: "tt models predict <decision-run-or-bundle> --input <data.jsonl> [options]", related_tools: [],
    });
    expect(find("runs show")).not.toHaveProperty("usage");
    expect(find("runs show")).toMatchObject({ matches: expect.arrayContaining([
      expect.objectContaining({ path: "runs report" }),
    ]) });
  });

  it("only suggests tools installed in this session and never creates a proposal or dispatches argv", async () => {
    const propose = vi.fn();
    for (const workspaceRoot of [undefined, process.cwd()]) {
      const tools = createTunedTensorTools({ propose }, { workspaceRoot });
      const lookup = tools.find(t => t.name === "lookup_tt_command")!;
      const answer = await lookup.execute("test", { query: "pipeline run" });
      expect(answer.details).toMatchObject({ related_tools: workspaceRoot ? ["prepare_pipeline_run"] : [] });
      const unknown = await lookup.execute("test", { query: "pipeline run ; echo PRIVATE" });
      expect(unknown.details).toMatchObject({ matches: [] });
      expect(JSON.stringify(unknown)).not.toContain("PRIVATE");
    }
    expect(propose).not.toHaveBeenCalled();
  });
});
