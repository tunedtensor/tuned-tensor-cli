// Exercise an installed tarball, including the actual CLI and local runtime.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

const cli = realpathSync(process.argv[2]);
const cwd = mkdtempSync(join(tmpdir(), "tt-contract-"));
const env = { ...process.env, CI: "1", TUNED_TENSOR_HOME: join(cwd, "home"), TT_LOCAL_HOME: join(cwd, "store") };
function run(args, status = 0, entry = cli) {
  const result = spawnSync(process.execPath, [entry, ...args], { cwd, env, encoding: "utf8" });
  assert.equal(result.status, status, [args.join(" "), result.stdout, result.stderr].join("\n"));
  return result;
}
const command = (args, status) => JSON.parse(run([...args, "--json"], status).stdout);
try {
  const catalog = command(["commands"]);
  assert.equal(catalog.cli_version, run(["--version"]).stdout.trim());
  assert.equal(catalog.schema_version, 1);
  assert.equal(new Set(catalog.commands.map(c => c.path)).size, catalog.commands.length);
  for (const [path, lines] of [["pipeline status", 20], ["pipeline logs", 200]]) {
    const flag = catalog.commands.find(c => c.path === path).flags.find(f => f.name === "--lines");
    assert.equal(flag.type, "number");
    assert.equal(flag.default, lines);
  }
  const describe = command(["commands", "describe", "pipeline run"]).command;
  assert.deepEqual(describe, catalog.commands.find(c => c.path === "pipeline run"));
  assert.equal(describe.flags.find(flag => flag.name === "--dry-run").type, "boolean");
  assert.equal(command(["commands", "describe", "pipeline"], 1).error.code, "CLI_ERROR");
  const spec = { name: "Sentiment", base_model: "Qwen/Qwen3.5-2B", system_prompt: "Classify sentiment.",
    examples: [{ input: "Great", output: "positive" }, { input: "Awful", output: "negative" }] };
  const path = join(cwd, "tunedtensor.json");
  const source = JSON.stringify(spec);
  writeFileSync(path, source);
  const validated = command(["validate"]);
  assert.equal(validated.spec.sha256, createHash("sha256").update(source).digest("hex"));
  const runtime = join(dirname(cli), "local-runtime.js");
  assert.deepEqual(validated, JSON.parse(run(["validate"], 0, runtime).stdout));
  const plan = command(["pipeline", "plan"]);
  assert.deepEqual(plan.spec, validated.spec);
  assert.deepEqual(command(["pipeline", "run", "--dry-run"]).steps, plan.steps);
  for (const [extra, expected] of [[{ hyperparamters: {} }, "hyperparamters"], [{ eval_cases: [] }, "eval_cases"], [{ runtime: {} }, "Conflicting configuration"]]) {
    writeFileSync(path, JSON.stringify({ ...spec, ...extra }));
    if (extra.runtime) writeFileSync(join(cwd, "local-runner.json"), "{}");
    const document = command(["spec", "validate"], extra.runtime ? 0 : 1);
    assert.equal(document.scope, "document");
    assert.equal(document.valid, Boolean(extra.runtime));
    for (const args of [["validate"], ["pipeline", "validate"], ["pipeline", "plan"], ["pipeline", "run", "--dry-run"]]) {
      const result = command(args, 1);
      const message = result.error?.message ?? result.errors[0];
      assert.ok(message.includes(expected), message);
      if (args[0] === "validate") assert.equal(result.error.code, "LOCAL_CLI_ERROR");
    }
  }
  console.log("Packaged command discovery, validation, identity and preview checks passed.");
} finally {
  rmSync(cwd, { recursive: true, force: true });
}
