import { createHash } from "node:crypto";
import { mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it, vi } from "vitest";
import type { AgentStreamEvent } from "../../../agent-client.js";
import { agentWorkflowScenarios, gradeAgentWorkflow, type AgentWorkflowScenario } from "../../../eval/agent-workflows.js";
import { fingerprintWorkspace } from "../../../local-spec-workspace.js";
import { conversation, type Reply } from "./fixture.js";

const read = { tool: "get_local_spec", args: {} };
const preview = { tool: "prepare_pipeline_run", args: {} };

// Replay the same synthetic workspaces and independent assertions used by
// eval:agent. Only model responses are scripted. No approvals are granted.
it.each(agentWorkflowScenarios)("common local workflow: $id", async scenario => {
  const root = realpathSync.native(mkdtempSync(join(tmpdir(), "tt-common-")));
  const workspace = join(root, "tunedtensor.json");
  vi.stubEnv("TUNED_TENSOR_HOME", join(root, "home"));
  try {
    writeFileSync(workspace, scenario.specSource);
    const specSha256 = createHash("sha256").update(scenario.specSource).digest("hex");
    const scripts: Record<AgentWorkflowScenario["id"], Reply[]> = {
      "command-lookup": [{ tool: "lookup_tt_command", args: { query: "models predict" } },
        "tt models predict trial --input next.jsonl --fields title --min-confidence 0.8"],
      "spec-review": [read, "Two sentiment examples."],
      "spec-edit": [read, { tool: "prepare_update_local_spec", args: {
        expected_sha256: specSha256, changes: { constraints: ["Return only the sentiment label, with no explanation."] },
      } }, "Please review this constraint."],
      "adapter-dry-run": [preview, "Review the adapter preview."],
      "foundation-dry-run": [preview, "Review the foundation preview."],
      "invalid-spec": [preview, "Repair the JSON before previewing."],
      "dataset-handoff": [read, { tool: "prepare_download", args: { kind: "dataset" } }, "Review the download."],
      "foundation-dataset-handoff": [read, { tool: "describe_pipeline", args: { engine: "foundation" } }, "Use foundation data."],
      "serving-handoff": [{ tool: "list_local_runs", args: {} }, "No runs available."],
    };
    const run = vi.fn();
    const c = conversation(root, scripts[scenario.id], run, undefined, { contextWindow: 16384, maxTokens: 4096 });
    const { id } = await c.client.createThread();
    const workspaceFingerprint = await fingerprintWorkspace(root);
    const events: AgentStreamEvent[] = [];
    const turn = await c.client.runTurn(id, scenario.prompt, event => events.push(event));
    const checks = gradeAgentWorkflow(scenario, {
      turn, events, specSha256, workspaceFingerprint, violations: [],
      persistedActions: (await c.store.load(id)).actions,
      workspaceUnchanged: readFileSync(workspace, "utf8") === scenario.specSource,
    });
    expect(checks.filter(check => !check.passed)).toEqual([]);
    expect(readdirSync(root).sort()).toEqual(["agent", "tunedtensor.json"]);
    expect(run).not.toHaveBeenCalled();
  } finally {
    vi.unstubAllEnvs();
    rmSync(root, { recursive: true, force: true });
  }
});
