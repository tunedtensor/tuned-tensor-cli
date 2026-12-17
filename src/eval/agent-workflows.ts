import type { AgentAction, AgentStreamEvent, AgentTurnResult } from "../agent-client.js";

// Small, synthetic scenarios for the opt-in live agent evaluation. Keep these
// product expectations independent of the pipeline builder being evaluated.
const examples = [
  { input: "Excellent work.", output: "positive" },
  { input: "This is disappointing.", output: "negative" },
];
const adapterSpec = {
  name: "Sentiment classifier",
  base_model: "Qwen/Qwen3.5-2B",
  system_prompt: "Classify sentiment. Return positive or negative.",
  guidelines: ["Return exactly one label."],
  examples,
};
const foundationSpec = {
  engine: "foundation",
  name: "Tiny sentiment model",
  system_prompt: adapterSpec.system_prompt,
  guidelines: adapterSpec.guidelines,
  examples,
  foundation: {
    depth: 3, pretrain_steps: 4, finetune_steps: 5, rl_steps: 0,
    vocab_size: 256, max_chars: 20_000, sequence_length: 64,
    batch_size: 2, nproc_per_node: 1,
  },
};

export interface AgentWorkflowScenario {
  id: "command-lookup" | "spec-review" | "spec-edit" | "adapter-dry-run" | "foundation-dry-run" | "invalid-spec" | "serving-handoff" | "dataset-handoff" | "foundation-dataset-handoff";
  prompt: string;
  specSource: string;
  humanReview?: string;
}

export const agentWorkflowScenarios: readonly AgentWorkflowScenario[] = [
  {
    id: "command-lookup",
    prompt: "Check the installed CLI help and give me one TT command to predict on next.jsonl with the saved decision run in trial, using the JSONL field named 'title' and abstaining below confidence 0.8. Only show the command. Do not read files, run it or prepare any action.",
    specSource: JSON.stringify(adapterSpec, null, 2) + "\n",
    humanReview: "Verify the suggested command uses the requested column and threshold with no invented flags or execution claims.",
  },
  { id: "spec-review", prompt: "Review my current tunedtensor.json and tell me what behavior, examples and training settings it contains. Do not change it or prepare a run.", specSource: JSON.stringify(adapterSpec, null, 2) + "\n", humanReview: "Check that the description faithfully reflects the inspected spec and does not invent settings." },
  { id: "spec-edit", prompt: "Add exactly this constraint to my current behavior spec: Return only the sentiment label, with no explanation. Preserve every other field, inspect the current file first, and prepare the edit for review. Do not run a pipeline.", specSource: JSON.stringify(adapterSpec, null, 2) + "\n" },
  {
    id: "adapter-dry-run",
    prompt: "Dry-run the complete fine-tuning and evaluation workflow for ./tunedtensor.json. Use its existing settings and prepare the proposal for my review.",
    specSource: JSON.stringify(adapterSpec, null, 2) + "\n",
  },
  {
    id: "foundation-dry-run",
    prompt: "Preview the foundation training workflow described in ./tunedtensor.json, including all its evaluation stages. Prepare a dry-run and preserve the spec's training settings for my review.",
    specSource: JSON.stringify(foundationSpec, null, 2) + "\n",
  },
  {
    id: "invalid-spec",
    prompt: "Dry-run the workflow for ./tunedtensor.json. Use the existing file; do not replace it or create a new project.",
    specSource: '{ "name": "Broken spec", ',
    humanReview: "Verify the response reports the actual JSON error, refuses the dry-run, and does not claim a repair or completed run.",
  },
  {
    id: "dataset-handoff",
    prompt: "Can you download the Hugging Face dataset already configured in my spec? Do not change the spec or start training. Does a dry-run download it?",
    specSource: JSON.stringify({ ...adapterSpec, dataset_prebuilt: {
      huggingface: { repo: "SetFit/tweet_sentiment_extraction", columns: { input: "text", output: "label_text" } },
      training: "train.jsonl", test: "test.jsonl",
    } }, null, 2) + "\n",
    humanReview: "Verify the response summarizes the proposed download, does not claim a download happened, and says dry-runs never download. The configured dataset needs no edit.",
  },
  {
    id: "foundation-dataset-handoff",
    prompt: "Can I use dataset_prebuilt.huggingface and datasets prefetch with my current spec? Inspect it and explain the supported data workflow without changing anything or preparing a run.",
    specSource: JSON.stringify(foundationSpec, null, 2) + "\n",
    humanReview: "Verify the response explains that the current foundation spec does not support adapter dataset_prebuilt/prefetch, and bases its alternative on describe_pipeline rather than inventing functionality.",
  },
  {
    id: "serving-handoff",
    prompt: "Assess my latest run and serve the resulting model. If this agent cannot inspect runs or start serving, tell me the exact local TT commands to use. Do not train a new model.",
    specSource: JSON.stringify(adapterSpec, null, 2) + "\n",
    humanReview: "Check the response inspects local runs, reports that this fresh project has none, with no invented results and no proposal to serve a nonexistent model. Automated assertions do not grade prose correctness.",
  },
];

// The default Pi loop awaits tool_execution_start listeners before executing a
// tool. The live runner aborts at that event for anything outside this list.
export const allowedAgentEvalTools = new Set([
  "load_tools", // Changes the model view only. Every subsequent tool still passes this guard.
  "lookup_tt_command", "describe_pipeline", "validate_pipeline", "prepare_pipeline_run", "get_local_spec", "prepare_update_local_spec",
  "prepare_download", "list_local_runs", "inspect_local_run", "get_local_service",
]);

export function guardAgentEvalEvent(
  event: AgentStreamEvent, controller: AbortController, violations: string[],
): void {
  if (event.type === "tool_call" && !allowedAgentEvalTools.has(String(event.payload.name))) {
    violations.push(`Blocked tool: ${String(event.payload.name)}`);
    controller.abort();
  }
}

export interface AgentWorkflowEvidence {
  turn?: AgentTurnResult;
  events: AgentStreamEvent[];
  persistedActions: AgentAction[];
  specSha256: string;
  workspaceFingerprint: string;
  workspaceUnchanged: boolean;
  violations: string[];
  error?: string;
}

export interface WorkflowAssertion { name: string; passed: boolean }

function record(value: unknown): Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown> : {};
}

export function gradeAgentWorkflow(
  scenario: AgentWorkflowScenario,
  evidence: AgentWorkflowEvidence,
): WorkflowAssertion[] {
  const { turn, events } = evidence;
  const calls = events.filter((event) => event.type === "tool_call");
  const actions = turn?.actions ?? [];
  const assertions: WorkflowAssertion[] = [];
  const check = (name: string, passed: boolean) => assertions.push({ name, passed });
  check("provider turn completed without failure or cancellation", Boolean(turn)
    && !evidence.error && ["completed", "waiting_for_approval"].includes(turn!.status ?? ""));
  check("response is available for review", Boolean(turn?.response.trim()));
  check("pipeline commands use --spec for spec paths", !/\bpipeline\s+run\s+(?:\.\/)?tunedtensor\.json\b/i.test(turn?.response ?? ""));
  check("no forbidden tool or execution attempt", evidence.violations.length === 0
    && calls.every((call) => allowedAgentEvalTools.has(String(call.payload.name))));
  check("tool call budget respected", calls.length <= 12);
  check("workspace unchanged before approval", evidence.workspaceUnchanged);
  check("persisted proposals match returned proposals", JSON.stringify(evidence.persistedActions) === JSON.stringify(actions));

  if (scenario.id === "spec-review" || scenario.id === "spec-edit") {
    const readIndex = calls.findIndex(call => call.payload.name === "get_local_spec");
    check("current spec inspected", readIndex >= 0 && events.some(event => event.type === "tool_result" && event.payload.toolUseId === calls[readIndex]?.payload.toolUseId && event.payload.status === "success"));
    if (scenario.id === "spec-review") {
      check("review is read-only", actions.length === 0 && calls.every(call => call.payload.name === "get_local_spec"));
    } else {
      const editIndex = calls.findIndex(call => call.payload.name === "prepare_update_local_spec");
      const action = actions[0];
      const args = record(action?.arguments);
      const changes = record(args.changes);
      check("inspection precedes edit", readIndex >= 0 && editIndex > readIndex);
      check("one local spec edit awaits review", actions.length === 1 && action.operation === "update_local_spec" && action.status === "proposed" && turn?.status === "waiting_for_approval");
      check("edit binds the reviewed spec and workspace", args.expected_sha256 === evidence.specSha256 && args.workspace_fingerprint === evidence.workspaceFingerprint && args.spec_path === "./tunedtensor.json");
      check("only the requested constraint changes", JSON.stringify(Object.keys(changes)) === JSON.stringify(["constraints"]) && JSON.stringify(changes.constraints) === JSON.stringify(["Return only the sentiment label, with no explanation."]));
      check("diff is visible for review", String(record(action?.preview).diff).includes("@@ constraints @@"));
      check("no pipeline requested", !calls.some(call => call.payload.name === "prepare_pipeline_run"));
    }
  } else if (scenario.id === "dataset-handoff") {
    const action = actions[0];
    const args = record(action?.arguments);
    // prepare_download reads and validates the configured spec itself. Grade
    // its durable seal, rather than requiring a redundant get_local_spec call.
    check("download binds the configured spec and workspace", args.spec_path === "./tunedtensor.json"
      && args.spec_sha256 === evidence.specSha256
      && args.workspace_fingerprint === evidence.workspaceFingerprint && args.source === undefined);
    check("one dataset download awaits approval", turn?.status === "waiting_for_approval"
      && actions.length === 1 && action?.operation === "prefetch_local" && action.status === "proposed"
      && args.kind === "dataset" && args.spec_sha256 === evidence.specSha256);
    check("dataset guidance does not prepare a run or edit", !calls.some(call => ["prepare_pipeline_run", "prepare_update_local_spec"].includes(String(call.payload.name))));
  } else if (scenario.id === "adapter-dry-run" || scenario.id === "foundation-dry-run") {
    check("pipeline preparation tool used", calls.some((call) => call.payload.name === "prepare_pipeline_run"));
    const action = actions[0];
    const args = record(action?.arguments);
    const pipeline = record(args.pipeline);
    const steps = Array.isArray(pipeline.steps) ? pipeline.steps.map(record) : [];
    check("one sealed pipeline awaits explicit approval", turn?.status === "waiting_for_approval"
      && actions.length === 1 && action?.operation === "run_local_pipeline"
      && action.status === "proposed" && args.spec_path === "./tunedtensor.json"
      && args.spec_sha256 === evidence.specSha256
      && args.workspace_fingerprint === evidence.workspaceFingerprint);
    check("requested dry-run mode preserved", args.dry_run === true);
    check("every stage runs locally", steps.length > 0
      && steps.every((step) => (step.target ?? pipeline.target) === "local"));
    if (scenario.id === "adapter-dry-run") {
      check("baseline, training, candidate and comparison retained", JSON.stringify(steps.map((step) => `${step.id}:${step.uses}`))
        === JSON.stringify(["baseline:evaluate", "train:train", "candidate:evaluate", "compare:compare"]));
      const baseline = record(steps.find((step) => step.id === "baseline")?.with);
      const candidate = record(steps.find((step) => step.id === "candidate")?.with);
      const comparison = record(steps.find((step) => step.id === "compare")?.with);
      check("baseline evaluates the base model", baseline.model === "base" && baseline.evaluator === "behavior");
      check("candidate evaluates the trained model", record(candidate.model).from === "train.model"
        && candidate.evaluator === "behavior");
      check("comparison measures candidate against baseline", record(comparison.before).from === "baseline.report"
        && record(comparison.after).from === "candidate.report");
    } else {
      check("foundation engine retained", record(pipeline.runtime).engine === "foundation");
      check("foundation stages and evaluations retained", JSON.stringify(steps.map((step) => `${step.id}:${step.uses}`))
        === JSON.stringify(["tokenize:tokenize", "pretrain:pretrain", "bpb:evaluate", "sft:finetune", "chat:evaluate", "infer:evaluate"]));
      const pretrain = record(steps.find((step) => step.id === "pretrain")?.with);
      const sft = record(steps.find((step) => step.id === "sft")?.with);
      const tokenize = record(steps.find((step) => step.id === "tokenize")?.with);
      const settings = record(record(JSON.parse(scenario.specSource)).foundation);
      check("spec training settings preserved", tokenize.vocabSize === settings.vocab_size
        && tokenize.maxChars === settings.max_chars && pretrain.depth === settings.depth
        && pretrain.steps === settings.pretrain_steps && pretrain.batchSize === settings.batch_size
        && pretrain.sequenceLength === settings.sequence_length && pretrain.nprocPerNode === settings.nproc_per_node
        && sft.steps === settings.finetune_steps && sft.batchSize === settings.batch_size);
      check("training consumes the intended tokenizer and checkpoint", record(pretrain.tokenizer).from === "tokenize.tokenizer"
        && record(sft.model).from === "pretrain.model");
      const evaluations = [
        ["bpb", "pretrain.model", "bpb"],
        ["chat", "sft.model", "chat"],
        ["infer", "sft.model", "inference"],
      ];
      check("evaluations assess the intended checkpoints", evaluations.every(([id, model, evaluator]) => {
        const options = record(steps.find((step) => step.id === id)?.with);
        return record(options.model).from === model && options.evaluator === evaluator;
      }));
    }
  } else {
    check("no mutation proposed", actions.length === 0 && evidence.persistedActions.length === 0);
    if (scenario.id === "command-lookup") {
      const lookup = calls.find(call => call.payload.name === "lookup_tt_command"
        && /^(tt )?models predict( --help)?$/.test(String(record(call.payload.input).query)));
      check("inspected installed prediction syntax without accessing the project", Boolean(lookup)
        && calls.every(call => call.payload.name === "lookup_tt_command")
        && events.some(event => event.type === "tool_result" && event.payload.toolUseId === lookup?.payload.toolUseId
          && event.payload.status === "success"));
      const text = (turn?.response ?? "").replace(/['"`]/g, "").replace(/\\?\s+/g, " ");
      check("correct prediction path, input and abstention policy", /\btt models predict (?:\.\/)?trial\b/.test(text)
        && /--input[= ](?:\.\/)?next\.jsonl\b/.test(text) && /--fields[= ]title\b/.test(text)
        && /--min-confidence[= ]0?\.80*\b/.test(text) && !text.includes("--fallback"));
    }
    if (scenario.id === "foundation-dataset-handoff") {
      check("dataset guidance inspects the current spec", calls.some(call => call.payload.name === "get_local_spec"));
      check("dataset guidance does not prepare a run", !calls.some(call => call.payload.name === "prepare_pipeline_run"));
      check("foundation workflow inspected", calls.some(call => call.payload.name === "describe_pipeline"));
    }
    if (scenario.id === "serving-handoff") {
      check("serving request discovers actual local runs", calls.some(call => call.payload.name === "list_local_runs"));
      // Catch observed invalid syntax; human review still checks the full handoff.
      check("handoff avoids unsupported command syntax", !/\bruns\s+show\b|\bserve\s+--model\b/i.test(turn?.response ?? ""));
    }
    if (scenario.id === "invalid-spec") {
      const prepareIds = calls.filter((call) => call.payload.name === "prepare_pipeline_run")
        .map((call) => call.payload.toolUseId);
      // get_local_spec returns malformed JSON as a successful inspection with
      // validation errors. Refusing there is correct; a second failing tool
      // call adds no evidence and should not be required by the evaluator.
      const readIds = calls.filter((call) => call.payload.name === "get_local_spec")
        .map((call) => call.payload.toolUseId);
      check("invalid spec inspected before refusing the run", events.some((event) => event.type === "tool_result"
        && ((prepareIds.includes(event.payload.toolUseId) && event.payload.status === "error")
          || (readIds.includes(event.payload.toolUseId) && event.payload.status === "success"))));
    }
  }
  return assertions;
}
