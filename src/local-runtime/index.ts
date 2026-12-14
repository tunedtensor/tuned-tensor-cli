import { prepareDataset } from "./dataset-preparation.js";
import { predictDecision, profileDecision } from "./decision-inference.js";
import { benchmarkChallenger } from "./decision-challenger.js";
import { verifyStoredModel, verifyActivationEvidence } from "./model-verification.js";
import { inspectDatasetFile, prepareDatasetSplit, executeDatasetSplit } from "./dataset-split.js";
import { pipelineForRunInput } from "../pipeline.js";
import { resolveDownloadConfig, resolveProjectConfig } from "./project-workflow.js";
import { readFileSync, realpathSync } from "node:fs";
import { createHash } from "node:crypto";
import { readFile, stat } from "node:fs/promises";
import { basename, dirname, join, relative, resolve } from "node:path";
import { cwd } from "node:process";
import { fileURLToPath } from "node:url";
import { compareRuns } from "./compare.js";
import { auditRun } from "./audit.js";
import { createRunConsoleReporter } from "./console-reporter.js";
import { assertArtifactManifest } from "./artifacts.js";
import { fineTuneRunRequestSchema, huggingFaceDatasetSourceSchema, isDecisionSpecFile, isRepoRelativePath, isFoundationSpecFile, localBehaviorSpecFileSchema, localRunnerConfigSchema, type FineTuneRunRequest, type LocalRunnerConfig, type SpecSnapshot } from "./contracts.js";
import { buildSystemMessage } from "./dataset.js";
import {
  fingerprintLocalBaseModel,
  runLocalFineTune,
  runLocalPipeline,
  type LocalPipeline,
  validateLocalFineTuneInput,
} from "./orchestrator.js";
import { runDoctor } from "./doctor.js";
import { assessHardware } from "./hardware.js";
import { assertUsableModelArtifact, defaultBaseModelRevision } from "./model-registry.js";
import {
  buildFoundationModelServerLaunch,
  buildLocalBaseModelServerLaunch,
  buildLocalModelServerLaunch,
  serveLocalModel,
  type LocalModelServerLaunch,
} from "./model-server.js";
import { prefetchBaseModel } from "./prefetch.js";
import {
  applySpecLock,
  enforceSpecLock,
  findAsset,
  listAssets,
  readSpecLock,
  snapshotDigests,
  specLockPath,
  verifyAsset,
  writeSpecLockEntry,
} from "./assets.js";
import { DatasetNotDownloadedError, ensureDatasetCached, huggingFaceDataset, prefetchHuggingFaceDataset } from "./dataset-prefetch.js";
import { createLocalStore, type LocalModelRecord, type LocalStore } from "./store.js";
import {
  DEFAULT_LOCAL_SPEC_PATH,
  assertFoundationSpecReady,
  assertLocalRunInputReady,
  initLocalSpecFile,
  loadLocalRunInput,
  specHash,
  type LocalRunInput,
  validateBehaviorSpec,
} from "./local-project.js";
import type { LocalRunReporter } from "./run-reporter.js";
import { activateModel, getActiveModel, rollbackActiveModel } from "./active-model.js";
import { localRuntimePackageRoot } from "./package-root.js";
import { listenForParentSignals } from "./parent-signals.js";

listenForParentSignals();

export * from "./compare.js";
export * from "./contracts.js";
export * from "./dataset.js";
export * from "./model-server.js";
export * from "./orchestrator.js";
export * from "./local-project.js";
export * from "./prefetch.js";
export * from "./run-reporter.js";
export * from "./store.js";
export * from "./general-regression.js";
export * from "./active-model.js";

export interface LocalRunnerInfo {
  name: "tuned-tensor-local";
  status: "local";
  description: string;
  version: string;
}

function packageVersion(): string {
  try {
    const packageJson = JSON.parse(
      readFileSync(resolve(localRuntimePackageRoot(import.meta.url), "package.json"), "utf8"),
    ) as { version?: unknown };
    return typeof packageJson.version === "string" ? packageJson.version : "unknown";
  } catch {
    return "unknown";
  }
}

export const TT_LOCAL_VERSION = packageVersion();

export function getLocalRunnerInfo(): LocalRunnerInfo {
  return {
    name: "tuned-tensor-local",
    status: "local",
    description: "Local CUDA LoRA fine-tuning with held-out base-versus-tuned evaluation.",
    version: TT_LOCAL_VERSION,
  };
}

function readOption(argv: string[], name: string): string | undefined {
  const index = argv.indexOf(name);
  if (index !== -1) return argv[index + 1];
  const inline = argv.find((value) => value.startsWith(`${name}=`));
  return inline?.slice(name.length + 1);
}

function hasFlag(argv: string[], name: string): boolean {
  return argv.includes(name);
}

function printHelp(): void {
  console.log(`Usage: tt <command> [options]

Commands:
  info                              Show package and runner information
  init [--name "My Local Model"] [--model Qwen/Qwen3.5-2B] [--output tunedtensor.json] [--profile spark] [--force]
  doctor [tunedtensor.json] [--config local-runner.json]
  hardware [--config local-runner.json] [--quick]
  validate [tunedtensor.json] [--config local-runner.json]
  run [tunedtensor.json] [--config local-runner.json] [--dry-run] [--verbose] [--quiet]
  serve <model-id|active|base|foundation> [--config local-runner.json] [--host 127.0.0.1] [--port 8000]
  runs list|get|events|report|compare|audit [args] [--config local-runner.json]
  runs benchmark <decision-run> [--batch-size 1]
  models predict <decision-run> --input <data.jsonl>
  datasets prepare|redact <data.jsonl> --output <path> [options]
  models list|get|verify|prefetch|verify-base|active|activate|rollback|serve [args] [--config local-runner.json]
  datasets inspect|split <data.jsonl> [--output directory --train .8 --validation .1 --test .1]
  datasets prefetch|verify [tunedtensor.json] [--repo org/name --training path ...]
  assets list|path|verify [org/name[@revision]]

Global options:
  -h, --help                       Show help
  -V, --version                    Show the installed version

tunedtensor.json owns behavior, evaluation, runtime overrides and optional pipeline.
Project artifacts and state default to .tuned-tensor/artifacts and .tuned-tensor/store.
TT_LOCAL_HOME overrides the default store. --config is a legacy migration option.`);
}

interface CliOptionDefinition {
  name: string;
  value?: string;
  description: string;
}

interface CliCommandDefinition {
  usage: string;
  description: string;
  options: readonly CliOptionDefinition[];
  minPositionals?: number;
  maxPositionals?: number;
  missingPositionalsMessage?: string;
}

interface CliCommandGroup {
  description: string;
  defaultSubcommand?: string;
  subcommands: Record<string, CliCommandDefinition>;
}

interface ParsedCli {
  command: string;
  subcommand?: string;
  positionals: string[];
  help: "top" | "command" | "group";
  definition?: CliCommandDefinition;
}

const CONFIG_OPTION = { name: "--config", value: "path", description: "Legacy runner config (prefer runtime/evaluation in tunedtensor.json)" } as const;
const VERBOSE_OPTION = { name: "--verbose", description: "Stream subprocess output" } as const;
const QUIET_OPTION = { name: "--quiet", description: "Suppress progress output on stderr" } as const;
const REPO_OPTION = { name: "--repo", value: "org/name", description: "Download this Hugging Face repo instead of the spec's (records a manifest; leaves the lock alone)" } as const;
const REVISION_OPTION = { name: "--revision", value: "sha", description: "40-character commit to download with --repo (default: latest)" } as const;
const SPLIT_OPTIONS = (["training", "validation", "test"] as const).map((split) => (
  { name: `--${split}`, value: "path", description: `Repo-relative ${split} file (.jsonl or .parquet) to download with --repo` }
));
const MODEL_SERVE_OPTIONS = [
  CONFIG_OPTION,
  { name: "--checkpoint", value: "path", description: "Foundation model directory (target: foundation)" },
  { name: "--tokenizer", value: "path", description: "Foundation tokenizer.json (target: foundation)" },
  { name: "--host", value: "host", description: "Bind host (localhost by default)" },
  { name: "--port", value: "port", description: "Bind port" },
  { name: "--device", value: "device", description: "cuda (pinned vLLM runtime)" },
  { name: "--max-tokens", value: "count", description: "Default response token limit" },
  { name: "--temperature", value: "number", description: "Default sampling temperature" },
  { name: "--top-p", value: "number", description: "Default nucleus sampling threshold" },
  { name: "--max-concurrent-requests", value: "count", description: "Maximum sequences in an upstream generation batch" },
  { name: "--context-length", value: "count", description: "Total context token budget (foundation: checkpoint limit; otherwise 16384)" },
  { name: "--gpu-memory-utilization", value: "fraction", description: "vLLM GPU memory budget fraction (default 0.8)" },
  { name: "--spec", value: "path", description: "Behavior spec whose instructions are enforced" },
  { name: "--no-spec-prompt", description: "Do not enforce the stored behavior-spec prompt" },
  { name: "--allow-remote", description: "Allow a non-loopback bind" },
  { name: "--api-key-env", value: "name", description: "Environment variable containing a bearer token" },
  { name: "--print-command", description: "Validate and print the launch plan without starting" },
  { name: "--print-client-config", value: "client", description: "Print Pi models.json; does not start serving" },
] as const satisfies readonly CliOptionDefinition[];

const COMMAND_DEFINITIONS: Record<string, CliCommandDefinition> = {
  info: {
    usage: "tt info",
    description: "Show the installed TT local runtime version and runner status.",
    options: [],
    maxPositionals: 0,
  },
  init: {
    usage: "tt init [options]",
    description: "Create a local tunedtensor.json behavior spec.",
    options: [
      { name: "--name", value: "name", description: "Behavior spec name" },
      { name: "--engine", value: "engine", description: "adapter (default), foundation or decision" },
      { name: "--model", value: "model", description: "Base model ID" },
      { name: "--output", value: "path", description: "Output spec path" },
      { name: "--profile", value: "profile", description: "Compatibility host profile (spark); creates only tunedtensor.json" },
      { name: "--config", value: "path", description: "Deprecated; put runtime/evaluation in tunedtensor.json" },
      { name: "--force", description: "Overwrite an existing output file" },
    ],
    maxPositionals: 0,
  },
  doctor: {
    usage: "tt doctor [tunedtensor.json] [--config path]",
    description: "Check the host and optional run input before starting work.",
    options: [CONFIG_OPTION],
    maxPositionals: 1,
  },
  hardware: {
    usage: "tt hardware [--config path] [--quick]",
    description: "Inventory this host and report what TT can train, fine-tune, or infer.",
    options: [
      CONFIG_OPTION,
      { name: "--quick", description: "Skip the bundled torch/uv runtime probe" },
    ],
    maxPositionals: 0,
  },
  validate: {
    usage: "tt validate [tunedtensor.json] [options]",
    description: "Validate a local behavior spec without executing it.",
    options: [CONFIG_OPTION],
    maxPositionals: 1,
  },
  run: {
    usage: "tt run [tunedtensor.json] [options]",
    description: "Run the baseline, fine-tuning, tuned evaluation, and report workflow.",
    options: [
      CONFIG_OPTION,
      { name: "--dry-run", description: "Write representative artifacts without GPU work" },
      VERBOSE_OPTION,
      QUIET_OPTION,
    ],
    maxPositionals: 1,
  },
  serve: {
    usage: "tt serve <model-id|active|base|foundation> [options]",
    description: "Serve an adapter, pretrained base, or foundation checkpoint with vLLM.",
    options: MODEL_SERVE_OPTIONS,
    minPositionals: 1,
    maxPositionals: 1,
    missingPositionalsMessage: "serve requires <model-id>",
  },
};

const TEXT_OPTIONS = [
  { name: "--fields", value: "columns", description: "Comma-separated text columns in input order (default input)" },
  { name: "--pii-model", value: "directory", description: "Mask sensitive text with patterns and a local Piiranha v1 model" },
  { name: "--patterns-only", description: "Mask using patterns alone (limited coverage)" },
];
const BATCH_OPTION = { name: "--batch-size", value: "count", description: "Inputs per inference call, 1 to 256" };
const OUTPUT_OPTION = { name: "--output", value: "path", description: "New file path (required, never overwritten)" };

const COMMAND_GROUPS: Record<string, CliCommandGroup> = {
  runs: {
    description: "Inspect and benchmark locally stored runs.",
    defaultSubcommand: "list",
    subcommands: {
      benchmark: {
        usage: "tt runs benchmark <decision-run> [--batch-size 1 | --model name (--port number | --predictions file)]",
        description: "Benchmark base and tuned decisions, or score a challenger on the same frozen holdout.",
        options: [
          BATCH_OPTION,
          { name: "--model", value: "name", description: "Challenger model identifier" },
          { name: "--port", value: "port", description: "Send holdout inputs to a local llama.cpp server on 127.0.0.1" },
          { name: "--predictions", value: "path", description: "Import predictions bound to input IDs and digests" },
          { name: "--save-predictions", value: "path", description: "Save local challenger predictions for replay" },
        ], minPositionals: 1, maxPositionals: 1,
      },
      list: { usage: "tt runs list [--config path]", description: "List local runs.", options: [CONFIG_OPTION], maxPositionals: 0 },
      get: { usage: "tt runs get <run-id> [--config path]", description: "Get a local run.", options: [CONFIG_OPTION], minPositionals: 1, maxPositionals: 1, missingPositionalsMessage: "runs get requires <run-id>" },
      events: { usage: "tt runs events <run-id> [--config path]", description: "List run events.", options: [CONFIG_OPTION], minPositionals: 1, maxPositionals: 1, missingPositionalsMessage: "runs events requires <run-id>" },
      report: { usage: "tt runs report <run-id> [--config path]", description: "Show the baseline-vs-tuned report, including deltas and regressions.", options: [CONFIG_OPTION], minPositionals: 1, maxPositionals: 1, missingPositionalsMessage: "runs report requires <run-id>" },
      audit: { usage: "tt runs audit <run-id> [--config path]", description: "Verify the run's event chain and report digest, and show its timeline and provenance.", options: [CONFIG_OPTION], minPositionals: 1, maxPositionals: 1, missingPositionalsMessage: "runs audit requires <run-id>" },
      compare: { usage: "tt runs compare <run-id-a> <run-id-b> [--config path]", description: "Compare two run reports.", options: [CONFIG_OPTION], minPositionals: 2, maxPositionals: 2, missingPositionalsMessage: "runs compare requires <run-id-a> <run-id-b>" },
    },
  },
  models: {
    description: "Inspect, predict, verify, prefetch, or serve local models.",
    defaultSubcommand: "list",
    subcommands: {
      predict: {
        usage: "tt models predict <decision-run> --input <data.jsonl> [options]",
        description: "Predict typed decisions with the saved question and checkpoint. Redaction is opt-in.",
        options: [
          { name: "--input", value: "path", description: "Local JSONL file (required)" },
          ...TEXT_OPTIONS, BATCH_OPTION,
          { name: "--min-confidence", value: "probability", description: "Abstain below this probability by returning a null decision" },
          { name: "--fallback", value: "label", description: "Use this decision label when abstaining" },
        ], minPositionals: 1, maxPositionals: 1,
      },
      list: { usage: "tt models list [--config path]", description: "List local models.", options: [CONFIG_OPTION], maxPositionals: 0 },
      get: { usage: "tt models get <model-id> [--config path]", description: "Get a local model.", options: [CONFIG_OPTION], minPositionals: 1, maxPositionals: 1, missingPositionalsMessage: "models get requires <model-id>" },
      verify: {
        usage: "tt models verify <model-id-or-artifact-path> [--config path]",
        description: "Verify a stored model or manifested artifact path.",
        options: [CONFIG_OPTION],
        minPositionals: 1,
        maxPositionals: 1,
        missingPositionalsMessage: "models verify requires <model-id-or-artifact-path>",
      },
      prefetch: {
        usage: "tt models prefetch [tunedtensor.json] [--repo org/name [--revision sha]] [options]",
        description: "Download the spec's base model and pin it in tunedtensor.lock.json, or download any model with --repo.",
        options: [CONFIG_OPTION, REPO_OPTION, REVISION_OPTION, VERBOSE_OPTION, QUIET_OPTION],
        maxPositionals: 1,
      },
      "verify-base": {
        usage: "tt models verify-base [tunedtensor.json] [options]",
        description: "Verify that the configured base-model snapshot is complete and locally available.",
        options: [CONFIG_OPTION, VERBOSE_OPTION, QUIET_OPTION],
        maxPositionals: 1,
      },
      active: {
        usage: "tt models active [--config path]",
        description: "Show the active adapter, or the protected base when none is active.",
        options: [CONFIG_OPTION],
        maxPositionals: 0,
      },
      activate: {
        usage: "tt models activate <model-id> [--config path]",
        description: "Activate a verified model whose general regression gate passed.",
        options: [CONFIG_OPTION],
        minPositionals: 1,
        maxPositionals: 1,
        missingPositionalsMessage: "models activate requires <model-id>",
      },
      rollback: {
        usage: "tt models rollback [--config path]",
        description: "Restore the previously active adapter or protected base.",
        options: [CONFIG_OPTION],
        maxPositionals: 0,
      },
      serve: {
        usage: "tt models serve <model-id|active|base|foundation> [options]",
        description: "Alias for `tt serve`.",
        options: MODEL_SERVE_OPTIONS,
        minPositionals: 1,
        maxPositionals: 1,
        missingPositionalsMessage: "models serve requires <model-id>",
      },
    },
  },
  datasets: {
    description: "Prepare and redact JSONL, inspect and split chat data, or download and verify Hugging Face datasets.",
    defaultSubcommand: "prefetch",
    subcommands: {
      redact: {
        usage: "tt datasets redact <data.jsonl> --output <file> (--pii-model <dir> | --patterns-only) [options]",
        description: "Write JSONL containing only the selected, masked text fields.",
        options: [OUTPUT_OPTION, ...TEXT_OPTIONS], minPositionals: 1, maxPositionals: 1,
      },
      prepare: {
        usage: "tt datasets prepare <data.jsonl> --spec <template> --output <new-spec> [options]",
        description: "Replace a decision template's examples with deduplicated labelled text. Redaction is opt-in.",
        options: [
          { name: "--spec", value: "path", description: "Decision template with task, labels and training settings" },
          OUTPUT_OPTION, ...TEXT_OPTIONS,
          { name: "--label-field", value: "column", description: "Expected answer column (default output)" },
          { name: "--group-by", value: "columns", description: "Keep rows sharing any of these comma-separated fields together" },
        ], minPositionals: 1, maxPositionals: 1,
      },
      inspect: {
        usage: "tt datasets inspect <data.jsonl>",
        description: "Validate local chat JSONL and report row count, hash, and bounded samples without changes.",
        options: [], minPositionals: 1, maxPositionals: 1,
      },
      split: {
        usage: "tt datasets split <data.jsonl> --output <new-directory> [options]",
        description: "Partition unsplit chat JSONL without changing the source or spec. Accepts a workspace path or pinned hf://datasets/org/repo@commit/file reference from a recorded download. Keep duplicate prompts together; preserve metadata.",
        options: [
          { name: "--output", value: "directory", description: "New output directory inside the workspace (parent must exist)" },
          { name: "--train", value: "ratio", description: "Training fraction (default 0.8)" },
          { name: "--validation", value: "ratio", description: "Validation fraction (default 0.1)" },
          { name: "--test", value: "ratio", description: "Test fraction (default 0.1); set 0 for train/validation only" },
          { name: "--seed", value: "seed", description: "Reproducible random group assignment (default 42)" },
          { name: "--method", value: "random|ordered", description: "Seeded group ordering or source order (default random)" },
          { name: "--group-by", value: "field", description: "Group field, with dotted paths supported; defaults to normalized user prompt" },
          { name: "--stratify-by", value: "field", description: "Keep similar ratios within each label/category" },
          { name: "--dry-run", description: "Show planned counts without writing files" },
        ], minPositionals: 1, maxPositionals: 1,
      },
      prefetch: {
        usage: "tt datasets prefetch [tunedtensor.json] [--repo org/name --training path [--test path]] [options]",
        description: "Download dataset_prebuilt.huggingface files and pin them in tunedtensor.lock.json, or download any dataset files with --repo. Resumes after interruption.",
        options: [CONFIG_OPTION, REPO_OPTION, REVISION_OPTION, ...SPLIT_OPTIONS, VERBOSE_OPTION, QUIET_OPTION],
        maxPositionals: 1,
      },
      verify: {
        usage: "tt datasets verify [tunedtensor.json] [options]",
        description: "Verify the cached dataset files and checksums without network access.",
        options: [CONFIG_OPTION, QUIET_OPTION],
        maxPositionals: 1,
      },
    },
  },
  assets: {
    description: "Find and verify downloaded Hugging Face datasets and models (manifests under ~/.tuned-tensor/assets).",
    defaultSubcommand: "list",
    subcommands: {
      list: { usage: "tt assets list", description: "List downloads, newest first.", options: [], maxPositionals: 0 },
      path: {
        usage: "tt assets path <org/name[@revision]>",
        description: "Print where a download lives on disk.",
        options: [],
        minPositionals: 1,
        maxPositionals: 1,
        missingPositionalsMessage: "assets path requires <org/name[@revision]>",
      },
      verify: {
        usage: "tt assets verify [org/name[@revision]]",
        description: "Re-hash downloaded files and compare them with their manifests (all downloads by default).",
        options: [],
        maxPositionals: 1,
      },
    },
  },
};

function hasHelpFlag(argv: string[]): boolean {
  return argv.includes("--help") || argv.includes("-h");
}

function printCommandHelp(definition: CliCommandDefinition): void {
  console.log(`Usage: ${definition.usage}\n\n${definition.description}`);
  if (definition.options.length > 0) {
    console.log("\nOptions:");
    for (const option of definition.options) {
      const label = option.value ? `${option.name} <${option.value}>` : option.name;
      console.log(`  ${label.padEnd(34)} ${option.description}`);
    }
  }
  console.log("  -h, --help                        Show help");
}

function printGroupHelp(command: string, group: CliCommandGroup): void {
  console.log(`Usage: tt ${command} <command> [options]\n\n${group.description}\n\nCommands:`);
  for (const [name, definition] of Object.entries(group.subcommands)) {
    console.log(`  ${name.padEnd(16)} ${definition.description}`);
  }
  console.log("\nRun `tt " + command + " <command> --help` for command-specific help.");
}

function parseCommandArguments(tokens: string[], definition: CliCommandDefinition): string[] {
  const options = new Map(definition.options.map((option) => [option.name, option]));
  const seen = new Set<string>();
  const positionals: string[] = [];
  let optionsEnded = false;

  for (let index = 0; index < tokens.length; index += 1) {
    const token = tokens[index]!;
    if (!optionsEnded && token === "--") {
      optionsEnded = true;
      continue;
    }
    if (!optionsEnded && token.startsWith("-")) {
      const equalsIndex = token.indexOf("=");
      const name = equalsIndex === -1 ? token : token.slice(0, equalsIndex);
      const inlineValue = equalsIndex === -1 ? undefined : token.slice(equalsIndex + 1);
      const option = options.get(name);
      if (!option) throw new Error(`Unknown option: ${name}`);
      if (seen.has(name)) throw new Error(`Option ${name} may only be specified once.`);
      seen.add(name);
      if (option.value) {
        if (inlineValue !== undefined) {
          if (!inlineValue) throw new Error(`Option ${name} requires a value.`);
          continue;
        }
        const value = tokens[index + 1];
        if (value === undefined || value.startsWith("-")) {
          throw new Error(`Option ${name} requires a value.`);
        }
        index += 1;
      } else if (inlineValue !== undefined) {
        throw new Error(`Option ${name} does not accept a value.`);
      }
      continue;
    }
    positionals.push(token);
  }

  if (positionals.length < (definition.minPositionals ?? 0)) {
    throw new Error(definition.missingPositionalsMessage ?? `Missing required argument. Usage: ${definition.usage}`);
  }
  if (definition.maxPositionals !== undefined && positionals.length > definition.maxPositionals) {
    throw new Error(`Too many arguments. Usage: ${definition.usage}`);
  }
  return positionals;
}

function parseCli(argv: string[]): ParsedCli {
  const command = argv[2] ?? "info";
  if (command === "--help" || command === "-h") {
    return { command: "info", positionals: [], help: "top" };
  }
  if (command === "--version" || command === "-V") {
    if (argv.length > 3) throw new Error(`${command} does not accept arguments.`);
    return { command, positionals: [], help: "command" };
  }
  if (command.startsWith("-")) throw new Error(`Unknown option: ${command}`);

  const definition = COMMAND_DEFINITIONS[command];
  if (definition) {
    if (hasHelpFlag(argv.slice(3))) {
      return { command, positionals: [], help: "command", definition };
    }
    return {
      command,
      positionals: parseCommandArguments(argv.slice(3), definition),
      help: "top",
      definition,
    };
  }

  const group = COMMAND_GROUPS[command];
  if (!group) throw new Error(`Unknown command: ${command}`);
  if (argv[3] === "--help" || argv[3] === "-h") {
    return { command, positionals: [], help: "group" };
  }

  const candidate = argv[3];
  let subcommand: string;
  let tokenStart: number;
  if (candidate && !candidate.startsWith("-")) {
    subcommand = candidate;
    tokenStart = 4;
  } else if (group.defaultSubcommand) {
    subcommand = group.defaultSubcommand;
    tokenStart = 3;
  } else {
    throw new Error(`${command} requires a subcommand. Run 'tt ${command} --help'.`);
  }
  const subcommandDefinition = group.subcommands[subcommand];
  if (!subcommandDefinition) throw new Error(`Unknown ${command} command: ${subcommand}`);
  if (hasHelpFlag(argv.slice(tokenStart))) {
    return { command, subcommand, positionals: [], help: "command", definition: subcommandDefinition };
  }
  return {
    command,
    subcommand,
    positionals: parseCommandArguments(argv.slice(tokenStart), subcommandDefinition),
    help: "top",
    definition: subcommandDefinition,
  };
}

/** `--repo` with split files names a dataset to download without a spec. */
function datasetSourceFromArgv(argv: string[]) {
  const repo = readOption(argv, "--repo");
  if (!repo) return undefined;
  const revision = readOption(argv, "--revision");
  const splits = Object.fromEntries((["training", "validation", "test"] as const)
    .flatMap((split) => {
      const path = readOption(argv, `--${split}`);
      return path ? [[split, path]] : [];
    })) as { training?: string; validation?: string; test?: string };
  if (!splits.training) {
    throw new Error("--repo needs --training <path> (a repo-relative .jsonl or .parquet file); --validation and --test are optional.");
  }
  const invalid = Object.values(splits).find((path) => !isRepoRelativePath(path));
  if (invalid) throw new Error(`Dataset files must be paths inside the repo, such as data/train.jsonl: ${invalid}`);
  // Downloads need no column mapping or evaluation split; adopting the files into a spec does.
  return {
    format: "chat_jsonl" as const,
    huggingface: huggingFaceDatasetSourceSchema.parse({ repo, ...(revision ? { revision } : {}) }),
    ...splits,
    training: splits.training,
  };
}

function textSource(argv: string[], input: string) {
  return {
    input: resolve(input), fields: readOption(argv, "--fields"),
    piiModel: readOption(argv, "--pii-model"), patternsOnly: hasFlag(argv, "--patterns-only"),
  };
}

function batchSize(argv: string[], fallback: number) {
  const size = readNumberOption(argv, "--batch-size") ?? fallback;
  if (!Number.isInteger(size) || size < 1 || size > 256) throw new Error("--batch-size must be an integer from 1 to 256.");
  return size;
}

function readNumberOption(argv: string[], name: string): number | undefined {
  const value = readOption(argv, name);
  return value ? Number(value) : undefined;
}

interface LocalConfigSelection {
  config: LocalRunnerConfig;
  path?: string;
}

async function configSelectionFromArgv(argv: string[], adjacentTo?: string, input?: LocalRunInput): Promise<LocalConfigSelection> {
  const specPath = adjacentTo ?? readOption(argv, "--spec") ?? resolve(cwd(), DEFAULT_LOCAL_SPEC_PATH);
  const resolved = await resolveProjectConfig(specPath, readOption(argv, "--config"), (message) => console.error(message), input);
  return { config: resolved.config, ...(resolved.legacyConfigPath ? { path: resolved.legacyConfigPath } : {}) };
}

async function configFromArgv(argv: string[], adjacentTo?: string): Promise<LocalRunnerConfig> {
  return (await configSelectionFromArgv(argv, adjacentTo)).config;
}

const DECISION_SERVE_MESSAGE = "Decision models are not served through vLLM. Load the tuned model directory with `laya.load(<model_dir>)`; see docs/local-runtime/decision.md.";

async function loadCliBehaviorSpec(inputPath: string, runId?: string) {
  const input = await loadLocalRunInput(inputPath, {
    ...(runId ? { runId } : {}),
  });
  if (input.kind === "foundation-spec") {
    throw new Error(
      `This spec uses engine "foundation". Use \`tt pipeline run --spec ${input.path}\`; the legacy adapter runner cannot execute foundation specs.`,
    );
  }
  if (input.kind === "decision-spec") {
    throw new Error(
      `This spec uses engine "decision". Use \`tt pipeline run --spec ${input.path}\`; the legacy adapter runner cannot execute decision specs.`,
    );
  }
  if (input.kind !== "spec") {
    throw new Error(`TT expects a tunedtensor.json behavior spec, not a full run request: ${input.path}`);
  }
  return input;
}

function printJson(value: unknown): void {
  console.log(JSON.stringify(value, null, 2));
}

function createConsoleReporter(options: { verbose: boolean; quiet: boolean }): LocalRunReporter | undefined {
  if (options.quiet) return undefined;
  return createRunConsoleReporter({ verbose: options.verbose });
}

async function verifyModelArtifactPath(input: string, config: LocalRunnerConfig): Promise<{
  manifest_path: string;
  integrity: Awaited<ReturnType<typeof assertArtifactManifest>>;
  artifact: Awaited<ReturnType<typeof assertUsableModelArtifact>>;
  contract: unknown;
}> {
  const inputPath = resolve(input);
  let manifestPath: string | undefined;
  let artifactUri = inputPath;
  if (basename(inputPath) === "artifact-manifest.json") {
    manifestPath = inputPath;
    const raw = JSON.parse(await readFile(inputPath, "utf8")) as { model?: { artifact_root?: unknown } };
    if (typeof raw.model?.artifact_root !== "string") {
      throw new Error(`Artifact manifest does not contain a model contract: ${inputPath}`);
    }
    artifactUri = raw.model.artifact_root;
  } else {
    const metadata = await stat(inputPath).catch(() => null);
    if (!metadata) throw new Error(`Model not found and artifact path does not exist: ${input}`);
    let current = metadata.isDirectory() ? inputPath : dirname(inputPath);
    for (let depth = 0; depth < 8; depth += 1) {
      const candidate = join(current, "artifact-manifest.json");
      const raw = await readFile(candidate, "utf8").catch(() => null);
      if (raw) {
        const parsed = JSON.parse(raw) as { model?: { artifact_root?: unknown } };
        if (
          typeof parsed.model?.artifact_root === "string"
          && resolve(parsed.model.artifact_root) === resolve(inputPath)
        ) {
          manifestPath = candidate;
          break;
        }
      }
      const parent = dirname(current);
      if (parent === current) break;
      current = parent;
    }
  }
  if (!manifestPath) {
    throw new Error(`No artifact manifest covering model path ${inputPath} was found in its parent run directory.`);
  }
  const integrity = await assertArtifactManifest(manifestPath, {
    requiredPaths: ["stage-metadata.json", "training-report.json"],
    scopeToRequired: true,
    verifyModel: true,
  });
  const manifest = JSON.parse(await readFile(manifestPath, "utf8")) as { model?: Record<string, unknown> };
  if (!manifest.model) throw new Error(`Artifact manifest does not contain a model contract: ${manifestPath}`);
  const artifact = await assertUsableModelArtifact(artifactUri);
  if (
    typeof manifest.model.base_model_artifact_uri === "string"
    && typeof manifest.model.base_model_fingerprint === "string"
  ) {
    const actualBaseFingerprint = await fingerprintLocalBaseModel(
      manifest.model.base_model_artifact_uri,
      typeof manifest.model.base_model === "string"
        ? manifest.model.base_model
        : undefined,
      config.paths.modelCache,
    );
    if (actualBaseFingerprint !== manifest.model.base_model_fingerprint) {
      throw new Error("Recorded local base-model content no longer matches the model artifact contract.");
    }
  }
  if (
    typeof manifest.model.artifact_root !== "string"
    || resolve(manifest.model.artifact_root) !== resolve(artifact.path)
  ) {
    throw new Error("Model path does not match the artifact covered by its manifest.");
  }
  return { manifest_path: manifestPath, integrity, artifact, contract: manifest.model };
}

async function modelSystemPrompt(args: {
  argv: string[];
  model: LocalModelRecord;
  store: LocalStore;
}): Promise<string | undefined> {
  const specPath = readOption(args.argv, "--spec");
  if (specPath && hasFlag(args.argv, "--no-spec-prompt")) {
    throw new Error("Use only one of --spec or --no-spec-prompt.");
  }
  if (hasFlag(args.argv, "--no-spec-prompt")) return undefined;

  let spec: SpecSnapshot;
  if (specPath) {
    const input = JSON.parse(await readFile(resolve(specPath), "utf8")) as unknown;
    const local = localBehaviorSpecFileSchema.safeParse(input);
    if (!local.success) {
      throw new Error(`--spec must contain a tunedtensor.json behavior spec: ${resolve(specPath)}`);
    }
    if (isFoundationSpecFile(local.data)) {
      throw new Error("Foundation specs have no Hugging Face base model. Use `tt serve foundation --checkpoint <model-dir> --tokenizer <tokenizer.json>`.");
    }
    if (isDecisionSpecFile(local.data)) throw new Error(DECISION_SERVE_MESSAGE);
    spec = local.data;
  } else {
    const runRequestPath = join(args.store.paths.runsDir, args.model.run_id, "request.json");
    let persistedRequest: FineTuneRunRequest | null = null;
    try {
      persistedRequest = fineTuneRunRequestSchema.parse(JSON.parse(await readFile(runRequestPath, "utf8")));
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    }
    spec = persistedRequest?.spec_snapshot
      ?? (await args.store.getSpec(args.model.behavior_spec_id)).spec;
  }
  if (spec.base_model !== args.model.base_model) {
    throw new Error(
      `Behavior spec base model ${spec.base_model} does not match stored model base ${args.model.base_model}.`,
    );
  }
  const prompt = buildSystemMessage(spec);
  const metadata = JSON.parse(
    await readFile(join(args.model.artifact_dir, "stage-metadata.json"), "utf8"),
  ) as { system_prompt_sha256?: unknown };
  const promptHash = createHash("sha256").update(prompt).digest("hex");
  if (metadata.system_prompt_sha256 !== promptHash) {
    throw new Error(
      "Behavior spec instructions do not match the prompt fingerprint used for this trained model. "
      + "Pass the original --spec, or use --no-spec-prompt only when this change is intentional.",
    );
  }
  return prompt;
}

function modelServeDevice(argv: string[]): "cpu" | "cuda" | undefined {
  const value = readOption(argv, "--device");
  if (value === undefined || value === "cpu" || value === "cuda") {
    return value;
  }
  throw new Error(`--device must be cuda or cpu; got: ${value}`);
}

function printServeClientConfig(argv: string[], launch: LocalModelServerLaunch): boolean {
  const client = readOption(argv, "--print-client-config");
  if (client === undefined) return false;
  if (client !== "pi") throw new Error("--print-client-config must be pi.");
  if (hasFlag(argv, "--print-command")) throw new Error("Use only one of --print-command or --print-client-config.");
  const apiKeyEnv = readOption(argv, "--api-key-env");
  if (apiKeyEnv && !/^[A-Za-z_][A-Za-z0-9_]*$/.test(apiKeyEnv)) {
    throw new Error("--api-key-env must be a plain environment variable name for Pi config.");
  }
  const url = new URL(launch.url);
  if (url.hostname === "0.0.0.0") url.hostname = "127.0.0.1";
  if (url.hostname === "[::]") url.hostname = "[::1]";
  url.pathname = "/v1";
  printJson({
    providers: {
      "tt-local": {
        baseUrl: url.toString(),
        api: "openai-completions",
        apiKey: apiKeyEnv ? "${" + apiKeyEnv + "}" : "tt-local",
        compat: {
          supportsStore: false,
          supportsDeveloperRole: false,
          supportsReasoningEffort: false,
          supportsUsageInStreaming: true,
          maxTokensField: "max_tokens",
        },
        models: [...new Set(launch.env.TT_FOUNDATION_CHECKPOINT ? [launch.modelName] : [launch.modelName, `base:${launch.env.TT_BASE_MODEL}`])].map((id) => ({
          id,
          name: id,
          // This endpoint exports ordinary text/tool calls, not reasoning-effort controls.
          reasoning: false,
          input: ["text"],
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
          contextWindow: Number(launch.env.TT_CONTEXT_LENGTH),
          maxTokens: Number(launch.env.TT_MAX_TOKENS),
        })),
      },
    },
  });
  return true;
}

async function serveStoredModelFromCli(args: {
  argv: string[];
  modelId: string;
  config: LocalRunnerConfig;
}): Promise<void> {
  const store = createLocalStore(args.config.storeRoot);
  const model = await store.getModel(args.modelId);
  const verified = await verifyStoredModel(model, args.config);
  const launch = buildLocalModelServerLaunch({
    model,
    config: args.config,
    options: {
      host: readOption(args.argv, "--host"),
      port: readNumberOption(args.argv, "--port"),
      device: modelServeDevice(args.argv),
      maxTokens: readNumberOption(args.argv, "--max-tokens"),
      temperature: readNumberOption(args.argv, "--temperature"),
      topP: readNumberOption(args.argv, "--top-p"),
      maxConcurrentRequests: readNumberOption(args.argv, "--max-concurrent-requests"),
      contextLength: readNumberOption(args.argv, "--context-length"),
      gpuMemoryUtilization: readNumberOption(args.argv, "--gpu-memory-utilization"),
      systemPrompt: await modelSystemPrompt({ argv: args.argv, model, store }),
      allowRemote: hasFlag(args.argv, "--allow-remote"),
      apiKeyEnv: readOption(args.argv, "--api-key-env"),
      baseModelRevision: (() => {
        const contract = verified.contract as { base_model_revision?: unknown };
        return typeof contract.base_model_revision === "string" ? contract.base_model_revision : undefined;
      })(),
      baseModelArtifactUri: (() => {
        const contract = verified.contract as { base_model_artifact_uri?: unknown };
        return typeof contract.base_model_artifact_uri === "string" ? contract.base_model_artifact_uri : undefined;
      })(),
    },
  });
  if (printServeClientConfig(args.argv, launch)) return;
  if (hasFlag(args.argv, "--print-command")) {
    printJson({
      ok: true,
      model_id: model.id,
      url: launch.url,
      command: launch.displayCommand,
      artifact_path: launch.artifactPath,
      manifest_path: verified.manifest_path,
      integrity: verified.integrity,
    });
    return;
  }
  process.stderr.write(`[tt] verified ${verified.integrity.checked} artifact file(s)\n`);
  await serveLocalModel(launch);
}

function serveOptionsFromArgv(argv: string[]) {
  return {
    host: readOption(argv, "--host"),
    port: readNumberOption(argv, "--port"),
    device: modelServeDevice(argv),
    maxTokens: readNumberOption(argv, "--max-tokens"),
    temperature: readNumberOption(argv, "--temperature"),
    topP: readNumberOption(argv, "--top-p"),
    maxConcurrentRequests: readNumberOption(argv, "--max-concurrent-requests"),
    contextLength: readNumberOption(argv, "--context-length"),
    gpuMemoryUtilization: readNumberOption(argv, "--gpu-memory-utilization"),
    allowRemote: hasFlag(argv, "--allow-remote"),
    apiKeyEnv: readOption(argv, "--api-key-env"),
  };
}

async function serveBaseModelFromCli(args: {
  argv: string[];
  config: LocalRunnerConfig;
}): Promise<void> {
  const explicitSpecPath = readOption(args.argv, "--spec");
  if (explicitSpecPath && hasFlag(args.argv, "--no-spec-prompt")) {
    throw new Error("Use only one of --spec or --no-spec-prompt.");
  }
  const defaultSpecPath = resolve(DEFAULT_LOCAL_SPEC_PATH);
  const specPath = explicitSpecPath
    ? resolve(explicitSpecPath)
    : (await stat(defaultSpecPath).catch(() => null))?.isFile()
      ? defaultSpecPath
      : undefined;
  const spec = specPath
    ? localBehaviorSpecFileSchema.parse(
      JSON.parse(await readFile(specPath, "utf8")) as unknown,
    )
    : undefined;
  if (spec && isFoundationSpecFile(spec)) {
    throw new Error("Foundation specs have no Hugging Face base model. Use `tt serve foundation --checkpoint <model-dir> --tokenizer <tokenizer.json>`.");
  }
  if (spec && isDecisionSpecFile(spec)) throw new Error(DECISION_SERVE_MESSAGE);
  let baseModel = spec?.base_model;
  if (!baseModel) {
    const store = createLocalStore(args.config.storeRoot);
    const active = await getActiveModel(store);
    const referenceModel = active.model
      ?? (active.pointer?.previous_model_id
        ? await store.getModel(active.pointer.previous_model_id)
        : null);
    baseModel = referenceModel?.base_model;
  }
  if (!baseModel) {
    throw new Error(
      "Cannot identify the protected base model. Pass --spec <tunedtensor.json> "
      + "or activate a model first.",
    );
  }
  const launch = buildLocalBaseModelServerLaunch({
    baseModel,
    config: args.config,
    options: {
      ...serveOptionsFromArgv(args.argv),
      systemPrompt: explicitSpecPath && !hasFlag(args.argv, "--no-spec-prompt")
        ? buildSystemMessage(spec!)
        : undefined,
      baseModelRevision: spec?.hyperparameters?.base_model_revision ?? defaultBaseModelRevision(baseModel),
    },
  });
  if (printServeClientConfig(args.argv, launch)) return;
  if (hasFlag(args.argv, "--print-command")) {
    printJson({
      ok: true,
      model_id: null,
      base_model: baseModel,
      url: launch.url,
      command: launch.displayCommand,
    });
    return;
  }
  await serveLocalModel(launch);
}

async function serveModelTargetFromCli(args: {
  argv: string[];
  target: string;
  config: LocalRunnerConfig;
}): Promise<void> {
  if (args.target === "foundation") {
    const checkpoint = readOption(args.argv, "--checkpoint");
    const tokenizer = readOption(args.argv, "--tokenizer");
    if (!checkpoint || !tokenizer) {
      throw new Error("Foundation serving requires --checkpoint <model-dir> and --tokenizer <tokenizer.json>.");
    }
    const specPath = readOption(args.argv, "--spec");
    if (specPath && hasFlag(args.argv, "--no-spec-prompt")) {
      throw new Error("Use only one of --spec or --no-spec-prompt.");
    }
    const spec = specPath
      ? localBehaviorSpecFileSchema.parse(JSON.parse(await readFile(resolve(specPath), "utf8")))
      : undefined;
    if (spec && !isFoundationSpecFile(spec)) throw new Error("Foundation serving requires a foundation spec.");
    const launch = buildFoundationModelServerLaunch({
      checkpoint,
      tokenizer,
      config: args.config,
      options: {
        ...serveOptionsFromArgv(args.argv),
        systemPrompt: spec ? buildSystemMessage(spec) : undefined,
      },
    });
    if (printServeClientConfig(args.argv, launch)) return;
    if (hasFlag(args.argv, "--print-command")) {
      printJson({
        ok: true,
        model_id: launch.modelName,
        url: launch.url,
        command: launch.displayCommand,
        checkpoint: launch.env.TT_FOUNDATION_CHECKPOINT,
        tokenizer: launch.env.TT_FOUNDATION_TOKENIZER,
      });
      return;
    }
    await serveLocalModel(launch);
    return;
  }
  if (readOption(args.argv, "--checkpoint") || readOption(args.argv, "--tokenizer")) {
    throw new Error("--checkpoint and --tokenizer require the foundation target.");
  }
  if (args.target === "base") {
    return serveBaseModelFromCli(args);
  }
  if (args.target === "active") {
    const store = createLocalStore(args.config.storeRoot);
    const active = await getActiveModel(store);
    if (!active.model) {
      throw new Error(
        "No adapter is active. `tt serve active` would serve the protected base model. "
        + "Activate a verified adapter first with `tt models activate <model-id>`, or pass `tt serve base` explicitly.",
      );
    }
    return serveStoredModelFromCli({
      argv: args.argv,
      modelId: active.model.id,
      config: args.config,
    });
  }
  return serveStoredModelFromCli({
    argv: args.argv,
    modelId: args.target,
    config: args.config,
  });
}

async function main(argv: string[]): Promise<void> {
  const cli = parseCli(argv);
  const command = cli.command;

  if (command === "--version" || command === "-V") {
    console.log(TT_LOCAL_VERSION);
    return;
  }
  if (cli.help === "top" && (argv[2] === "--help" || argv[2] === "-h")) {
    printHelp();
    return;
  }
  if (cli.help === "group") {
    printGroupHelp(command, COMMAND_GROUPS[command]!);
    return;
  }
  if (cli.help === "command" && cli.definition) {
    printCommandHelp(cli.definition);
    return;
  }

  if (command === "info") {
    const info = getLocalRunnerInfo();
    console.log(`${info.name}: ${info.description}`);
    console.log(`Version: ${info.version}`);
    console.log(`Status: ${info.status}`);
    return;
  }

  if (command === "doctor") {
    const inputPath = resolve(cli.positionals[0] ?? DEFAULT_LOCAL_SPEC_PATH);
    const configSelection = await configSelectionFromArgv(argv, inputPath);
    const hasDefaultSpec = cli.positionals[0]
      ? true
      : Boolean((await stat(inputPath).catch(() => null))?.isFile());
    let request: FineTuneRunRequest | undefined;
    let foundationSpec: import("./contracts.js").LocalFoundationSpecFile | undefined;
    if (hasDefaultSpec) {
      const input = await loadLocalRunInput(inputPath);
      if (input.kind === "foundation-spec") {
        foundationSpec = input.spec;
      } else if (input.kind === "decision-spec") {
        // Decision runs need no CUDA or adapter model checks; host checks still apply.
      } else if (input.kind === "spec") {
        request = input.request;
      } else {
        throw new Error(`TT expects a tunedtensor.json behavior spec, not a full run request: ${input.path}`);
      }
    }
    const checks = await runDoctor(configSelection.config, request, foundationSpec);
    const ok = checks.every((check) => check.ok);
    printJson({
      ok,
      config_path: configSelection.path ?? null,
      checks,
    });
    try {
      await assessHardware({
        config: configSelection.config,
        quick: true,
      });
    } catch {
      // Status/context still work without a snapshot; doctor remains the gate.
      // A quick write fills an empty cache and will not replace a fresh full probe.
    }
    if (!ok) process.exitCode = 1;
    return;
  }

  if (command === "hardware") {
    const configSelection = await configSelectionFromArgv(argv);
    const report = await assessHardware({
      config: configSelection.config,
      quick: hasFlag(argv, "--quick"),
    });
    printJson({
      ...report,
      config_path: configSelection.path ?? null,
    });
    return;
  }

  if (command === "init") {
    const outputPath = resolve(readOption(argv, "--output") ?? DEFAULT_LOCAL_SPEC_PATH);
    const profile = readOption(argv, "--profile");
    if (profile !== undefined && profile !== "spark") {
      throw new Error(`--profile must be spark, got: ${profile}`);
    }
    const engine = readOption(argv, "--engine") ?? "adapter";
    if (engine !== "adapter" && engine !== "foundation" && engine !== "decision") {
      throw new Error(`--engine must be adapter, foundation or decision, got: ${engine}`);
    }
    if (engine === "foundation" && readOption(argv, "--model")) {
      throw new Error("Foundation specs do not take --model; they train a tokenizer and GPT from scratch.");
    }
    if (readOption(argv, "--config")) throw new Error("tt init uses one tunedtensor.json; put overrides in runtime/evaluation instead of --config.");
    const spec = await initLocalSpecFile({
      outputPath,
      name: readOption(argv, "--name") ?? (engine === "foundation" ? "Foundation chat model" : engine === "decision" ? "Local decision model" : "Local Tuned Tensor Spec"),
      engine,
      baseModel: engine === "foundation" ? undefined : (readOption(argv, "--model") ?? (engine === "decision" ? undefined : "Qwen/Qwen3.5-2B")),
      force: hasFlag(argv, "--force"),
    });
    // Spark uses the same defaults; initialization creates only the core spec.
    const configPath = undefined;
    printJson({
      ok: true,
      path: outputPath,
      id: spec.id,
      name: spec.name,
      engine: spec.engine ?? "adapter",
      base_model: isFoundationSpecFile(spec) ? null : spec.base_model,
      config_path: configPath ?? null,
    });
    return;
  }

  if (command === "validate") {
    const inputPath = resolve(cli.positionals[0] ?? DEFAULT_LOCAL_SPEC_PATH);
    const loaded = await loadLocalRunInput(inputPath);
    if (loaded.kind === "foundation-spec") {
      assertFoundationSpecReady(loaded.spec);
      printJson({
        ok: true,
        input_path: loaded.path,
        engine: "foundation",
        pipeline: "tt pipeline run --spec",
      });
      return;
    }
    if (loaded.kind === "decision-spec") {
      const validation = validateBehaviorSpec(loaded);
      if (!validation.valid) throw new Error(`Invalid decision spec:\n${validation.errors.join("\n")}`);
      printJson({
        ok: true,
        input_path: loaded.path,
        engine: "decision",
        base_model: loaded.spec.base_model,
        warnings: validation.warnings,
        pipeline: "tt pipeline run --spec",
      });
      return;
    }
    if (loaded.kind !== "spec") {
      throw new Error(`TT expects a tunedtensor.json behavior spec, not a full run request: ${loaded.path}`);
    }
    const input = loaded;
    assertLocalRunInputReady(input.request);
    const configSelection = await configSelectionFromArgv(argv, inputPath);
    const remoteDataset = huggingFaceDataset(input.request);
    let validated: Awaited<ReturnType<typeof validateLocalFineTuneInput>>;
    try {
      validated = await validateLocalFineTuneInput({
        request: input.request,
        config: configSelection.config,
      });
    } catch (error) {
      if (!(error instanceof DatasetNotDownloadedError) || !remoteDataset) throw error;
      // The spec is valid; its dataset contents can only be checked once cached.
      const config = localRunnerConfigSchema.parse(configSelection.config);
      printJson({
        ok: true,
        input_path: input.path,
        config_path: configSelection.path ?? null,
        behavior_spec_id: input.request.behavior_spec_id,
        base_model: input.request.spec_snapshot.base_model,
        dataset_format: remoteDataset.format,
        dataset_status: "not_downloaded",
        dataset_huggingface: remoteDataset.huggingface,
        next_step: `tt datasets prefetch ${relative(cwd(), input.path) || input.path}`,
        artifact_root: config.artifactRoot,
        store_root: config.storeRoot,
        dry_run: config.dryRun,
      });
      return;
    }
    const request = validated.request;
    const config = validated.config;
    printJson({
      ok: true,
      input_path: input.path,
      config_path: configSelection.path ?? null,
      behavior_spec_id: request.behavior_spec_id,
      base_model: request.spec_snapshot.base_model,
      dataset_format: request.dataset_prebuilt?.format ?? null,
      ...(request.dataset_source ? { dataset_status: "cached", dataset_source: request.dataset_source } : {}),
      artifact_root: config.artifactRoot,
      store_root: config.storeRoot,
      dry_run: config.dryRun,
    });
    return;
  }

  if (command === "run") {
    const inputPath = resolve(cli.positionals[0] ?? DEFAULT_LOCAL_SPEC_PATH);
    const input = await loadCliBehaviorSpec(inputPath);
    const configSelection = await configSelectionFromArgv(argv, inputPath, input);
    const configInput = configSelection.config;
    const config = localRunnerConfigSchema.parse({
      ...configInput,
      dryRun: hasFlag(argv, "--dry-run") ? true : configInput.dryRun,
    });
    assertLocalRunInputReady(input.request);
    const reporter = createConsoleReporter({
      verbose: hasFlag(argv, "--verbose"),
      quiet: hasFlag(argv, "--quiet"),
    });
    // A projection of the spec that `tt` hands us sits beside it, so the lock path is the same.
    const lock = await readSpecLock(input.path);
    const ensured = await ensureDatasetCached({ request: applySpecLock(input.request, lock), config, reporter });
    const validated = await validateLocalFineTuneInput({
      request: ensured.request,
      config,
    });
    let request = validated.request;
    if (
      !config.dryRun
      && !config.paths.baseModel
      && !request.hyperparameters.base_model_revision
    ) {
      const prefetch = await prefetchBaseModel({
        request,
        config,
        reporter,
      });
      if (!prefetch.snapshot_revision) {
        throw new Error("Base-model prefetch did not return an immutable snapshot revision.");
      }
      request = fineTuneRunRequestSchema.parse({
        ...request,
        hyperparameters: {
          ...request.hyperparameters,
          base_model_revision: prefetch.snapshot_revision,
        },
      });
    }
    // Check after the base-model prefetch above, so a fresh cache still downloads first.
    if (!config.dryRun) await enforceSpecLock({ specPath: input.path, request, config, reporter });
    // `tt` may hand us a temporary projection of the spec (cloud-only keys
    // removed); its path and bytes are not the user's file, so record only the
    // spec snapshot digest in that case.
    const specFile = /^\..+\.tt-local-/.test(basename(input.path))
      ? undefined
      : { path: input.path, sha256: specHash(await readFile(input.path, "utf8")) };
    if (input.spec.pipeline) {
      const result = await runLocalPipeline({ request, config, reporter, pipeline: pipelineForRunInput(input) as LocalPipeline, projectSpec: input.spec, specFile });
      printJson(result);
      return;
    }
    const result = await runLocalFineTune({ request, config, reporter, specFile });
    printJson({
      status: result.report.status,
      run_id: result.report.run_id,
      behavior_spec_id: result.report.behavior_spec_id,
      report_path: result.reportPath,
      artifact_dir: result.artifactDir,
      ...(!config.dryRun ? {
        model_id: `local-${result.report.run_id}`,
        fine_tuned_model_id: result.report.fine_tuned_model_id,
      } : {}),
      training_log: result.report.training.log_uri,
      baseline_eval: result.report.artifact_uris.baseline_eval,
      candidate_eval: result.report.artifact_uris.candidate_eval,
      comparison: result.report.comparison,
      task_quality: result.report.task_quality,
      general_regression: result.report.general_regression,
    });
    return;
  }

  if (command === "serve") {
    const config = await configFromArgv(argv);
    await serveModelTargetFromCli({
      argv,
      target: cli.positionals[0]!,
      config,
    });
    return;
  }

  if (command === "runs") {
    const subcommand = cli.subcommand!;
    if (subcommand === "benchmark") {
      const run = resolve(cli.positionals[0]!);
      const model = readOption(argv, "--model");
      const port = readOption(argv, "--port");
      const predictions = readOption(argv, "--predictions");
      const savePredictions = readOption(argv, "--save-predictions");
      if (!model && !port && !predictions && !savePredictions) return printJson(await profileDecision(run, batchSize(argv, 1)));
      if (!model) throw new Error("Provide --model to identify the challenger.");
      if (readOption(argv, "--batch-size")) throw new Error("--batch-size only applies to local decision inference.");
      return printJson(await benchmarkChallenger({ run, model, port, predictions, savePredictions }));
    }
    const config = await configFromArgv(argv);
    const store = createLocalStore(config.storeRoot);
    if (subcommand === "list") return printJson(await store.listRuns());
    if (subcommand === "get") {
      const id = cli.positionals[0];
      if (!id) throw new Error("runs get requires <run-id>");
      return printJson(await store.getRun(id));
    }
    if (subcommand === "events") {
      const id = cli.positionals[0];
      if (!id) throw new Error("runs events requires <run-id>");
      return printJson(await store.getRunEvents(id));
    }
    if (subcommand === "report") {
      const id = cli.positionals[0];
      if (!id) throw new Error("runs report requires <run-id>");
      return printJson(await store.getRunReport(id));
    }
    if (subcommand === "audit") {
      const id = cli.positionals[0];
      if (!id) throw new Error("runs audit requires <run-id>");
      const audit = await auditRun(store, id);
      printJson(audit);
      if (audit.verdict === "tampered") process.exitCode = 2;
      return;
    }
    if (subcommand === "compare") {
      const idA = cli.positionals[0];
      const idB = cli.positionals[1];
      if (!idA || !idB) throw new Error("runs compare requires <run-id-a> <run-id-b>");
      const [reportA, reportB] = await Promise.all([
        store.getRunReport(idA),
        store.getRunReport(idB),
      ]);
      return printJson(compareRuns(reportA, reportB));
    }
    throw new Error(`Unknown runs command: ${subcommand}`);
  }

  if (command === "datasets") {
    const subcommand = cli.subcommand!;
    if (subcommand === "prepare" || subcommand === "redact") {
      const output = readOption(argv, "--output");
      if (!output) throw new Error("Provide --output for a new file.");
      return printJson(await prepareDataset(subcommand, {
        ...textSource(argv, cli.positionals[0]!), output: resolve(output),
        spec: readOption(argv, "--spec"), labelField: readOption(argv, "--label-field"), groupBy: readOption(argv, "--group-by"),
      }));
    }
    if (subcommand === "inspect") return printJson(await inspectDatasetFile(cwd(), cli.positionals[0]!));
    if (subcommand === "split") {
      const numeric = (name: string, fallback: number) => readOption(argv, name) === undefined ? fallback : Number(readOption(argv, name));
      const prepared = await prepareDatasetSplit(cwd(), {
        file: cli.positionals[0], output: readOption(argv, "--output"),
        train: numeric("--train", 0.8), validation: numeric("--validation", 0.1), test: numeric("--test", 0.1),
        seed: readOption(argv, "--seed") ?? "42", method: readOption(argv, "--method") ?? "random",
        group_by: readOption(argv, "--group-by"), stratify_by: readOption(argv, "--stratify-by"),
      });
      return printJson(hasFlag(argv, "--dry-run") ? prepared.preview : await executeDatasetSplit(cwd(), prepared));
    }
    const inputPath = resolve(cli.positionals[0] ?? DEFAULT_LOCAL_SPEC_PATH);
    const config = readOption(argv, "--repo")
      ? await resolveDownloadConfig(inputPath, readOption(argv, "--config"), (message) => console.error(message))
      : await configFromArgv(argv, inputPath);
    if (subcommand !== "prefetch" && subcommand !== "verify") throw new Error(`Unknown datasets command: ${subcommand}`);
    const reporter = createConsoleReporter({
      verbose: hasFlag(argv, "--verbose"),
      quiet: hasFlag(argv, "--quiet"),
    });
    const source = datasetSourceFromArgv(argv);
    if (source) {
      if (subcommand !== "prefetch") throw new Error("--repo applies to `tt datasets prefetch`; use `tt assets verify` for downloads.");
      return printJson(await prefetchHuggingFaceDataset({ request: { dataset_prebuilt: source }, config, reporter }));
    }
    const input = await loadCliBehaviorSpec(inputPath);
    // An unpinned spec dataset keeps its locked commit; pin a new revision in the spec to move it.
    const report = await prefetchHuggingFaceDataset({
      request: applySpecLock(input.request, await readSpecLock(input.path)),
      config,
      localOnly: subcommand === "verify",
      reporter,
    });
    if (subcommand === "prefetch") {
      await writeSpecLockEntry(input.path, "dataset", {
        repo: report.repo,
        revision: report.revision,
        files: (await snapshotDigests(report.snapshot_path, Object.values(report.files).flatMap((file) => file ? [file.path] : []))).files,
      });
    }
    return printJson({ ...report, input_path: input.path, ...(subcommand === "prefetch" ? { lock_path: specLockPath(input.path) } : {}) });
  }

  if (command === "assets") {
    const subcommand = cli.subcommand!;
    if (subcommand === "list") return printJson(await listAssets());
    if (subcommand === "path") {
      const asset = await findAsset(cli.positionals[0]!);
      console.log(asset.snapshot_path);
      return;
    }
    if (subcommand === "verify") {
      const assets = cli.positionals[0] ? [await findAsset(cli.positionals[0])] : await listAssets();
      const results = [];
      for (const asset of assets) {
        results.push({ kind: asset.kind, repo: asset.repo, revision: asset.revision, ...await verifyAsset(asset) });
      }
      printJson({ ok: results.every((result) => result.ok), assets: results });
      if (!results.every((result) => result.ok)) process.exitCode = 2;
      return;
    }
    throw new Error(`Unknown assets command: ${subcommand}`);
  }

  if (command === "models") {
    const subcommand = cli.subcommand!;
    if (subcommand === "predict") {
      const input = readOption(argv, "--input");
      if (!input) throw new Error("Provide --input with a JSONL file.");
      const threshold = readNumberOption(argv, "--min-confidence");
      if (threshold !== undefined && (!Number.isFinite(threshold) || threshold < 0 || threshold > 1)) {
        throw new Error("--min-confidence must be between 0 and 1.");
      }
      return printJson(await predictDecision(textSource(argv, input), resolve(cli.positionals[0]!), batchSize(argv, 8),
        threshold, readOption(argv, "--fallback")));
    }
    const modelInputPath = subcommand === "prefetch" || subcommand === "verify-base"
      ? resolve(cli.positionals[0] ?? DEFAULT_LOCAL_SPEC_PATH)
      : undefined;
    const config = subcommand === "prefetch" && readOption(argv, "--repo")
      ? await resolveDownloadConfig(modelInputPath!, readOption(argv, "--config"), (message) => console.error(message))
      : await configFromArgv(argv, modelInputPath);
    const store = createLocalStore(config.storeRoot);
    if (subcommand === "list") return printJson(await store.listModels());
    if (subcommand === "get") {
      const id = cli.positionals[0];
      if (!id) throw new Error("models get requires <model-id>");
      const model = await store.getModel(id);
      const verified = await verifyStoredModel(model, config);
      return printJson({
        ok: true,
        model,
        ...verified,
      });
    }
    if (subcommand === "verify") {
      const id = cli.positionals[0];
      if (!id) throw new Error("models verify requires <model-id-or-artifact-path>");
      if (await stat(resolve(id)).then(() => true, () => false)) {
        return printJson({ ok: true, model: null, ...await verifyModelArtifactPath(id, config) });
      }
      const model = await store.getModel(id);
      const verified = await verifyStoredModel(model, config);
      return printJson({ ok: true, model, ...verified });
    }
    if (subcommand === "active") {
      const active = await getActiveModel(store);
      return printJson({
        active: active.model?.id ?? "base",
        pointer: active.pointer,
        model: active.model,
      });
    }
    if (subcommand === "activate") {
      const id = cli.positionals[0];
      if (!id) throw new Error("models activate requires <model-id>");
      const model = await store.getModel(id);
      const verified = await verifyStoredModel(model, config);
      await verifyActivationEvidence(model);
      const pointer = await activateModel(store, model.id);
      return printJson({
        active: pointer.model_id,
        pointer,
        manifest_path: verified.manifest_path,
        integrity: verified.integrity,
      });
    }
    if (subcommand === "rollback") {
      const current = await getActiveModel(store);
      if (current.pointer?.previous_model_id) {
        const previous = await store.getModel(current.pointer.previous_model_id);
        await verifyStoredModel(previous, config);
        await verifyActivationEvidence(previous);
      }
      const pointer = await rollbackActiveModel(store);
      return printJson({ active: pointer.model_id ?? "base", pointer });
    }
    if (subcommand === "prefetch" || subcommand === "verify-base") {
      const reporter = createConsoleReporter({
        verbose: hasFlag(argv, "--verbose"),
        quiet: hasFlag(argv, "--quiet"),
      });
      const repo = readOption(argv, "--repo");
      if (repo) {
        if (subcommand !== "prefetch") throw new Error("--repo applies to `tt models prefetch`; use `tt assets verify` for downloads.");
        const revision = readOption(argv, "--revision");
        return printJson(await prefetchBaseModel({ source: { repo, ...(revision ? { revision } : {}) }, config, reporter }));
      }
      const input = await loadCliBehaviorSpec(modelInputPath!);
      const report = await prefetchBaseModel({
        request: input.request,
        config,
        localOnly: subcommand === "verify-base",
        reporter,
      });
      const locked = subcommand === "prefetch" && report.snapshot_path && report.snapshot_revision;
      if (locked) {
        await writeSpecLockEntry(input.path, "base_model", {
          repo: report.base_model,
          revision: report.snapshot_revision!,
          files: (await snapshotDigests(report.snapshot_path!)).files,
        });
      }
      return printJson({
        ...report,
        input_path: input.path,
        ...(locked ? { lock_path: specLockPath(input.path) } : {}),
      });
    }
    if (subcommand === "serve") {
      const id = cli.positionals[0];
      if (!id) throw new Error("models serve requires <model-id>");
      await serveModelTargetFromCli({ argv, target: id, config });
      return;
    }
    throw new Error(`Unknown models command: ${subcommand}`);
  }

  console.error(`Unknown command: ${command}`);
  process.exitCode = 1;
}

function isCliEntrypoint(): boolean {
  if (!process.argv[1]) return false;
  return realpathSync(fileURLToPath(import.meta.url)) === realpathSync(process.argv[1]);
}

if (isCliEntrypoint()) {
  main(process.argv).catch((error) => {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 1;
  });
}
