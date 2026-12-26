/** Shared by the runtime parser, terminal completion and agent command lookup. */
interface CliOptionDefinition {
  name: string;
  value?: string;
  required?: boolean;
  description: string;
}

export interface CliCommandDefinition {
  usage: string;
  aliasFor?: string;
  description: string;
  options: readonly CliOptionDefinition[];
  minPositionals?: number;
  maxPositionals?: number;
  missingPositionalsMessage?: string;
}

export interface CliCommandGroup {
  description: string;
  defaultSubcommand?: string;
  subcommands: Record<string, CliCommandDefinition>;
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

export const COMMAND_DEFINITIONS: Record<string, CliCommandDefinition> = {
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
  { name: "--fields", value: "columns", description: "Exact JSONL field names, comma-separated in input order (default input)" },
  { name: "--pii-model", value: "directory", description: "Mask sensitive text with patterns and a local Piiranha v1 model" },
  { name: "--patterns-only", description: "Mask using patterns alone (limited coverage)" },
];
const BATCH_OPTION = { name: "--batch-size", value: "count", description: "Inputs per inference call, 1 to 256" };
const OUTPUT_OPTION = { required: true, name: "--output", value: "path", description: "New file path (required, never overwritten)" };

export const COMMAND_GROUPS: Record<string, CliCommandGroup> = {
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
    description: "Inspect, predict, quantize, verify, prefetch, or serve local models.",
    defaultSubcommand: "list",
    subcommands: {
      quantize: {
        usage: "tt models quantize <directory> --output <new-directory> [options]",
        description: "Export a full decision run or foundation checkpoint as INT8 ONNX, or a local LoRA or Transformers model as text GGUF (requires TT_LLAMA_CPP).",
        options: [
          { required: true, name: "--output", value: "directory", description: "New portable model directory (required)" },
          { name: "--format", value: "format", description: "onnx-int8 for decisions and foundation. GGUF defaults to q4_k_m, also q5_k_m or q8_0" },
          { name: "--check-holdout", description: "Compare exported decisions with the saved candidate on the frozen holdout" },
          { name: "--base", value: "directory", description: "Original local LoRA base snapshot (defaults to the pinned cached revision)" },
          { name: "--tokenizer", value: "file", description: "Training tokenizer.json for a TT foundation checkpoint" },
        ], minPositionals: 1, maxPositionals: 1,
      },
      reply: {
        usage: "tt models reply <directory> --prompt <text> [--max-tokens count]",
        description: "Run a local TT Muse INT4 prompt with packed weights on BF16-capable NVIDIA GPUs (Linux, Triton).",
        options: [
          { required: true, name: "--prompt", value: "text", description: "User message" },
          { name: "--max-tokens", value: "count", description: "Output limit from 1 to 4096 (default 128)" },
        ], minPositionals: 1, maxPositionals: 1,
      },
      predict: {
        usage: "tt models predict <decision-run-or-bundle> --input <data.jsonl> [options]",
        description: "Predict typed decisions from a decision run or its quantized ONNX directory. Redaction is opt-in.",
        options: [
          { required: true, name: "--input", value: "path", description: "Local JSONL file (required)" },
          ...TEXT_OPTIONS, BATCH_OPTION,
          { name: "--min-confidence", value: "probability", description: "Abstain below this probability by returning a null decision" },
          { name: "--fallback", value: "label", description: "Optional existing label for low confidence. Omit to abstain with null" },
        ], minPositionals: 1, maxPositionals: 1,
      },
      list: { usage: "tt models list [--config path]", description: "List local models.", options: [CONFIG_OPTION], maxPositionals: 0 },
      get: { usage: "tt models get <model-id> [--config path]", description: "Get a local model.", options: [CONFIG_OPTION], minPositionals: 1, maxPositionals: 1, missingPositionalsMessage: "models get requires <model-id>" },
      verify: {
        usage: "tt models verify <model-id-or-artifact-path> [--config path]",
        description: "Verify a stored model, training artifact or exported bundle directory.",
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
        aliasFor: "serve",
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
          { required: true, name: "--spec", value: "path", description: "Decision template with task, labels and training settings" },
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
          { required: true, name: "--output", value: "directory", description: "New output directory inside the workspace (parent must exist)" },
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

export function parseCommandArguments(tokens: string[], definition: CliCommandDefinition): string[] {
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

export function readOption(argv: string[], name: string): string | undefined {
  const index = argv.indexOf(name);
  if (index !== -1) return argv[index + 1];
  const inline = argv.find((value) => value.startsWith(`${name}=`));
  return inline?.slice(name.length + 1);
}
