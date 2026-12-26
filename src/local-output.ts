import {
  formatDate,
  formatStatus,
  printDetail,
  printError,
  printJson,
  printSuccess,
  printTable,
  printWarning,
  shortId,
  truncate,
} from "./output.js";

export interface LocalOutputPayload {
  args: string[];
  exitCode: number;
  signal: NodeJS.Signals | null;
  stdout: string;
  stderr: string;
  hasJson: boolean;
  json: unknown;
  streamingStdout: boolean;
  errorMessage?: string;
}

export interface RenderLocalOutputOptions {
  jsonMode?: boolean;
  stdout?: NodeJS.WritableStream;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function text(value: unknown): string | undefined {
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") {
    return String(value);
  }
  return undefined;
}

function number(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value)
    ? value
    : undefined;
}

function record(value: unknown): Record<string, unknown> | undefined {
  return isRecord(value) ? value : undefined;
}

function rows(value: unknown): Record<string, unknown>[] {
  return Array.isArray(value) ? value.filter(isRecord) : [];
}

function displayId(value: unknown): string {
  const id = text(value);
  if (!id) return "—";
  if (id.startsWith("local-")) return `local-${shortId(id.slice("local-".length))}`;
  return shortId(id);
}

function displayNumber(value: unknown, digits = 4): string | undefined {
  const parsed = number(value);
  if (parsed === undefined) return undefined;
  return parsed.toFixed(digits).replace(/\.?0+$/, "");
}

function displayBytes(value: unknown): string | undefined {
  const bytes = number(value);
  if (bytes === undefined || bytes < 0) return undefined;
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let amount = bytes;
  let unit = 0;
  while (amount >= 1024 && unit < units.length - 1) {
    amount /= 1024;
    unit += 1;
  }
  const precision = amount >= 10 || unit === 0 ? 0 : 1;
  return `${amount.toFixed(precision)} ${units[unit]}`;
}

function displayCommand(value: unknown): string | undefined {
  if (!Array.isArray(value) || !value.every((part) => typeof part === "string")) {
    return undefined;
  }
  return value.map((part) =>
    /[\s"'\\]/.test(part) ? JSON.stringify(part) : part
  ).join(" ");
}

function status(value: unknown): string {
  const parsed = text(value) ?? "unknown";
  return formatStatus(parsed);
}

function gateFrom(value: unknown): Record<string, unknown> | undefined {
  return record(record(value)?.general_regression);
}

function renderGate(value: unknown): void {
  const task = record(record(value)?.task_quality);
  if (task?.passed === true) printSuccess("Task quality gate passed");
  else if (task) {
    printWarning("The local run completed, but the task quality gate failed; activation is blocked.");
    for (const failure of Array.isArray(task.failures) ? task.failures : []) {
      if (typeof failure === "string") printWarning(failure);
    }
  }
  const gate = gateFrom(value);
  if (!gate) {
    printWarning(
      "General regression was not run; this model cannot be activated yet.",
    );
    return;
  }
  if (gate.passed === true) {
    printSuccess("General regression gate passed");
    return;
  }

  printWarning(
    "The local run completed, but the general regression gate failed.",
  );
  const failures = Array.isArray(gate.failures)
    ? gate.failures.filter((failure): failure is string =>
      typeof failure === "string"
    )
    : [];
  for (const failure of failures) printWarning(failure);
}

function renderDoctor(value: Record<string, unknown>): void {
  const checks = rows(value.checks);
  printTable(
    ["Check", "Status", "Details"],
    checks.map((check) => [
      text(check.name) ?? "unknown",
      check.ok === true ? formatStatus("completed") : formatStatus("failed"),
      truncate(text(check.message) ?? text(check.detail) ?? "—", 100),
    ]),
  );
  if (value.ok === true) {
    printSuccess("Local environment is ready");
  } else {
    printError("Local environment needs attention");
  }
  if (value.config_path) {
    printDetail([["Config", text(value.config_path)]]);
  }
}

function renderInit(value: Record<string, unknown>): void {
  printSuccess("Created local Tuned Tensor project");
  printDetail([
    ["Path", text(value.path)],
    ["Name", text(value.name)],
    ["ID", text(value.id)],
    ["Engine", text(value.engine)],
    ["Base model", text(value.base_model)],
    ["Config", text(value.config_path)],
  ]);
}

function renderValidate(value: Record<string, unknown>): void {
  if (value.engine === "compression") {
    printSuccess("Compression spec is valid");
    printDetail([
      ["Input", text(value.input_path)],
      ["Base model", text(value.base_model)],
      ["Quantization", text(value.quantization)],
      ["Distillation", text(value.distillation)],
      ["Questions", String(value.questions)],
    ]);
    return;
  }
  printSuccess("Local behavior spec is valid");
  printDetail([
    ["Input", text(value.input_path)],
    ["Engine", text(value.engine)],
    ["Config", text(value.config_path)],
    ["Spec", text(value.behavior_spec_id)],
    ["Base model", text(value.base_model)],
    ["Dataset", text(value.dataset_format)],
    ["Hugging Face", huggingFaceDatasetLabel(value)],
    ["Artifacts", text(value.artifact_root)],
    ["Store", text(value.store_root)],
    ["Dry run", text(value.dry_run)],
  ]);
  if (value.dataset_status === "not_downloaded") {
    printWarning(`Dataset files are not downloaded yet; dataset contents were not checked. Run \`${text(value.next_step) ?? "tt datasets prefetch"}\`.`);
  }
}

function huggingFaceDatasetLabel(value: Record<string, unknown>): string | undefined {
  const source = record(value.dataset_source) ?? record(value.dataset_huggingface);
  const repo = text(source?.repo);
  if (!repo) return undefined;
  const revision = text(source?.revision) ?? "main";
  const status = value.dataset_status === "not_downloaded" ? "not downloaded" : "cached";
  return `${repo}@${revision} (${status}${source?.pinned === false || !text(source?.revision) ? ", unpinned" : ""})`;
}

function renderRun(value: Record<string, unknown>): void {
  const runStatus = text(value.status) ?? "unknown";
  if (runStatus === "completed") {
    printSuccess("Local run completed");
  } else {
    printWarning(`Local run finished with status ${runStatus}`);
  }
  const comparison = record(value.comparison);
  printDetail([
    ["Run", text(value.run_id)],
    ["Status", status(runStatus)],
    ["Model", text(value.model_id) ?? text(value.fine_tuned_model_id)],
    ["Report", text(value.report_path)],
    ["Artifacts", text(value.artifact_dir)],
    ["Score delta", displayNumber(comparison?.avg_score_delta)],
    ["Pass-rate delta", displayNumber(comparison?.pass_rate_delta)],
  ]);
  renderGate(value);
}

function renderRunsList(value: unknown): void {
  const runRows = rows(value);
  if (runRows.length === 0) {
    printWarning("No local runs found.");
    return;
  }
  printTable(
    ["Run", "Spec", "Status", "Stage", "Model", "Updated"],
    runRows.map((run) => [
      displayId(run.id),
      truncate(text(run.spec_name) ?? displayId(run.behavior_spec_id), 28),
      status(run.status),
      text(run.current_stage) ?? "—",
      displayId(run.model_id),
      formatDate(text(run.updated_at)),
    ]),
  );
}

function renderRunEvents(value: unknown): void {
  const eventRows = rows(value);
  if (eventRows.length === 0) {
    printWarning("No local run events found.");
    return;
  }
  printTable(
    ["Time", "Stage", "Status", "Message"],
    eventRows.map((event) => [
      formatDate(text(event.occurred_at)),
      text(event.stage) ?? "—",
      status(event.status),
      truncate(text(event.message) ?? "—", 80),
    ]),
  );
}

function formatSeconds(value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "running";
  const seconds = Math.round(value);
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const rest = seconds % 60;
  if (hours) return `${hours}h ${String(minutes).padStart(2, "0")}m`;
  if (minutes) return `${minutes}m ${String(rest).padStart(2, "0")}s`;
  return `${rest}s`;
}

function shortHash(value: unknown): string | undefined {
  const hash = text(value);
  return hash ? hash.slice(0, 12) : undefined;
}

function renderRunAudit(value: Record<string, unknown>): void {
  const verdict = text(value.verdict);
  const chain = record(value.chain);
  const reportInfo = record(value.report);
  const findings = Array.isArray(value.findings) ? value.findings.map(String) : [];
  if (verdict === "verified") printSuccess("Run evidence verified: event log intact and report unchanged since completion");
  else if (verdict === "tampered") printError("Run evidence does not verify");
  else printWarning("Run evidence is incomplete");
  for (const finding of findings) console.log(`  - ${finding}`);
  printDetail([
    ["Run", text(value.run_id)],
    ["Status", status(value.status)],
    ["Event chain", `${text(chain?.status) ?? "—"} (${text(chain?.chained_events) ?? 0}/${text(chain?.events) ?? 0} chained, head ${shortHash(chain?.head_hash) ?? "—"})`],
    ["Report sha256", shortHash(reportInfo?.recorded_sha256) ?? "not recorded"],
  ]);
  const timeline = rows(value.timeline);
  if (timeline.length > 0) {
    console.log("");
    printTable(
      ["Started", "Stage", "Duration", "Status"],
      timeline.map((entry) => [
        formatDate(text(entry.started_at)),
        text(entry.stage) ?? "—",
        formatSeconds(entry.duration_seconds),
        status(entry.status),
      ]),
    );
  }
  const provenance = record(value.provenance);
  if (provenance) {
    const software = record(provenance.software);
    const execution = record(provenance.execution);
    const spec = record(provenance.spec);
    const baseModel = record(provenance.base_model);
    const data = record(provenance.data);
    const files = record(data?.file_sha256) ?? {};
    console.log("");
    printDetail([
      ["TT", `${text(software?.tt_version) ?? "—"} (node ${text(software?.node_version) ?? "—"}, ${text(software?.platform) ?? "—"}/${text(software?.arch) ?? "—"})`],
      ["Execution", `${text(execution?.target) ?? "—"}${text(execution?.instance_id) ? ` ${text(execution?.instance_id)}` : ""} via ${text(execution?.training_backend) ?? "—"}`],
      ["Spec", `${text(spec?.file_path) ?? text(spec?.behavior_spec_id) ?? "—"} (sha256 ${shortHash(spec?.file_sha256) ?? shortHash(spec?.snapshot_sha256) ?? "—"})`],
      ["Base model", `${text(baseModel?.id) ?? "—"}@${shortHash(baseModel?.revision) ?? "unpinned"}`],
      ...Object.entries(files).map(([split, hash]): [string, string | undefined] => [`Data ${split}`, `sha256 ${shortHash(hash)}`]),
      ["Training data", `sha256 ${shortHash(data?.compiled_training_sha256) ?? "—"} (${text(data?.training_examples) ?? "—"} examples)`],
      ["Evaluation", `${text(data?.eval_examples_used) ?? "—"}/${text(data?.eval_examples_total) ?? "—"} ${text(data?.eval_split) ?? ""} (seed ${text(data?.eval_sample_seed) ?? "—"})`],
    ]);
  }
}

function renderRunRecord(value: Record<string, unknown>): void {
  printDetail([
    ["Run", text(value.id) ?? text(value.run_id)],
    ["Spec", text(value.spec_name) ?? text(value.behavior_spec_id)],
    ["Status", status(value.status)],
    ["Stage", text(value.current_stage)],
    ["Model", text(value.model_id) ?? text(value.fine_tuned_model_id)],
    ["Base model", text(value.base_model)],
    ["Report", text(value.report_path)],
    ["Artifacts", text(value.artifact_dir)],
    ["Updated", formatDate(text(value.updated_at) ?? text(value.created_at))],
  ]);
}

function renderRunReport(value: Record<string, unknown>): void {
  const rl = record(value.reinforcement);
  const baseline = record(value.baseline);
  const candidate = record(value.candidate);
  const comparison = record(value.comparison);
  const metadata = record(value.run_metadata);
  printDetail([
    ["Run", text(value.run_id)],
    ["Status", status(value.status)],
    ["Base model", text(value.base_model)],
    ["Tuned model", text(value.fine_tuned_model_id)],
    ["Training examples", text(metadata?.training_example_count)],
    ["Evaluation examples", text(metadata?.eval_examples_used)],
    ["Baseline score", displayNumber(baseline?.avg_score)],
    ...(rl ? [
      ["Supervised score", displayNumber(record(rl.supervised)?.avg_score)],
      ["RL vs supervised", displayNumber(record(rl.supervised_to_rl)?.avg_score_delta)],
      ["Mean training reward", displayNumber(record(record(value.training)?.metrics)?.mean_reward)],
    ] as [string, string | undefined][] : []),
    [rl ? "RL score" : "Candidate score", displayNumber(candidate?.avg_score)],
    ["Score delta", displayNumber(comparison?.avg_score_delta)],
    ["Pass-rate delta", displayNumber(comparison?.pass_rate_delta)],
    ["Regressions", text(comparison?.regressions)],
    ["Improvements", text(comparison?.improvements)],
  ]);
  renderGate(value);
}

function renderRunComparison(value: Record<string, unknown>): void {
  const runA = record(value.run_a);
  const runB = record(value.run_b);
  const shared = record(value.shared);
  const sharedA = record(shared?.run_a);
  const sharedB = record(shared?.run_b);
  printTable(
    ["Run", "Candidate score", "Token F1", "Examples"],
    [
      [
        displayId(runA?.run_id),
        displayNumber(sharedA?.candidate_avg_score) ?? "—",
        displayNumber(sharedA?.candidate_avg_token_f1) ?? "—",
        text(shared?.examples) ?? "0",
      ],
      [
        displayId(runB?.run_id),
        displayNumber(sharedB?.candidate_avg_score) ?? "—",
        displayNumber(sharedB?.candidate_avg_token_f1) ?? "—",
        text(shared?.examples) ?? "0",
      ],
    ],
  );
  const notes = Array.isArray(value.notes)
    ? value.notes.filter((note): note is string => typeof note === "string")
    : [];
  for (const note of notes) printWarning(note);
}

function renderModelsList(value: unknown): void {
  const modelRows = rows(value);
  if (modelRows.length === 0) {
    printWarning("No local models found.");
    return;
  }
  printTable(
    ["Model", "Base model", "Run", "Provider", "Created"],
    modelRows.map((model) => [
      displayId(model.id),
      truncate(text(model.base_model) ?? "—", 32),
      displayId(model.run_id),
      text(model.provider) ?? "—",
      formatDate(text(model.created_at)),
    ]),
  );
}

function renderModelRecord(value: Record<string, unknown>): void {
  const model = record(value.model) ?? value;
  const artifact = record(value.artifact);
  const integrity = record(value.integrity);
  printDetail([
    ["Model", text(model.id) ?? text(value.active)],
    ["Base model", text(model.base_model)],
    ["Run", text(model.run_id)],
    ["Provider", text(model.provider)],
    ["Artifact", text(model.artifact_uri) ?? text(artifact?.path)],
    ["Manifest", text(value.manifest_path)],
    ["Verified files", text(integrity?.checked)],
    ["Created", formatDate(text(model.created_at))],
  ]);
}

function renderModelPrefetch(value: Record<string, unknown>): void {
  printSuccess(
    value.local_files_only === true
      ? "Verified the local base-model snapshot"
      : "Base model is ready locally",
  );
  printDetail([
    ["Base model", text(value.base_model)],
    ["Revision", text(value.snapshot_revision)],
    ["Snapshot", text(value.snapshot_path)],
    ["Files", text(value.file_count)],
    ["Size", displayBytes(value.size_bytes)],
    ["Cache", text(value.model_cache) ?? text(value.hf_home)],
    ["Manifest", text(value.manifest_path)],
    ...(value.lock_path ? [["Lock", text(value.lock_path)] as [string, string | undefined]] : []),
  ]);
}

function renderDatasetPrefetch(value: Record<string, unknown>): void {
  printSuccess(
    value.local_files_only === true
      ? "Verified the cached Hugging Face dataset"
      : "Dataset is ready locally",
  );
  const files = record(value.files) ?? {};
  printDetail([
    ["Dataset", text(value.repo)],
    ["Revision", `${text(value.revision) ?? "—"}${value.pinned === false ? " (unpinned: set dataset_prebuilt.huggingface.revision to pin it)" : ""}`],
    ...Object.entries(files).map(([split, file]): [string, string | undefined] => {
      const entry = record(file);
      return [split[0]!.toUpperCase() + split.slice(1), `${text(entry?.path) ?? "—"} (${displayBytes(entry?.size_bytes) ?? "—"}, sha256 ${String(text(entry?.sha256) ?? "").slice(0, 12)})`];
    }),
    ["Snapshot", text(value.snapshot_path)],
    ["Cache", text(value.hub_cache)],
    ["Manifest", text(value.manifest_path)],
    ...(value.lock_path ? [["Lock", text(value.lock_path)] as [string, string | undefined]] : []),
  ]);
}

function renderActiveModel(value: Record<string, unknown>): void {
  const active = text(value.active) ?? "base";
  const pointer = record(value.pointer);
  if (pointer?.action === "activate") {
    printSuccess(`Activated local model ${active}`);
  } else if (pointer?.action === "rollback") {
    printSuccess(`Rolled back to ${active}`);
  }
  printDetail([
    ["Active", active],
    ["Run", text(pointer?.run_id)],
    ["Previous", text(pointer?.previous_model_id) ?? "base"],
    ["Changed", formatDate(text(pointer?.activated_at))],
    ["Manifest", text(value.manifest_path)],
  ]);
}

function renderServePlan(value: Record<string, unknown>): void {
  printSuccess("Local serving plan is valid");
  printDetail([
    ["Model", text(value.model_id) ?? text(value.base_model)],
    ["URL", text(value.url)],
    ["Artifact", text(value.artifact_path)],
    ["Manifest", text(value.manifest_path)],
    ["Command", displayCommand(value.command)],
  ]);
}

function renderHardware(value: Record<string, unknown>): void {
  const capabilities = record(value.capabilities);
  const gpu = record(capabilities?.gpu) ?? record(record(value.inventory)?.gpus);
  const inventory = record(value.inventory);
  const python = record(inventory?.python);
  printSuccess(text(value.summary) ?? "Host inventory collected");
  printDetail([
    ["GPU", text(gpu?.name) ?? "none"],
    ["GPU memory", displayBytes(gpu?.memory_total_bytes)],
    ["CUDA", text(capabilities?.cuda_available) ?? "unknown"],
    ["Node", text(record(inventory?.node)?.version)],
    ["uv", text(record(inventory?.uv)?.version) ?? text(record(inventory?.uv)?.message)],
    ["Torch", text(python?.torch)],
    ["Probe", value.quick === true ? "quick" : "full"],
  ]);
  const adapters = rows(capabilities?.adapters);
  const foundation = record(capabilities?.foundation);
  const foundationRow = foundation
    ? [[
      `foundation (depth ${text(foundation.default_depth) ?? "2"}; max ${text(foundation.suggested_max_depth) ?? "—"})`,
      text(record(foundation.train)?.status) ?? "—",
      text(record(foundation.finetune)?.status) ?? "—",
      text(record(foundation.inference)?.status) ?? "—",
    ]]
    : [];
  printTable(
    ["Target", "Train", "Fine-tune", "Inference"],
    [
      ...adapters.map((adapter) => [
        text(adapter.id) ?? "unknown",
        text(record(adapter.train)?.status) ?? "—",
        text(record(adapter.finetune)?.status) ?? "—",
        text(record(adapter.inference)?.status) ?? "—",
      ]),
      ...foundationRow,
    ],
  );
  if (foundation) {
    printDetail([
      ["Foundation serve", text(record(foundation.serve)?.reason) ?? "unknown"],
    ]);
  }
  const notes = Array.isArray(capabilities?.notes)
    ? capabilities.notes.filter((note): note is string => typeof note === "string")
    : [];
  for (const note of notes) printWarning(note);
}

function renderKnownJson(args: string[], value: unknown): boolean {
  const command = args[0];
  const subcommand = args[1];
  if (command === "doctor" && isRecord(value)) {
    renderDoctor(value);
    return true;
  }
  if (command === "hardware" && isRecord(value)) {
    renderHardware(value);
    return true;
  }
  if (command === "init" && isRecord(value)) {
    renderInit(value);
    return true;
  }
  if (command === "validate" && isRecord(value)) {
    renderValidate(value);
    return true;
  }
  if (command === "run" && isRecord(value)) {
    renderRun(value);
    return true;
  }
  if (command === "runs") {
    if ((subcommand === undefined || subcommand === "list") && Array.isArray(value)) {
      renderRunsList(value);
      return true;
    }
    if (subcommand === "events" && Array.isArray(value)) {
      renderRunEvents(value);
      return true;
    }
    if (subcommand === "audit" && isRecord(value)) {
      renderRunAudit(value);
      return true;
    }
    if (subcommand === "get" && isRecord(value)) {
      renderRunRecord(value);
      return true;
    }
    if (subcommand === "report" && isRecord(value)) {
      renderRunReport(value);
      return true;
    }
    if (subcommand === "compare" && isRecord(value)) {
      renderRunComparison(value);
      return true;
    }
  }
  if (command === "models") {
    if ((subcommand === undefined || subcommand === "list") && Array.isArray(value)) {
      renderModelsList(value);
      return true;
    }
    if ((subcommand === "get" || subcommand === "verify") && isRecord(value)) {
      if (subcommand === "verify") printSuccess("Local model artifact is valid");
      renderModelRecord(value);
      return true;
    }
    if (
      (subcommand === "prefetch" || subcommand === "verify-base")
      && isRecord(value)
    ) {
      renderModelPrefetch(value);
      return true;
    }
    if (
      ["active", "activate", "rollback"].includes(subcommand ?? "")
      && isRecord(value)
    ) {
      renderActiveModel(value);
      return true;
    }
    if (subcommand === "serve" && isRecord(value)) {
      renderServePlan(value);
      return true;
    }
  }
  if (command === "datasets" && isRecord(value)) {
    if (subcommand === "prepare" || subcommand === "redact") return false;
    if (subcommand === "inspect") {
      printSuccess("Validated local chat JSONL structure");
      printDetail([["File", text(value.file)], ["Rows", text(value.rows)], ["Size", displayBytes(value.size_bytes)], ["SHA-256", text(value.sha256)]]);
      printJson({ fields: value.fields, sample: value.sample, note: value.note });
    } else if (subcommand === "split") {
      const options = record(value.options) ?? value;
      const counts = record(value.counts) ?? {};
      printSuccess(value.dataset_prebuilt ? "Dataset splits saved" : "Dataset split preview — no files written");
      printDetail([
        ["Source", text(value.source)], ["Output", text(options.output)], ["Rows", text(value.rows)],
        ["Training", text(counts.training)], ["Validation", text(counts.validation)], ["Test", text(counts.test)],
        ["Method", text(options.method)], ["Seed", text(options.seed)],
      ]);
      printJson(value.dataset_prebuilt ? { dataset_prebuilt: value.dataset_prebuilt, note: value.note } : { group_by: value.group_by, stratify_by: value.stratify_by, note: value.note });
    } else renderDatasetPrefetch(value);
    return true;
  }
  if (command === "serve" && isRecord(value)) {
    renderServePlan(value);
    return true;
  }
  return false;
}

function lastNonEmptyLine(value: string): string | undefined {
  return value
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .at(-1);
}

export function adaptLocalCliText(value: string): string {
  return value
    .replace(
      /(?<![.@/\w])tuned-tensor-local(?=$|[\s:`\]])/g,
      "tt",
    )
    .replace(/(?<![.@/\w])tt-local(?=$|[\s:`\]])/g, "tt");
}

export function localCliErrorEnvelope(
  payload: Pick<
    LocalOutputPayload,
    "exitCode" | "signal" | "stderr" | "stdout" | "errorMessage"
  >,
): Record<string, unknown> {
  const rawMessage = payload.errorMessage
    ?? (payload.stderr.trim() || undefined)
    ?? lastNonEmptyLine(payload.stdout)
    ?? `tt exited with code ${payload.exitCode}.`;
  return {
    error: {
      status: null,
      code: "LOCAL_CLI_ERROR",
      message: adaptLocalCliText(rawMessage),
      exit_code: payload.exitCode,
      signal: payload.signal,
    },
  };
}

export function localCliTextEnvelope(
  payload: Pick<LocalOutputPayload, "args" | "stdout">,
): Record<string, unknown> {
  const output = adaptLocalCliText(payload.stdout).trim();
  if (payload.args[0] === "info") {
    const lines = output.split(/\r?\n/);
    const heading = lines[0]?.match(/^([^:]+):\s*(.+)$/);
    const fields = Object.fromEntries(
      lines.slice(1).flatMap((line) => {
        const match = line.match(/^([^:]+):\s*(.*)$/);
        return match
          ? [[match[1]!.trim().toLowerCase().replaceAll(" ", "_"), match[2]!.trim()]]
          : [];
      }),
    );
    if (heading) {
      return {
        data: {
          name: heading[1],
          description: heading[2],
          ...fields,
        },
      };
    }
  }
  return { data: { output } };
}

export function renderLocalOutput(
  payload: LocalOutputPayload,
  options: RenderLocalOutputOptions = {},
): void {
  if (
    payload.streamingStdout
    && payload.exitCode === 0
    && !payload.errorMessage
  ) {
    return;
  }
  const output = options.stdout ?? process.stdout;

  if (options.jsonMode) {
    if (payload.hasJson) {
      output.write(payload.stdout);
      return;
    }
    if (payload.exitCode !== 0 || payload.errorMessage) {
      output.write(`${JSON.stringify(localCliErrorEnvelope(payload), null, 2)}\n`);
      return;
    }
    output.write(`${JSON.stringify(localCliTextEnvelope(payload), null, 2)}\n`);
    return;
  }

  if (payload.hasJson && renderKnownJson(payload.args, payload.json)) return;
  if (payload.hasJson) {
    printJson(payload.json);
    return;
  }
  if (payload.stdout) output.write(adaptLocalCliText(payload.stdout));
  if (payload.exitCode !== 0 && !payload.stderr && !payload.stdout) {
    printError(
      payload.errorMessage
        ? adaptLocalCliText(payload.errorMessage)
        : `tt exited with code ${payload.exitCode}.`,
    );
  }
}
