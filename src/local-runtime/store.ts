import { appendFile, chmod, copyFile, lstat, mkdir, readdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { dirname, join, resolve, sep } from "node:path";
import { randomUUID } from "node:crypto";
import { renameAtomicFile } from "./atomic-rename.js";
import { defaultStoreRoot } from "../paths.js";
import type { FineTuneRunRequest, RunReport, SpecSnapshot, TrainingReport } from "./contracts.js";
import { chainEvent, parseJsonlTolerant, readJsonlTail, sha256File, withAppendLock } from "./audit.js";

export type LocalRunStatus =
  | "queued"
  | "preparing"
  | "evaluating_baseline"
  | "training"
  | "evaluating_candidate"
  | "scoring"
  | "reporting"
  | "stage_completed"
  | "completed"
  | "failed"
  | "cancelled";

export interface LocalRunState {
  id: string;
  behavior_spec_id: string;
  user_id: string;
  run_number: number;
  status: LocalRunStatus;
  current_stage: string;
  status_message: string;
  artifact_dir: string;
  report_path?: string;
  model_id?: string;
  error?: string;
  base_model: string;
  spec_name: string;
  created_at: string;
  updated_at: string;
  started_at?: string;
  completed_at?: string;
}

export function isTerminalRunState(
  state: Pick<LocalRunState, "status" | "current_stage" | "completed_at">,
): boolean {
  return state.status === "stage_completed"
    || state.status === "completed"
    || state.status === "failed"
    || (state.status === "cancelled" && state.current_stage === "cancelled" && Boolean(state.completed_at));
}

export interface LocalRunEvent {
  id: string;
  run_id: string;
  stage: string;
  status: LocalRunStatus | "running" | "completed" | "failed";
  message: string;
  details?: Record<string, unknown>;
  occurred_at: string;
  /** Hash chain (see audit.ts); absent on events written by older TT versions. */
  seq?: number;
  prev_hash?: string | null;
  hash?: string;
}

export interface LocalModelRecord {
  id: string;
  run_id: string;
  behavior_spec_id: string;
  name: string;
  provider: TrainingReport["provider"];
  base_model: string;
  artifact_uri: string;
  artifact_dir: string;
  metrics: Record<string, unknown> | null;
  created_at: string;
}

export interface LocalSpecRecord {
  id: string;
  name: string;
  base_model: string;
  path: string;
  created_at: string;
  updated_at: string;
}

export interface LocalStore {
  root: string;
  paths: ReturnType<typeof localStorePaths>;
  ensure(): Promise<void>;
  importSpec(specId: string, spec: SpecSnapshot): Promise<LocalSpecRecord>;
  listSpecs(): Promise<LocalSpecRecord[]>;
  getSpec(id: string): Promise<LocalSpecRecord & { spec: SpecSnapshot }>;
  startRun(args: { request: FineTuneRunRequest; artifactDir: string }): Promise<LocalRunState>;
  syncRunRequest(request: FineTuneRunRequest, artifactDir?: string): Promise<LocalRunState>;
  updateRun(args: {
    runId: string;
    status: LocalRunStatus;
    stage: string;
    message: string;
    details?: Record<string, unknown>;
  }): Promise<LocalRunState>;
  completeRun(report: RunReport, artifactDir: string, reportPath: string): Promise<LocalRunState>;
  registerModel(args: {
    request: FineTuneRunRequest;
    training: TrainingReport;
    artifactDir: string;
    createdAt?: string;
  }): Promise<LocalModelRecord | null>;
  invalidateRunOutputs(runId: string, options: { report?: boolean; model?: boolean }): Promise<LocalRunState>;
  failRun(runId: string, error: string): Promise<LocalRunState>;
  cancelRun(runId: string): Promise<void>;
  finalizeCancellation(runId: string): Promise<LocalRunState>;
  isCancellationRequested(runId: string): Promise<boolean>;
  listRuns(): Promise<LocalRunState[]>;
  getRun(id: string): Promise<LocalRunState>;
  getRunEvents(id: string): Promise<LocalRunEvent[]>;
  /** Events plus the number of lines an interrupted write left unreadable. */
  getRunEventLog(id: string): Promise<{ events: LocalRunEvent[]; unreadable_lines: number }>;
  getRunReport(id: string): Promise<RunReport>;
  /** Existing report files for a run: the artifact copy and the store copy. */
  getRunReportPaths(id: string): Promise<string[]>;
  listModels(): Promise<LocalModelRecord[]>;
  getModel(id: string): Promise<LocalModelRecord>;
}

export function defaultLocalHome(): string {
  return defaultStoreRoot();
}

export function localStorePaths(root: string) {
  return {
    root,
    specsDir: join(root, "specs"),
    runsDir: join(root, "runs"),
    modelsDir: join(root, "models"),
    datasetsDir: join(root, "datasets"),
  };
}

async function exists(path: string): Promise<boolean> {
  try {
    await stat(path);
    return true;
  } catch {
    return false;
  }
}

async function ensurePrivateDirectory(path: string): Promise<void> {
  await mkdir(path, { recursive: true, mode: 0o700 });
  const metadata = await lstat(path);
  if (metadata.isSymbolicLink()) {
    throw new Error(`Refusing symbolic link in local store: ${path}`);
  }
  if (!metadata.isDirectory()) {
    throw new Error(`Expected local store directory: ${path}`);
  }
  await chmod(path, 0o700);
}

async function hardenPrivateTree(path: string): Promise<void> {
  const metadata = await lstat(path);
  if (metadata.isSymbolicLink()) {
    throw new Error(`Refusing symbolic link in local store: ${path}`);
  }
  if (metadata.isDirectory()) {
    await chmod(path, 0o700);
    for (const entry of await readdir(path)) {
      try {
        await hardenPrivateTree(join(path, entry));
      } catch (error) {
        // Active writers rename temporary state files and remove append locks.
        // A vanished child needs no permission repair; propagate other errors.
        if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
      }
    }
    return;
  }
  if (metadata.isFile()) {
    await chmod(path, 0o600);
    return;
  }
  throw new Error(`Refusing unsupported filesystem entry in local store: ${path}`);
}

/** Repair an existing store without creating one when it is absent. */
export async function hardenExistingLocalStore(root: string): Promise<boolean> {
  const resolvedRoot = resolve(root);
  let metadata;
  try {
    metadata = await lstat(resolvedRoot);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return false;
    throw error;
  }
  if (metadata.isSymbolicLink()) {
    throw new Error(`Refusing symbolic link in local store: ${resolvedRoot}`);
  }
  if (!metadata.isDirectory()) {
    throw new Error(`Expected local store directory: ${resolvedRoot}`);
  }
  await hardenPrivateTree(resolvedRoot);
  return true;
}

export async function writePrivateJsonAtomic(path: string, value: unknown): Promise<void> {
  await ensurePrivateDirectory(dirname(path));
  const tmp = `${path}.${process.pid}.${Date.now()}.${randomUUID()}.tmp`;
  await writeFile(tmp, `${JSON.stringify(value, null, 2)}\n`, {
    encoding: "utf8",
    mode: 0o600,
  });
  // Set permissions on our unique file before another writer can replace it.
  // chmod of the shared destination races with Windows atomic replacement.
  await chmod(tmp, 0o600);
  await renameAtomicFile(tmp, path);
}

async function readJson<T>(path: string): Promise<T> {
  return JSON.parse(await readFile(path, "utf8")) as T;
}

async function appendJsonl(path: string, value: unknown): Promise<void> {
  await ensurePrivateDirectory(dirname(path));
  await appendFile(path, `${JSON.stringify(value)}\n`, {
    encoding: "utf8",
    mode: 0o600,
  });
  await chmod(path, 0o600);
}

async function writePrivateText(path: string, value: string): Promise<void> {
  await ensurePrivateDirectory(dirname(path));
  await writeFile(path, value, { encoding: "utf8", mode: 0o600 });
  await chmod(path, 0o600);
}

async function readJsonl<T>(path: string): Promise<T[]> {
  if (!(await exists(path))) return [];
  return (await readFile(path, "utf8"))
    .split(/\r?\n/)
    .filter(Boolean)
    .map((line) => JSON.parse(line) as T);
}

async function copyIfExists(from: string, to: string): Promise<void> {
  if (!(await exists(from))) return;
  await ensurePrivateDirectory(dirname(to));
  await copyFile(from, to);
  await chmod(to, 0o600);
}

async function childDirectoryNames(path: string): Promise<string[]> {
  try {
    const entries = await readdir(path, { withFileTypes: true });
    return entries
      .filter((entry) => entry.isDirectory())
      .map((entry) => entry.name)
      .sort();
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return [];
    throw error;
  }
}

function compareIds(left: { id: string }, right: { id: string }): number {
  if (left.id === right.id) return 0;
  return left.id < right.id ? -1 : 1;
}

function compareUpdatedAt(
  left: Pick<LocalRunState, "id" | "updated_at">,
  right: Pick<LocalRunState, "id" | "updated_at">,
): number {
  if (left.updated_at !== right.updated_at) return left.updated_at > right.updated_at ? -1 : 1;
  return compareIds(left, right);
}

function compareCreatedAt(
  left: Pick<LocalModelRecord, "id" | "created_at">,
  right: Pick<LocalModelRecord, "id" | "created_at">,
): number {
  if (left.created_at !== right.created_at) return left.created_at > right.created_at ? -1 : 1;
  return compareIds(left, right);
}

function findByIdOrPrefix<T extends { id: string }>(records: T[], id: string): T | undefined {
  return records.find((record) => record.id === id) ?? records.find((record) => record.id.startsWith(id));
}

function isPathInside(root: string, candidate: string): boolean {
  const resolvedRoot = resolve(root);
  const resolvedCandidate = resolve(candidate);
  return resolvedCandidate === resolvedRoot
    || resolvedCandidate.startsWith(`${resolvedRoot}${sep}`);
}

export function createLocalStore(root = defaultLocalHome()): LocalStore {
  const resolvedRoot = resolve(root);
  const paths = localStorePaths(resolvedRoot);

  const runDir = (id: string) => join(paths.runsDir, id);
  const runStatePath = (id: string) => join(runDir(id), "state.json");
  const runEventsPath = (id: string) => join(runDir(id), "progress.jsonl");
  const runRequestPath = (id: string) => join(runDir(id), "request.json");
  const runReportPath = (id: string) => join(runDir(id), "run-report.json");
  const cancellationPath = (id: string) => join(runDir(id), "cancel.requested");
  const specDir = (id: string) => join(paths.specsDir, id);
  const specPath = (id: string) => join(specDir(id), "spec.json");
  const modelPath = (id: string) => join(paths.modelsDir, id, "model.json");

  let ensurePromise: Promise<void> | undefined;

  async function ensureOnce(): Promise<void> {
    await ensurePrivateDirectory(paths.root);
    await Promise.all([
      ensurePrivateDirectory(paths.specsDir),
      ensurePrivateDirectory(paths.runsDir),
      ensurePrivateDirectory(paths.modelsDir),
      ensurePrivateDirectory(paths.datasetsDir),
    ]);
    await hardenExistingLocalStore(paths.root);
  }

  async function ensure(): Promise<void> {
    ensurePromise ??= ensureOnce().catch((error: unknown) => {
      ensurePromise = undefined;
      throw error;
    });
    await ensurePromise;
  }

  async function writeRunState(state: LocalRunState): Promise<LocalRunState> {
    await writePrivateJsonAtomic(runStatePath(state.id), state);
    return state;
  }

  async function readSpecRecord(id: string): Promise<LocalSpecRecord | null> {
    const path = specPath(id);
    if (!(await exists(path))) return null;
    const [spec, fileStats, directoryStats] = await Promise.all([
      readJson<SpecSnapshot>(path),
      stat(path),
      stat(specDir(id)),
    ]);
    const createdAt = directoryStats.birthtimeMs > 0 ? directoryStats.birthtime : directoryStats.ctime;
    return {
      id,
      name: spec.name,
      base_model: spec.base_model,
      path,
      created_at: createdAt.toISOString(),
      updated_at: fileStats.mtime.toISOString(),
    };
  }

  async function listSpecRecords(): Promise<LocalSpecRecord[]> {
    await ensure();
    const records: LocalSpecRecord[] = [];
    for (const id of await childDirectoryNames(paths.specsDir)) {
      const record = await readSpecRecord(id);
      if (record) records.push(record);
    }
    return records.sort(compareUpdatedAt);
  }

  async function listRunRecords(): Promise<LocalRunState[]> {
    if (!await hardenExistingLocalStore(resolvedRoot)) return [];
    const records: LocalRunState[] = [];
    for (const id of await childDirectoryNames(paths.runsDir)) {
      const path = runStatePath(id);
      if (await exists(path)) records.push(await readJson<LocalRunState>(path));
    }
    return records.sort(compareUpdatedAt);
  }

  async function listModelRecords(): Promise<LocalModelRecord[]> {
    if (!await hardenExistingLocalStore(resolvedRoot)) return [];
    const records: LocalModelRecord[] = [];
    for (const id of await childDirectoryNames(paths.modelsDir)) {
      const path = modelPath(id);
      if (await exists(path)) records.push(await readJson<LocalModelRecord>(path));
    }
    return records.sort(compareCreatedAt);
  }

  async function importSpecRecord(specId: string, spec: SpecSnapshot): Promise<LocalSpecRecord> {
    await ensure();
    await ensurePrivateDirectory(specDir(specId));
    await writePrivateJsonAtomic(specPath(specId), spec);
    const record = await readSpecRecord(specId);
    if (!record) throw new Error(`Failed to persist spec: ${specId}`);
    return record;
  }

  async function readRunEventLog(id: string): Promise<{ events: LocalRunEvent[]; unreadable_lines: number }> {
    const state = await getRun(id);
    const path = runEventsPath(state.id);
    if (!await exists(path)) return { events: [], unreadable_lines: 0 };
    const parsed = parseJsonlTolerant<LocalRunEvent>(await readFile(path, "utf8"));
    return { events: parsed.rows, unreadable_lines: parsed.unreadable };
  }

  async function appendRunEvent(
    state: LocalRunState,
    event: Omit<LocalRunEvent, "id" | "run_id" | "occurred_at" | "seq" | "prev_hash" | "hash">,
  ): Promise<void> {
    const path = runEventsPath(state.id);
    await ensurePrivateDirectory(dirname(path));
    // Serialize appends across processes so each event links to the last one.
    const row = await withAppendLock(`${path}.lock`, async () => {
      // Link to the newest chained event; an older TT process may append unchained ones.
      const { partial } = await readJsonlTail<LocalRunEvent>(path);
      const { last: previous } = await readJsonlTail<LocalRunEvent>(path, (row) => typeof row.hash === "string");
      // Terminate a line an interrupted write left open, so this event starts
      // on its own line; the torn fragment stays visible to `tt runs audit`.
      if (partial) await appendFile(path, "\n", { encoding: "utf8", mode: 0o600 });
      const chained = chainEvent({
        id: randomUUID(),
        run_id: state.id,
        occurred_at: new Date().toISOString(),
        ...event,
      }, previous as (LocalRunEvent & Record<string, unknown>) | undefined) as LocalRunEvent;
      await appendJsonl(path, chained);
      return chained;
    });
    await appendJsonl(join(state.artifact_dir, "progress.jsonl"), {
      at: row.occurred_at,
      stage: row.stage,
      status: row.status,
      message: row.message,
      ...(row.details ? { details: row.details } : {}),
    });
  }

  async function finalizeCancellationState(runId: string): Promise<LocalRunState> {
    const previous = await getRun(runId);
    if (previous.status === "cancelled" && previous.current_stage === "cancelled" && previous.completed_at) {
      return previous;
    }
    const now = new Date().toISOString();
    const cancelled: LocalRunState = {
      ...previous,
      status: "cancelled",
      current_stage: "cancelled",
      status_message: "Run cancelled.",
      error: undefined,
      completed_at: now,
      updated_at: now,
    };
    await writeRunState(cancelled);
    await appendRunEvent(cancelled, { stage: "cancelled", status: "cancelled", message: "Run cancelled." });
    return cancelled;
  }

  async function preserveCancellationRequestState(runId: string): Promise<LocalRunState> {
    const previous = await getRun(runId);
    if (isTerminalRunState(previous)) return previous;
    await Promise.all([
      rm(join(paths.modelsDir, `local-${previous.id}`), { recursive: true, force: true }),
      rm(runReportPath(previous.id), { force: true }),
    ]);
    if (previous.status === "cancelled" && previous.current_stage === "cancel_requested") return previous;
    const requested: LocalRunState = {
      ...previous,
      status: "cancelled",
      current_stage: "cancel_requested",
      status_message: "Cancellation requested; waiting for the active worker to stop.",
      error: undefined,
      completed_at: undefined,
      updated_at: new Date().toISOString(),
    };
    return writeRunState(requested);
  }

  async function resolveRunId(id: string): Promise<string> {
    await ensure();
    if (await exists(runStatePath(id))) return id;
    const record = findByIdOrPrefix(await listRunRecords(), id);
    if (!record) throw new Error(`Run not found: ${id}`);
    return record.id;
  }

  async function getRun(id: string): Promise<LocalRunState> {
    await ensure();
    return readJson<LocalRunState>(runStatePath(await resolveRunId(id)));
  }

  async function registerModelRecord(args: {
    request: FineTuneRunRequest;
    training: TrainingReport;
    artifactDir: string;
    createdAt?: string;
  }): Promise<LocalModelRecord | null> {
    if (!args.training.model_artifact_uri || args.training.metrics?.dry_run === true) return null;
    const previous = await getRun(args.request.run_id);
    const modelId = `local-${args.request.run_id}`;
    const existingModel = await exists(modelPath(modelId))
      ? await readJson<LocalModelRecord>(modelPath(modelId))
      : undefined;
    const now = new Date().toISOString();
    const model: LocalModelRecord = {
      id: modelId,
      run_id: args.request.run_id,
      behavior_spec_id: args.request.behavior_spec_id,
      name: `${args.request.spec_snapshot.base_model} (${args.request.run_id.slice(0, 8)})`,
      provider: args.training.provider,
      base_model: args.request.spec_snapshot.base_model,
      artifact_uri: args.training.model_artifact_uri,
      artifact_dir: args.artifactDir,
      metrics: args.training.metrics,
      created_at: existingModel?.created_at ?? args.createdAt ?? now,
    };
    await writePrivateJsonAtomic(modelPath(model.id), model);
    const alreadyRegistered = previous.model_id === modelId;
    const state: LocalRunState = {
      ...previous,
      model_id: modelId,
      updated_at: now,
    };
    await writeRunState(state);
    if (!alreadyRegistered) {
      await appendRunEvent(state, {
        stage: "model_registered",
        status: "running",
        message: "Local model artifact registered.",
        details: { model_id: modelId, artifact_uri: model.artifact_uri },
      });
    }
    return model;
  }

  return {
    root: resolvedRoot,
    paths,
    ensure,

    importSpec: importSpecRecord,

    async listSpecs() {
      return listSpecRecords();
    },

    async getSpec(id) {
      const record = findByIdOrPrefix(await listSpecRecords(), id);
      if (!record) throw new Error(`Spec not found: ${id}`);
      return { ...record, spec: await readJson<SpecSnapshot>(record.path) };
    },

    async startRun({ request, artifactDir }) {
      await ensure();
      await importSpecRecord(request.behavior_spec_id, request.spec_snapshot);
      const now = new Date().toISOString();
      const state: LocalRunState = {
        id: request.run_id,
        behavior_spec_id: request.behavior_spec_id,
        user_id: request.user_id,
        run_number: request.run_number,
        status: "queued",
        current_stage: "queued",
        status_message: "Run queued.",
        artifact_dir: artifactDir,
        base_model: request.spec_snapshot.base_model,
        spec_name: request.spec_snapshot.name,
        created_at: now,
        updated_at: now,
        started_at: now,
      };
      await writePrivateJsonAtomic(runRequestPath(request.run_id), request);
      await writeRunState(state);
      await appendRunEvent(state, { stage: "queued", status: "queued", message: "Run queued." });
      return state;
    },

    async syncRunRequest(request, artifactDir) {
      const previous = await getRun(request.run_id);
      if (
        previous.behavior_spec_id !== request.behavior_spec_id
        || previous.user_id !== request.user_id
        || previous.run_number !== request.run_number
      ) {
        throw new Error(
          `Run ${request.run_id} cannot be reused with different user, behavior spec, or run number identity.`,
        );
      }
      await importSpecRecord(request.behavior_spec_id, request.spec_snapshot);
      await writePrivateJsonAtomic(runRequestPath(request.run_id), request);
      const state: LocalRunState = {
        ...previous,
        artifact_dir: artifactDir ?? previous.artifact_dir,
        base_model: request.spec_snapshot.base_model,
        spec_name: request.spec_snapshot.name,
        updated_at: new Date().toISOString(),
      };
      await writeRunState(state);
      return state;
    },

    async updateRun({ runId, status, stage, message, details }) {
      const previous = await getRun(runId);
      if (status !== "cancelled" && await exists(cancellationPath(previous.id))) {
        return preserveCancellationRequestState(previous.id);
      }
      const active = status !== "stage_completed" && status !== "completed" && status !== "failed" && status !== "cancelled";
      const successful = status === "stage_completed" || status === "completed";
      const now = new Date().toISOString();
      const state: LocalRunState = {
        ...previous,
        status,
        current_stage: stage,
        status_message: message,
        ...(active
          ? { error: undefined, completed_at: undefined }
          : successful
            ? { error: undefined, completed_at: now }
            : {}),
        updated_at: now,
      };
      await writeRunState(state);
      if (status !== "cancelled" && await exists(cancellationPath(previous.id))) {
        return preserveCancellationRequestState(previous.id);
      }
      await appendRunEvent(state, {
        stage,
        status: successful ? "completed" : status === "failed" ? "failed" : "running",
        message,
        details,
      });
      return state;
    },

    async completeRun(report, artifactDir, reportPath) {
      await ensure();
      if (await exists(cancellationPath(report.run_id))) {
        return preserveCancellationRequestState(report.run_id);
      }
      const request = await readJson<FineTuneRunRequest>(runRequestPath(report.run_id));
      const completedAt = report.created_at ?? new Date().toISOString();
      if (!await exists(reportPath)) {
        throw new Error(`Run report not found: ${reportPath}`);
      }
      await copyIfExists(reportPath, runReportPath(report.run_id));
      if (await exists(cancellationPath(report.run_id))) {
        return preserveCancellationRequestState(report.run_id);
      }
      const model = await registerModelRecord({
        request,
        training: report.training,
        artifactDir,
        createdAt: completedAt,
      });
      if (!model) {
        await rm(join(paths.modelsDir, `local-${report.run_id}`), { recursive: true, force: true });
      }
      const previous = await getRun(report.run_id);
      const state: LocalRunState = {
        ...previous,
        status: "completed",
        current_stage: "completed",
        status_message: "Run completed successfully.",
        report_path: reportPath,
        model_id: model?.id,
        error: undefined,
        completed_at: completedAt,
        updated_at: completedAt,
      };
      if (await exists(cancellationPath(report.run_id))) {
        return preserveCancellationRequestState(report.run_id);
      }
      await writeRunState(state);
      if (await exists(cancellationPath(report.run_id))) {
        return preserveCancellationRequestState(report.run_id);
      }
      const manifestPath = join(artifactDir, "artifact-manifest.json");
      await appendRunEvent(state, {
        stage: "completed",
        status: "completed",
        message: "Run completed successfully.",
        details: {
          report_path: reportPath,
          // Pin the published evidence: `tt runs audit` re-hashes these files.
          report_sha256: await sha256File(runReportPath(report.run_id)),
          ...(await exists(manifestPath) ? { artifact_manifest_sha256: await sha256File(manifestPath) } : {}),
          ...(model ? { model_id: model.id } : {}),
        },
      });
      return state;
    },

    registerModel: registerModelRecord,

    async invalidateRunOutputs(runId, options) {
      const previous = await getRun(runId);
      if (options.report) await rm(runReportPath(previous.id), { force: true });
      if (options.model) {
        await rm(join(paths.modelsDir, `local-${previous.id}`), { recursive: true, force: true });
      }
      const state: LocalRunState = {
        ...previous,
        ...(options.report ? { report_path: undefined } : {}),
        ...(options.model ? { model_id: undefined } : {}),
        error: undefined,
        completed_at: undefined,
        updated_at: new Date().toISOString(),
      };
      return writeRunState(state);
    },

    async failRun(runId, error) {
      const previous = await getRun(runId);
      const now = new Date().toISOString();
      if (await exists(cancellationPath(previous.id))) {
        return preserveCancellationRequestState(previous.id);
      }
      const state: LocalRunState = {
        ...previous,
        status: "failed",
        current_stage: "failed",
        status_message: error,
        error,
        completed_at: now,
        updated_at: now,
      };
      await writeRunState(state);
      if (await exists(cancellationPath(previous.id))) {
        return preserveCancellationRequestState(previous.id);
      }
      await appendRunEvent(state, { stage: "failed", status: "failed", message: error });
      return state;
    },

    async cancelRun(runId) {
      const state = await getRun(runId);
      if (isTerminalRunState(state) || (state.status === "cancelled" && state.current_stage === "cancel_requested")) {
        return;
      }
      await writePrivateText(cancellationPath(state.id), `${new Date().toISOString()}\n`);
      const latest = await getRun(state.id);
      if (isTerminalRunState(latest)) {
        if (latest.status !== "cancelled") await rm(cancellationPath(state.id), { force: true });
        return;
      }
      const updated: LocalRunState = {
        ...latest,
        status: "cancelled",
        current_stage: "cancel_requested",
        status_message: "Cancellation requested; waiting for the active worker to stop.",
        error: undefined,
        completed_at: undefined,
        updated_at: new Date().toISOString(),
      };
      await writeRunState(updated);
      await appendRunEvent(updated, { stage: "cancel_requested", status: "cancelled", message: "Cancellation requested." });
    },

    async finalizeCancellation(runId) {
      return finalizeCancellationState(runId);
    },

    async isCancellationRequested(runId) {
      const state = await getRun(runId);
      return state.status === "cancelled" || await exists(cancellationPath(state.id));
    },

    async listRuns() {
      return listRunRecords();
    },

    getRun,

    async getRunEvents(id) {
      return (await readRunEventLog(id)).events;
    },

    getRunEventLog: readRunEventLog,

    async getRunReportPaths(id) {
      const state = await getRun(id);
      const candidates: string[] = [];
      // Same containment rule as getRunReport: only the store or the run's artifacts.
      if (state.report_path) {
        const reportPath = resolve(state.report_path);
        const allowedRoots = [resolvedRoot, ...(state.artifact_dir ? [resolve(state.artifact_dir)] : [])];
        if (allowedRoots.some((allowed) => isPathInside(allowed, reportPath))) candidates.push(reportPath);
      }
      candidates.push(runReportPath(state.id));
      const existing: string[] = [];
      for (const path of new Set(candidates)) {
        if ((await lstat(path).catch(() => null))?.isFile()) existing.push(path);
      }
      return existing;
    },

    async getRunReport(id) {
      const state = await getRun(id);
      const candidates: string[] = [];
      if (state.report_path) {
        const reportPath = resolve(state.report_path);
        const allowedRoots = [resolvedRoot];
        if (state.artifact_dir) allowedRoots.push(resolve(state.artifact_dir));
        if (allowedRoots.some((allowed) => isPathInside(allowed, reportPath))) {
          candidates.push(reportPath);
        }
      }
      candidates.push(runReportPath(state.id));

      for (const path of candidates) {
        if (await exists(path)) return readJson<RunReport>(path);
      }
      throw new Error(`Run has no report yet: ${id}`);
    },

    async listModels() {
      return listModelRecords();
    },

    async getModel(id) {
      const record = findByIdOrPrefix(await listModelRecords(), id);
      if (!record) throw new Error(`Model not found: ${id}`);
      return record;
    },
  };
}
