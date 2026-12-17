import { relative } from "node:path";
import { DatasetNotDownloadedError, huggingFaceDataset } from "./dataset-prefetch.js";
import { validateBehaviorSpec } from "./local-project.js";
import { validateLocalFineTuneInput } from "./orchestrator.js";
import { loadProject } from "./project-workflow.js";

/** Project readiness, including cached data when available. Never starts a download. */
export async function validateProject(path: string, configPath: string | undefined, cwd: string, warn: (message: string) => void) {
  const { input, spec, config, legacyConfigPath } = await loadProject(path, { config: configPath, warn });
  const identity = { ok: true, spec, scope: "project", input_path: path };
  if (input.kind === "request") throw new Error("Expected a behavior spec.");
  if (input.kind !== "spec") {
    return {
      ...identity, engine: spec.engine, pipeline: "tt pipeline run --spec",
      ...(input.kind === "decision-spec" ? { base_model: input.spec.base_model, warnings: validateBehaviorSpec(input).warnings } : {}),
    };
  }
  const common = {
    ...identity, config_path: legacyConfigPath ?? null, behavior_spec_id: input.request.behavior_spec_id,
    base_model: input.request.spec_snapshot.base_model, artifact_root: config.artifactRoot,
    store_root: config.storeRoot, dry_run: config.dryRun,
  };
  try {
    const { request } = await validateLocalFineTuneInput({ request: input.request, config });
    return {
      ...common, dataset_format: request.dataset_prebuilt?.format ?? null,
      ...(request.dataset_source ? { dataset_status: "cached", dataset_source: request.dataset_source } : {}),
    };
  } catch (error) {
    const dataset = huggingFaceDataset(input.request);
    if (!(error instanceof DatasetNotDownloadedError) || !dataset) throw error;
    return {
      ...common, dataset_format: dataset.format, dataset_status: "not_downloaded",
      dataset_huggingface: dataset.huggingface, next_step: `tt datasets prefetch ${relative(cwd, path) || path}`,
    };
  }
}
