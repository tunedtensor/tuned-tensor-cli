import { readdir } from "node:fs/promises";
import { decisionLabels, type DecisionQuestion } from "./contracts.js";
import { predictionRows, type TextSource } from "./dataset-preparation.js";
import { canonicalLabel, validateDecisionPredictions, type Prediction } from "./decision-runner.js";

export interface PredictionRequest {
  readonly rows: readonly { readonly id: string; readonly input: string }[];
  readonly batchSize: number;
}

/** A trusted implementation owns its artifact format and how it runs inference. */
export interface DecisionBackend {
  readonly id: string;
  matches(files: ReadonlySet<string>): boolean;
  open(directory: string): Promise<{
    question: DecisionQuestion & { instructions: string };
    predict(request: PredictionRequest): Promise<Prediction[]>;
  }>;
}

/** Register at composition time. A project can supply model data, never executable code. */
export function createDecisionPredictor(backends: readonly DecisionBackend[]) {
  const registry = [...backends];
  const ids = registry.map(backend => backend.id);
  if (ids.some(id => !id.trim()) || new Set(ids).size !== ids.length) {
    throw new Error("Decision backend IDs must be unique and nonempty.");
  }

  return async function predictDecision(source: TextSource, directory: string, batchSize: number,
    threshold?: number, fallback?: string) {
    if (fallback !== undefined && threshold === undefined) throw new Error("--fallback requires --min-confidence.");
    const files = new Set(await readdir(directory));
    const matches = registry.filter(backend => backend.matches(files));
    if (!matches.length) throw new Error("Unrecognized decision model. Supply a decision run or a supported prediction bundle.");
    if (matches.length > 1) {
      throw new Error("Ambiguous decision model. Separate the artifacts for " + matches.map(b => b.id).join(", ") + ".");
    }
    // A corrupt artifact must fail its own checks, never fall through to a different backend.
    const model = await matches[0]!.open(directory);
    const labels = decisionLabels(model.question);
    const alternative = fallback === undefined ? null : canonicalLabel(labels, fallback);
    const rows = await predictionRows(source);
    const predictions = await model.predict({ rows: rows.map(({ id, input }) => ({ id, input })), batchSize });
    const ordered = validateDecisionPredictions(predictions, rows.map(row => row.id), labels);
    return ordered.map(({ id, prediction, confidence, probabilities }) => ({
      id, prediction, confidence, probabilities,
      ...(threshold === undefined ? {} : { decision: confidence < threshold ? alternative : prediction }),
    }));
  };
}
