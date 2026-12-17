import type { EvalExampleResult, EvalReport, RunReport } from "./contracts.js";
import { tokenF1 } from "./evaluation.js";

interface SubsetSide {
  baseline_avg_score: number | null;
  candidate_avg_score: number | null;
  candidate_avg_token_f1: number | null;
}

interface RunSummary {
  run_id: string;
  started_at: string;
  base_model: string;
  training_example_count: number | null;
  eval_examples_used: number;
  baseline_avg_score: number;
  candidate_avg_score: number;
  candidate_avg_token_f1: number | null;
  avg_score_delta: number;
}

export interface RunComparison {
  run_a: RunSummary;
  run_b: RunSummary;
  shared: {
    examples: number;
    run_a: SubsetSide;
    run_b: SubsetSide;
    candidate_avg_score_delta: number | null;
    candidate_avg_token_f1_delta: number | null;
  };
  b_only: SubsetSide & { examples: number };
  notes: string[];
}

// Older reports have no persistent row ID. A repeated prompt is ambiguous,
// even if its final occurrence happens to have the expected reference.
function byPrompt(report: EvalReport) {
  const rows = new Map<string, EvalExampleResult | null>();
  for (const row of report.results) rows.set(row.prompt, rows.has(row.prompt) ? null : row);
  return rows;
}

function compatibleScoring(a: EvalReport, b: EvalReport): boolean {
  if (a.inference_provider === "none" || b.inference_provider === "none"
    || a.scoring_method === "heuristic" || a.scoring_method !== b.scoring_method
    || (a.scoring_mode ?? a.scoring_method) !== (b.scoring_mode ?? b.scoring_method)) return false;
  if (a.scoring_method !== "json_fields") return true;
  const left = a.json_field_metrics?.fields;
  const right = b.json_field_metrics?.fields;
  return !!left && !!right && JSON.stringify([...left].sort()) === JSON.stringify([...right].sort());
}

function avg(values: number[]): number | null {
  return values.length > 0 ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
}

function summarizeRun(report: RunReport): RunSummary {
  return {
    run_id: report.run_id,
    started_at: report.run_metadata.started_at,
    base_model: report.base_model,
    training_example_count: report.run_metadata.training_example_count,
    eval_examples_used: report.run_metadata.eval_examples_used,
    baseline_avg_score: report.baseline.avg_score,
    candidate_avg_score: report.candidate.avg_score,
    candidate_avg_token_f1: report.candidate.avg_token_f1 ?? null,
    avg_score_delta: report.comparison.avg_score_delta,
  };
}

function subsetSide(rows: EvalExampleResult[], baseline: ReturnType<typeof byPrompt>): SubsetSide {
  const matched = rows.flatMap(row => {
    const before = baseline.get(row.prompt);
    return before && before.expected === row.expected ? [before.score] : [];
  });
  return {
    baseline_avg_score: matched.length === rows.length ? avg(matched) : null,
    candidate_avg_score: avg(rows.map(row => row.score)),
    candidate_avg_token_f1: avg(rows.map(row => tokenF1(row.expected, row.actual))),
  };
}

/** Pair only unambiguous rows with identical inputs, references and scoring rules. */
export function compareRuns(a: RunReport, b: RunReport): RunComparison {
  const aCandidate = byPrompt(a.candidate);
  const bCandidate = byPrompt(b.candidate);
  const bBaseline = byPrompt(b.baseline);
  const comparable = compatibleScoring(a.candidate, b.candidate);
  const pairsA: EvalExampleResult[] = [];
  const pairsB: EvalExampleResult[] = [];
  const bOnly: EvalExampleResult[] = [];
  let aOnly = 0;
  let duplicates = 0;
  let changed = 0;
  for (const prompt of new Set([...aCandidate.keys(), ...bCandidate.keys()])) {
    const left = aCandidate.get(prompt);
    const right = bCandidate.get(prompt);
    if (left === null || right === null) duplicates++;
    else if (!right) aOnly++;
    else if (!left) bOnly.push(right);
    else if (left.expected !== right.expected) changed++;
    else if (comparable) {
      pairsA.push(left);
      pairsB.push(right);
    }
  }

  const notes: string[] = [];
  if (!comparable) notes.push("Incompatible scoring rules or dry-run results. No shared scores were computed.");
  if (duplicates) notes.push(`Excluded ${duplicates} duplicate prompt(s) with ambiguous matches.`);
  if (changed) notes.push(`Excluded ${changed} prompt(s) with changed reference answers.`);
  if (aOnly || bOnly.length) notes.push(`${aOnly} example(s) in run_a only and ${bOnly.length} in run_b only.`);
  if (notes.length) notes.unshift("Headline scores are not directly comparable. Use the shared subset if available.");
  const sharedA = subsetSide(pairsA, byPrompt(a.baseline));
  const sharedB = subsetSide(pairsB, bBaseline);
  return {
    run_a: summarizeRun(a),
    run_b: summarizeRun(b),
    shared: {
      examples: pairsA.length,
      run_a: sharedA,
      run_b: sharedB,
      candidate_avg_score_delta:
        sharedA.candidate_avg_score !== null && sharedB.candidate_avg_score !== null
          ? sharedB.candidate_avg_score - sharedA.candidate_avg_score
          : null,
      candidate_avg_token_f1_delta:
        sharedA.candidate_avg_token_f1 !== null && sharedB.candidate_avg_token_f1 !== null
          ? sharedB.candidate_avg_token_f1 - sharedA.candidate_avg_token_f1
          : null,
    },
    b_only: { examples: bOnly.length, ...subsetSide(bOnly, bBaseline) },
    notes,
  };
}
