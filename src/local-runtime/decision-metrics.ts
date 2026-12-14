/** Hard-label metrics shared by the encoder and providers without probabilities. */
export function classificationMetrics(labels: string[], expected: string[], actual: string[]) {
  if (!expected.length || expected.length !== actual.length) throw new Error("Expected paired, nonempty predictions.");
  const per_label = Object.fromEntries(labels.map(label => {
    let support = 0, predicted = 0, correct = 0;
    expected.forEach((value, i) => {
      if (value === label) support++;
      if (actual[i] === label) predicted++;
      if (value === label && actual[i] === label) correct++;
    });
    return [label, {
      support, predicted, correct,
      recall: support ? correct / support : 0,
      precision: predicted ? correct / predicted : 0,
      f1: support + predicted ? 2 * correct / (support + predicted) : 0,
    }];
  }));
  const entries = Object.values(per_label);
  return {
    accuracy: entries.reduce((sum, row) => sum + row.correct, 0) / expected.length,
    macro_f1: entries.reduce((sum, row) => sum + row.f1, 0) / labels.length,
    per_label,
  };
}

export function latencyMetrics(times: number[], batchSize: number) {
  if (!times.length || times.some(time => !Number.isFinite(time) || time < 0)) throw new Error("Invalid timing data.");
  const sorted = [...times].sort((a, b) => a - b);
  const percentile = (q: number) => sorted[Math.ceil(sorted.length * q) - 1]!;
  const elapsed = times.reduce((sum, time) => sum + time, 0);
  return {
    batch_size: batchSize,
    timing: batchSize === 1 ? "single_request" : "amortized_per_row",
    p50_ms: percentile(0.50),
    p95_ms: percentile(0.95),
    rows_per_second: elapsed > 0 ? times.length * 1000 / elapsed : null,
  };
}
