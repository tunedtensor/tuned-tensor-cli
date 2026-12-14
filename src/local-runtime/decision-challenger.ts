import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { z } from "zod";
import { loadDecisionRun } from "./decision-inference.js";
import { classificationMetrics, latencyMetrics } from "./decision-metrics.js";

const prediction = z.object({
  id: z.string(), input_sha256: z.string(), prediction: z.string().nullable(),
  latency_ms: z.number().finite().nonnegative(),
}).strict();
type Prediction = z.infer<typeof prediction>;
type Example = { id: string; input: string; output: string };
const digest = (input: string) => createHash("sha256").update(input).digest("hex");

function matchLabel(labels: string[], value: string | null) {
  const key = value?.trim().toLowerCase();
  return labels.find(label => label.trim().toLowerCase() === key) ?? null;
}

export function scoreChallenger(rows: Example[], labels: string[], predictions: Prediction[], tuned: string[]) {
  const byId = new Map(predictions.map(row => [row.id, row]));
  if (byId.size !== rows.length || predictions.length !== rows.length || tuned.length !== rows.length) {
    throw new Error("Expected exactly one prediction per holdout ID.");
  }
  const ordered = rows.map(row => {
    const result = byId.get(row.id);
    if (!result || result.input_sha256 !== digest(row.input)) throw new Error("Holdout ID or input digest mismatch.");
    return result;
  });
  const truth = rows.map(row => row.output);
  const answers = ordered.map(row => matchLabel(labels, row.prediction) ?? "");
  const challenger = classificationMetrics(labels, truth, answers);
  const candidate = classificationMetrics(labels, truth, tuned);
  return {
    count: rows.length,
    invalid: answers.filter(answer => !labels.includes(answer)).length,
    challenger: { ...challenger, performance: latencyMetrics(ordered.map(row => row.latency_ms), 1) },
    candidate,
    candidate_minus_challenger: {
      accuracy: candidate.accuracy - challenger.accuracy,
      macro_f1: candidate.macro_f1 - challenger.macro_f1,
      candidate_only_correct: truth.filter((label, i) => tuned[i] === label && answers[i] !== label).length,
      challenger_only_correct: truth.filter((label, i) => tuned[i] !== label && answers[i] === label).length,
    },
  };
}

export async function benchmarkChallenger(options: { run: string; model: string; port?: string; predictions?: string; savePredictions?: string }) {
  if (Boolean(options.port) === Boolean(options.predictions)) throw new Error("Choose --port or --predictions.");
  if (options.predictions && options.savePredictions) throw new Error("--save-predictions requires a local model port.");
  const { question, labels, rows, tuned, performance: candidatePerformance } = await loadDecisionRun(options.run);
  const predictions: Prediction[] = [];
  if (options.predictions) {
    for (const line of (await readFile(options.predictions, "utf8")).split("\n").filter(line => line.trim())) {
      try { predictions.push(prediction.parse(JSON.parse(line))); }
      catch { throw new Error("Malformed challenger prediction."); }
    }
  } else {
    const port = z.coerce.number().int().min(1).max(65535).parse(options.port);
    const system = [question.instructions, ...labels.map((label, index) => {
      const description = question.type === "score" ? question.criteria[index]
        : question.type === "choice" ? question.criteria[label] : question.criteria?.[label as "true" | "false"];
      return description ? label + ": " + description : label;
    }),
      "Return only the label."].join("\n");
    const chatResponse = z.object({ choices: z.array(z.object({ message: z.object({ content: z.string() }) })) });
    const predict = async (row: Example) => {
      const start = performance.now();
      const response = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
        method: "POST", redirect: "error", signal: AbortSignal.timeout(60_000),
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: options.model, temperature: 0, max_tokens: 16,
          messages: [{ role: "system", content: system }, { role: "user", content: row.input }],
          grammar: "root ::= " + labels.map(label => JSON.stringify(label)).join(" | "),
        }),
      });
      if (!response.ok) throw new Error(`Local model request failed (HTTP ${response.status}).`);
      const body = await response.json().catch(() => { throw new Error("Invalid model response."); });
      const latency_ms = performance.now() - start;
      const parsed = chatResponse.safeParse(body);
      const answer = parsed.success ? parsed.data.choices[0]?.message.content : null;
      const normalized = matchLabel(labels, answer ?? null);
      return { id: row.id, input_sha256: digest(row.input), prediction: normalized, latency_ms };
    };
    for (let i = 0; i < 3; i++) await predict(rows[0]!);
    for (const row of rows) predictions.push(await predict(row));
  }
  const scored = scoreChallenger(rows, labels, predictions, tuned);
  if (options.savePredictions) {
    await writeFile(options.savePredictions, predictions.map(p => JSON.stringify(p)).join("\n") + "\n", {
      flag: "wx", mode: 0o600,
    });
  }
  return {
    model: options.model, source: options.predictions ? "imported" : "llama.cpp-loopback",
    ...scored, candidate_performance: candidatePerformance,
  };
}
