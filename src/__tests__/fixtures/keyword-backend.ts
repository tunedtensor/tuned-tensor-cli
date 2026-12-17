import { readFile } from "node:fs/promises";
import { join } from "node:path";
import type { DecisionBackend } from "../../local-runtime/decision-prediction.js";

/** A third artifact format and a deterministic, in-process predictor for contract tests only. */
export const keywordBackend: DecisionBackend = {
  id: "keyword",
  matches: files => files.has("keyword.txt"),
  async open(directory) {
    const keyword = (await readFile(join(directory, "keyword.txt"), "utf8")).trim().toLowerCase();
    if (!keyword) throw new Error("Missing keyword.");
    return {
      question: { type: "noul", instructions: "Does the text contain the keyword?" },
      async predict({ rows }) {
        // Return out of order to exercise the shared ID join.
        return rows.map(({ id, input }) => {
          const hit = input.toLowerCase().includes(keyword);
          return {
            id, prediction: String(hit), confidence: hit ? 1 : 0.75,
            probabilities: { false: hit ? 0 : 0.75, true: hit ? 1 : 0.25 }, latency_ms: 0,
          };
        }).reverse();
      },
    };
  },
};
