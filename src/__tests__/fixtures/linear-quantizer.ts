import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { DecisionBackend } from "../../local-runtime/decision-prediction.js";
import type { QuantizationBackend } from "../../local-runtime/quantization.js";

const layout = { kind: "decision", formats: ["linear-int8"], file: "linear.bin" };

// A test-only linear model. Store one float32 scale followed by signed bytes.
export const linearQuantizer: QuantizationBackend = {
  id: "linear",
  layouts: [layout],
  matches: ({ files }) => files.has("weights.f32"),
  async prepare({ directory }, { base, tokenizer, checkHoldout }) {
    if (base || tokenizer || checkHoldout) throw new Error("Unsupported linear model option.");
    const input = await readFile(join(directory, "weights.f32"));
    if (!input.length || input.length % 4) throw new Error("Invalid float32 weights.");
    const weights = Array.from({ length: input.length / 4 }, (_, i) => input.readFloatLE(i * 4));
    const max = weights.reduce((n, w) => Math.max(n, Math.abs(w)), 0);
    if (!Number.isFinite(max)) throw new Error("Non-finite weights.");
    const file = layout.file;
    return {
      kind: layout.kind,
      async exportAndVerify(bundle) {
        const scale = max / 127 || 1;
        const bytes = Buffer.alloc(4 + weights.length);
        bytes.writeFloatLE(scale);
        weights.forEach((w, i) => bytes.writeInt8(Math.round(w / scale), 4 + i));
        const path = join(bundle, file);
        await writeFile(path, bytes);
        const saved = await readFile(path);
        // Probe the linear model with an all-ones input, allowing half a bin per weight.
        const expected = weights.reduce((sum, w) => sum + w, 0);
        const actual = weights.reduce((sum, _, i) => sum + saved.readInt8(4 + i), 0) * saved.readFloatLE();
        if (!Number.isFinite(actual) || Math.abs(actual - expected) > weights.length * scale * 0.501) {
          throw new Error("Linear prediction changed beyond rounding tolerance.");
        }
        return { source_bytes: input.length };
      },
    };
  },
};

// A different implementation ID deliberately consumes the same format.
export const linearPredictor: DecisionBackend = {
  id: "linear-reader", bundle: layout,
  async open(directory) {
    const bytes = await readFile(join(directory, layout.file));
    const scale = bytes.readFloatLE();
    return {
      question: { type: "noul", instructions: "Is the weighted sum positive?" },
      async predict({ rows }) {
        return rows.map(({ id, input }) => {
          const values = input.trim().split(/\s+/).map(Number);
          if (values.length !== bytes.length - 4 || !values.every(Number.isFinite)) throw new Error("Invalid vector.");
          const score = scale * values.reduce((sum, v, i) => sum + v * bytes.readInt8(4 + i), 0);
          const yes = 1 / (1 + Math.exp(-score));
          return { id, prediction: String(score > 0), confidence: Math.max(yes, 1 - yes),
            probabilities: { true: yes, false: 1 - yes }, latency_ms: 0 };
        });
      },
    };
  },
};
