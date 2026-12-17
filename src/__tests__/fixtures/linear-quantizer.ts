import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { QuantizationBackend } from "../../local-runtime/quantization.js";

// A test-only linear model. Store one float32 scale followed by signed bytes.
export const linearQuantizer: QuantizationBackend = {
  id: "linear",
  formats: ["linear-int8"],
  matches: ({ files }) => files.has("weights.f32"),
  async prepare({ directory }, { base, tokenizer, checkHoldout }) {
    if (base || tokenizer || checkHoldout) throw new Error("Unsupported linear model option.");
    const input = await readFile(join(directory, "weights.f32"));
    if (!input.length || input.length % 4) throw new Error("Invalid float32 weights.");
    const weights = Array.from({ length: input.length / 4 }, (_, i) => input.readFloatLE(i * 4));
    const max = weights.reduce((n, w) => Math.max(n, Math.abs(w)), 0);
    if (!Number.isFinite(max)) throw new Error("Non-finite weights.");
    const file = "linear.bin";
    return {
      kind: "linear", file,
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
