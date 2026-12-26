# Reproducing the 4B comparison

On 26 December 2026 the Spark ran the same [self-distillation experiment](../README.md)
on Qwen/Qwen3.5-4B. TT CLI 0.35.2 at `fa5d94a` pins base revision
`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. The library checkpoint passed
SHA-256 verification. We used the original BF16 text weights as the teacher.
The baseline size of 8,411,502,592 bytes counts unique text weights, including
the tied embedding once. The full multimodal checkpoint also contains vision
and auxiliary weights, which were excluded from the size comparison.

## Training and evaluation

* We used the same [local input files](../results/data.sha256) as for 2B.
  The training split contained 2,872 unique instruction prompts packed into
  49,152 tokens. Validation used 119 separate prompts packed into 2,048 tokens.
  No multiple-choice scores were used to select checkpoints.
* Both students retain the original 4.206 billion text parameters. The
  4-bit codec packs groups of 64 weights with fitted scale and offset.
  The mixed variant replaces the 32 MLP up projections, accounting for
  754,974,720 weights, with ternary codes and group scales.
* In each run 96 AdamW updates trained 15,237,120 rank-8 correction parameters
  to match teacher next-token probabilities. Both runs reached their lowest
  validation KL at step 96. For [4-bit](training.json), KL fell from 0.1102 to
  0.0571 nats and top-choice agreement went from 86.8% to 91.4%. For
  [mixed ternary](training-ternary.json), KL fell from 0.4112 to 0.1616 nats
  and agreement went from 74.7% to 83.0%.
* The benchmark uses TT's last-token multiple-choice scoring. We compared
  the frozen packed files with and without the saved correction. All
  compressed weights were read back from disk. Both student tokenizers are
  byte-identical and produced the same input IDs as the teacher's tokenizer.
  No prompt exceeded the 768-token limit.
* The primary sample used seed 42 and batches of 16. The second sample used
  seed 2026, excluded primary prompts in each suite and sorted by prompt
  length for batches of 32. Each sample includes 250 items per suite.
  As in the original experiment, only the teacher and both 4-bit variants
  went through the second sample. The 2B comparison pairs identical ordered
  item hashes. Accuracy is the fraction of questions answered correctly.
  Retention divides each student's accuracy by its own BF16 teacher's.
  The pilot thresholds are 95% retention overall and 90% within each suite.
* [Bundle sizes and digests](bundles.json) describe on-disk files. The
  inference loader decodes the matrices to BF16 and folds in the selected
  correction. On the 4-bit checkpoint the optimized evaluator loaded all
  426 parameter tensors and two buffers identically to the original loader.
  This experiment does not measure packed inference latency or RAM savings.

## Run locally

From a built checkout, run the experimental bundled spec.

```bash
node dist/index.js pipeline run --spec builtin:qwen35-4b-int4
```

See the [workflow and requirements](../../../docs/local-runtime/compression.md)
and [single spec](../../../examples/single-spec/compression/tunedtensor.json).

To compare the stored results or run a short generation from the saved model,
use these commands.

```bash
D=scripts/spark-kd
P=training/adapter/.venv/bin/python
"$P" "$D/compare.py" "$D/results-4b"
"$P" "$D/compare.py" "$D/results-4b" --combined
HF_HUB_OFFLINE=1 "$P" "$D/reply.py" "$HOME/Models/Projects/Qwen3.5-4B-TT-KD" \
  'What is the capital of France? Answer with just the city name.'
```

Add `--before-distillation` to use the quantized control without the
correction. The standalone distilled bundle answered `Paris` in the smoke test.
