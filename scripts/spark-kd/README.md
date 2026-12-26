# Qwen3.5-2B compression and self-distillation on a DGX Spark

This experiment uses the TT CLI benchmark and TT's Python scoring code from
`fa5d94a` (0.35.2). It runs from a source checkout on CUDA. The student keeps
the teacher's 1.882 billion text parameters, with lower weight precision and
a small learned correction. Its saved size is measured on disk. The reference
loader reconstructs BF16 weights before inference. The run gives no evidence
of a speedup or an equivalent reduction in inference memory.

See the [4B follow-up](results-4b/README.md) for the same experiment at twice the model size.

## Decision

Keep the 4-bit version for further testing. The student with distillation
passed the pilot thresholds on both samples. Training added four net correct
answers over 4-bit alone across 2,000 questions. That difference does not
establish a reliable overall benefit from distillation. The mixed ternary
variant saved another 100 MB but lost substantial accuracy on the first
sample and did not advance to the second.

### Combined 4-bit comparison

| Model | First 1,000 | Fresh 1,000 | Total | Accuracy | Retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 617 | 628 | 1,245 | 62.25% | 100% |
| 4-bit | 612 | 624 | 1,236 | 61.80% | 99.28% |
| 4-bit + distillation | 601 | 639 | 1,240 | 62.00% | 99.60% |

The [fresh sample](results/holdout.json) used seed 2026 with 250 new,
unique prompts per suite after removing the first sample's prompts.
We froze both 4-bit variants, sorted by prompt length and scored batches of
32 with the same TT scorer. No input exceeded the 768-token limit.
In the [combined results](results/combined.json), distillation helped on
58 questions and hurt on 54 compared with 4-bit alone (exact paired
McNemar p = 0.777). MMLU improved from 53.6% to 56.2%, still below the
teacher's 59.2%. Similar totals can mask substantial changes in which
questions are correct. The distilled student gained 170 answers relative
to the teacher and lost 175. A formal equivalence claim would require a
predefined equivalence margin and a separate statistical test.

## Primary sample

On 26 December 2026, `tt benchmark` scored the pinned Qwen3.5-2B revision
`15852e8c16360a2fea060d615a32b45270f8a8fc` on 250 static questions per suite.
Seed 42, batches of 16. Each number below is a percentage of questions answered
correctly. The pilot target was at least 95% of baseline accuracy overall and
90% of baseline accuracy in **each** suite. These thresholds apply only to
this experiment.

| Variant | Text weights (GB) | ARC-Challenge | WinoGrande | HellaSwag | MMLU | Overall | Retained | Pilot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| BF16 | 3.764 | 79.2 | 49.2 | 57.6 | 60.8 | 61.7 | 100% | Reference |
| 4-bit | 1.061 | 80.4 | 51.2 | 59.6 | 53.6 | 61.2 | 99.2% | Missed MMLU |
| 4-bit + distillation | 1.077 | 79.6 | 48.8 | 56.4 | 55.6 | 60.1 | 97.4% | Passed |
| Mixed ternary | 0.961 | 47.6 | 42.8 | 22.0 | 32.0 | 36.1 | 58.5% | Missed |
| Mixed ternary + distillation | 0.977 | 50.8 | 43.2 | 27.6 | 36.8 | 39.6 | 64.2% | Missed |

Decimal GB. BF16 is the sum of unique text parameters, with the tied embedding
counted once. The source checkpoint also contains vision and auxiliary weights,
excluded throughout. The 4-bit and mixed bundles including tokenizer, config,
training record and correction are 1.097 and 0.997 GB respectively.

On this sample, the extra 15.66 MB correction recovered five MMLU answers net
for 4-bit but lost eleven overall. On the same questions it fixed 22 and broke
33, giving a two-sided exact McNemar p-value of 0.177. The mixed ternary
correction fixed 115 and broke 80, still far below baseline. See the
[paired results](results/summary.json) and [original TT output](results/bf16.json).

## What was trained

1. **Quantization.** Store two 4-bit codes per byte, with FP16 offsets and scales
   per 64 weights, using three rounds of least-squares refitting. Keep small
   projections, convolution and normalization weights in BF16. The mixed
   variant replaces all 24 MLP up projections (302 million weights) with
   ternary values packed five per byte and one FP16 scale per group of 64.
   This is a simple experimental codec, distinct from GGUF and Puli.
2. **Self-distillation.** Freeze the BF16 teacher and the quantized student.
   Train rank-8 residuals on the student's large linear layers, 7,815,168
   trainable parameters. Match the teacher's full next-token distribution
   at every fourth position with KL divergence at temperature 1. Use AdamW
   for 96 steps, four 128-token sequences per step. Split unique instruction
   prompts before packing. Use 2,872 training prompts (49,152 tokens) and 119
   validation prompts (2,048 tokens) from the local harmless Alpaca file.
   Keep the trained checkpoint with lowest validation KL. No benchmark labels
   or questions were used for fitting or checkpoint selection.
3. **Evaluation.** Reload the packed file alone, then reload with the saved
   BF16 correction folded in. Use TT's `score_mc_batch` on the identical
   ordered questions. The BF16 replay reproduced all four TT totals. The
   saved tokenizers rendered identical input IDs with no truncation. Scoring
   restricts choices to answer labels. This tests multiple choice, excluding
   tool use, long-form generation and production latency. WinoGrande's
   baseline is near chance and should be interpreted cautiously.

The 4-bit validation KL fell from 0.1165 to 0.0575 nats. Mixed ternary fell
from 0.7494 to 0.1971. These are training-time validation measurements.
The table uses independently reloaded files. See [4-bit training](results/training.json)
and [mixed training](results/training-ternary.json).

## Try the saved student

From the CLI checkout with the locked adapter environment and local bundle
on the Spark, run the following. Add `--before-distillation` for the packed
control. This uses the custom loader. TT's built-in GGUF verifier and
llama.cpp cannot read this format.

```bash
training/adapter/.venv/bin/python scripts/spark-kd/reply.py \
  "$HOME/Models/Projects/Qwen3.5-2B-TT-KD" \
  'What is the capital of France? Answer with just the city name.'
```

## Reproduce the comparison

The [TT compression engine](../../docs/local-runtime/compression.md) now
runs the experiment from a single spec. For 2B, follow the
[variant instructions](../../examples/single-spec/compression/README.md#variants).
The original 2B and 4B pilots evaluated mixed ternary on the first sample only.
The CLI runs both samples for every requested codec.

To recompute the archived 2B tables without a GPU or downloads, run

```bash
python3 scripts/spark-kd/compare.py scripts/spark-kd/results
python3 scripts/spark-kd/compare.py scripts/spark-kd/results --combined
```
