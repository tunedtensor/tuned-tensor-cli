# Qwen3.5-4B compression on the DGX Spark

**The distilled 4B model retained 98.53% of its teacher's multiple-choice score with 3.50× smaller text weights.** On the same 2,000 questions it answered 300 more correctly than the distilled 2B. Its 2.40 GB of weights are also 36% smaller than the *uncompressed* 2B's 3.76 GB. Both 4-bit variants met the pilot thresholds on each sample.

**The [CLI repeat](#independent-training-repeat-through-tt) matched the 4-bit control exactly.** The correction scored 76.55% on the repeat. We recommend 4-bit alone for this workload.

## Two disjoint samples

| Text model | Weights in GB | First 1,000 | Second 1,000 | Accuracy | Retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2B BF16 | 3.764 | 617 | 628 | 62.25% | 100% |
| 2B 4-bit + distillation | 1.077 | 601 | 639 | 62.00% | 99.60% |
| 4B BF16 | 8.412 | 777 | 786 | 78.15% | 100% |
| 4B 4-bit | 2.373 | 767 | 765 | 76.60% | 98.02% |
| 4B 4-bit + distillation | 2.403 | 774 | 766 | 77.00% | 98.53% |

Each question has equal weight. Retention compares each model with its own
BF16 baseline. All sizes use decimal GB. The distilled 4B **bundle** takes
2.423 GB including the tokenizer, configuration and training record. It
retains all text parameters. We excluded vision and auxiliary weights from
all size comparisons. The research loader expands the packed weights to BF16,
so disk savings do not establish faster inference or lower peak memory.

[Combined scores](combined.json) · [First sample](summary.json) ·
[Second sample](holdout.json) · [2B results](../results/combined.json) ·
[Matched 2B and 4B comparison](combined-vs-2b.json)

## Where the scores changed

Each suite contributed 500 questions. The pilot required 95% of the baseline
score overall and at least 90% on every suite.

| Suite | 4B BF16 | 4-bit | 4-bit + distillation | Retained after distillation |
| --- | ---: | ---: | ---: | ---: |
| ARC-Challenge | 92.6% | 91.6% | 91.2% | 98.5% |
| WinoGrande | 63.4% | 63.4% | 64.0% | 100.9% |
| HellaSwag | 83.8% | 82.2% | 83.0% | 99.0% |
| MMLU | 72.8% | 69.2% | 69.8% | 95.9% |

The 30.5 MB learned correction improved the first sample by seven answers
and the second by one. It fixed 29 answers and lost 21 relative to 4-bit
alone. The paired two-sided exact McNemar p-value of 0.322 provides little
evidence for a consistent advantage. Keep distillation optional and compare
both variants on the target task. MMLU showed the largest drop after
compression. Relative to 4-bit alone, distillation gained four MMLU answers
on the first sample and lost one on the second.

The distilled student got 87 items right that the teacher missed and missed
110 that the teacher got right. Similar overall scores do not guarantee
the same answers. This test uses restricted multiple-choice scoring and
does not measure tool use, long-form reasoning or generation throughput.

## Mixed ternary pilot

On the first 1,000 questions the mixed student rose from 688 to 718 correct
after distillation, against 777 for BF16. At 2.153 GB of text weights it
retained 92.41% overall and 86.54% on HellaSwag. Both missed the thresholds,
so we kept this as a first-sample comparison only.

[Method and reproduction](method.md) · [Bundle digests](bundles.json) ·
[Paired pilot scores](pilot-vs-2b.json)

## Independent training repeat through TT

The experimental CLI ran the bundled spec on the same Spark with a
verified cached base and freshly fetched input rows. It completed the
96-step training and both samples in about 14 minutes with the runtime
already cached. All eight ordered sample hashes matched the original.

| Variant | Original | CLI repeat | Changed correctness out of 2,000 |
| --- | ---: | ---: | ---: |
| BF16 | 78.15% | 78.15% | 0 |
| 4-bit | 76.60% | 76.60% | 0 |
| 4-bit plus correction | 77.00% | 76.55% | 29 |

The packed weight file was byte-identical. Despite a fixed seed the trained
correction differed. It reached 766 and 765 correct on the two samples,
retaining 97.95% of the baseline overall. It fixed 25 answers and lost 26
against 4-bit alone. The small advantage of distillation in the initial
trial did not repeat. Use 4-bit alone for the smaller artifact unless
distillation shows a repeatable benefit on the intended task. Both repeat
variants cleared the pilot thresholds. These runs used one machine and
the same questions, so they do not test portability across GPUs or provide
another independent test set.

[TT report](cli-report.json) · [Paired replication and digests](replication.json)
