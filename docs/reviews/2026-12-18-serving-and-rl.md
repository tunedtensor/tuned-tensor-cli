# Serving and RL checks on NVIDIA GB10

18 December 2026 · One DGX Spark, driver 580.178.04, CUDA 13.0. The Qwen
runs used the same local Qwen3.5-2B revision
`15852e8c16360a2fea060d615a32b45270f8a8fc` and rank-4 text LoRA
(weights SHA-256 `f702c653184d99a9433e46d1120324ddd988969ab8a40ddd4427c626fcf59ab1`).

## Serving

Each locked environment ran the TT Python launcher separately on loopback
with bearer auth, a system prompt, context 4,096, one sequence and a 0.15
memory fraction. The new wheel's default FlashAttention 2 failed during
warm-up with `cudaErrorUnsupportedPtxVersion`. The launcher selects
`TRITON_ATTN` for compute capability 12.1 and leaves other GPUs on vLLM's
default selection.

| vLLM | Attention | Median | p95 | Peak engine memory |
| --- | --- | ---: | ---: | ---: |
| 0.32.0 | FlashAttention 2 | 425 ms | 484 ms | 18,095 MiB |
| 0.35.0 | Triton | 432 ms | 436 ms | 16,261 MiB |

Each run timed 25 sequential local HTTP requests after three warm-ups.
The adapter produced 16 tokens per request at temperature zero with EOS
ignored. The prompt was `Trial {i}. List the first twenty prime numbers in order.`
for i from 0 through 27. The p95 is the nearest-rank value. Memory is the
highest engine process reading sampled via `nvidia-smi` from launch through
shutdown on a shared-memory GPU. Background service memory varied and CPU
tests ran during parts of the check. Treat small differences as noise.

Both servers rejected missing and incorrect bearer keys on `/health` and
`/v1/models` and accepted the correct key. Both returned the same 36 token IDs
for a chat containing owner and client system instructions. Both exposed
the base and the LoRA. Their first-token log-probabilities differed between
base and adapter in each runtime, and both model IDs produced a parsed
`get_weather` call for London. The two runtimes gave slightly different
probabilities for the same answer.

`uv lock --check` passed. On both installations `uv pip check` flagged
`nvidia-cusparselt-cu13` 0.8.1. The aarch64 wheel declares an internal
`manylinux2014_sbsa` tag. The installed shared library is AArch64 and was
loaded by the new engine.

## RL scoring

Training stayed on PyTorch 2.13.0+cu130, Transformers 5.15.0 and PEFT 0.20.0
for the adapter. A 2,049-token prompt and a fixed 16-token sample (seed 42)
give 2,064 input positions after dropping the final target. Both paths retain
the last prompt position to score the first sampled token.

| Qwen BF16 | Projected positions | Peak allocated | Scoring steps/s |
| --- | ---: | ---: | ---: |
| Full | 2,064 | 22,317.5 MiB | 0.353 |
| Completion only | 16 | 20,442.0 MiB | 0.360 |

These timings cover forward scoring and backpropagation with fixed weights.
They exclude sampling and optimizer updates. Each of four blocks (full,
completion, completion, full) had one warm-up and four synchronized steps.
Peak memory came from `torch.cuda.max_memory_allocated()`. The measured
1,875.5 MiB reduction includes backward allocations. The skipped BF16 output
tensor alone accounts for 970 MiB.

The sampled token log-probabilities matched exactly. LoRA gradients were
finite and differed by 1.17% in relative L2 norm. A second run measured
1.32% with cosine similarity 0.99992. Repeating each path in that run
gave 0.30% variation for full projection and 0.24% for the suffix. The
gradients already differed at the BF16 output projection's input (0.26%
relative L2). The paths agree on the scored positions but do not produce
bit-identical training updates. Long-run reward was outside this check.

A separate foundation check used one seeded FP32 model with four layers,
width 128, vocabulary 8,192 and embeddings scaled by 0.02. With the same
prompt and completion lengths, greedy and seeded sampled tokens were
identical. The maximum absolute token log-probability difference was
9.54e-7 and relative gradient L2 difference was 4.89e-7. Peak allocation
fell from 276 to 152 MiB and throughput rose from 86.5 to 103.2 scoring
steps/s over two blocks of 20 timed steps per path. This synthetic test
checks numerical behavior and does not measure trained model quality.
