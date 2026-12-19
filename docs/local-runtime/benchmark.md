# Multiple-choice logprob benchmarks (`tt benchmark`)

Run fast batched last-token logprob benchmarks on any local base model and/or PEFT LoRA adapter (directory or `model.tar.gz` archive).

## Standalone CLI

```sh
# Compare frozen base model vs. a trained LoRA adapter in one GPU load
tt benchmark \
  --model Qwen/Qwen3.5-2B \
  --adapter ./path/to/model.tar.gz \
  --compare \
  --suites finance,commonsense \
  --benchmarks-dir ./benchmarks \
  --output ./benchmark-report.json
```

Built-in suite names & aliases (auto-loaded from `--benchmarks-dir`):
- `finance` → `finance_phrasebank` (`fin_phrasebank_2/data.jsonl`), `finance_mmlu_econ` (`mmlu/test.jsonl`, 7 finance/economics subjects)
- `commonsense` → `arc_challenge` (`arc_challenge/test.jsonl`), `winogrande` (`winogrande/validation.jsonl`), `hellaswag` (`hellaswag/validation.jsonl`)
- `all` → all 5 suites above
- Any custom `.jsonl` file path with `{ "prompt" | "question", "choices": [...], "answer": 0 | "A" }`

## Pipeline integration (`evaluation.benchmarks`)

Add an optional `evaluation.benchmarks` block in `tunedtensor.json` to automatically compare the base model vs. the trained candidate adapter during `tt pipeline run` and record the results in `run-report.json` and `benchmarks-report.json`:

```json
{
  "evaluation": {
    "benchmarks": {
      "suites": ["finance", "commonsense"],
      "benchmarksDir": "../benchmarks",
      "maxExamples": 250,
      "batchSize": 16,
      "seed": 42
    }
  }
}
```
