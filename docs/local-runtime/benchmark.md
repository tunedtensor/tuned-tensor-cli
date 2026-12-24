# Multiple-choice logprob benchmarks (`tt benchmark`)

Run fast batched last-token logprob benchmarks on any local base model and/or PEFT LoRA adapter (directory or `model.tar.gz` archive). Built-in benchmark datasets are **automatically downloaded from Hugging Face and cached in `~/.tuned-tensor/benchmarks`** on first use (pass `--benchmarks-dir <path>` to use a custom folder, or `--no-download` to stay strictly offline).

## Standalone CLI

```sh
# Zero-setup Tier-1 fast gate: tinyBenchmarks (auto-downloads & caches on first run)
tt benchmark \
  --model Qwen/Qwen3.5-2B \
  --suites tiny

# Fluid adaptive subset (IRT / Computerized Adaptive Testing with early stopping on SE)
tt benchmark \
  --model Qwen/Qwen3.5-2B \
  --suites mmlu,commonsense \
  --strategy adaptive \
  --min-examples 32 \
  --max-examples 100 \
  --target-se 0.25

# Compare frozen base model vs. a trained LoRA adapter in one GPU load
tt benchmark \
  --model Qwen/Qwen3.5-2B \
  --adapter ./path/to/model.tar.gz \
  --compare \
  --suites tiny,finance \
  --output ./benchmark-report.json
```

Built-in suite names & aliases (auto-downloaded to `~/.tuned-tensor/benchmarks` or loaded from `--benchmarks-dir`):
- `tiny` → Tier-1 `tinyBenchmarks` (Polo et al., ICML 2024): `tiny_mmlu`, `tiny_arc`, `tiny_winogrande`, `tiny_hellaswag` (100 curated anchor items each, scored with official anchor-point weights to estimate full-benchmark accuracy)
- `mmlu` → full 57-subject MMLU (`mmlu/test.jsonl`)
- `finance` → `finance_phrasebank` (`fin_phrasebank_2/data.jsonl`), `finance_mmlu_econ` (`mmlu/test.jsonl`, 7 finance/economics subjects)
- `commonsense` → `arc_challenge` (`arc_challenge/test.jsonl`), `winogrande` (`winogrande/validation.jsonl`), `hellaswag` (`hellaswag/validation.jsonl`)
- `all` → `finance` + `commonsense` (5 suites)
- Any custom `.jsonl` file path with `{ "prompt" | "question", "choices": [...], "answer": 0 | "A" }` (optional `difficulty` and `discrimination` fields enable calibrated adaptive selection on custom suites)

## Sampling strategies (`--strategy`)

- `static` (default): deterministic random/stratified sample up to `--max-examples` (or the curated 100 anchors for `tiny_*` suites).
- `adaptive`: **Fluid Benchmarking (2PL-IRT + Computerized Adaptive Testing)**. Evaluates batches of unseen items maximizing Fisher information at the model's running MAP ability estimate ($\hat{\theta}$), stops early once `--min-examples` is reached and $\text{SE}(\hat{\theta}) \le \text{target-se}$, and projects $\hat{\theta}$ onto the full benchmark pool. Calibrated offline for `mmlu`, `arc_challenge`, `winogrande`, and `hellaswag`; uncalibrated suites fall back to sequential sampling with binomial SE early stopping.

## Pipeline integration (`evaluation.benchmarks`)

Add an optional `evaluation.benchmarks` block in `tunedtensor.json` to automatically compare the base model vs. the trained candidate adapter during `tt pipeline run` and record the results in `run-report.json` and `benchmarks-report.json`:

```json
{
  "evaluation": {
    "benchmarks": {
      "suites": ["tiny", "finance"],
      "benchmarksDir": "../benchmarks",
      "strategy": "adaptive",
      "minExamples": 32,
      "maxExamples": 100,
      "targetSe": 0.25,
      "batchSize": 16,
      "seed": 42
    }
  }
}
```
