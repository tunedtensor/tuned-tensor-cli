# Local email triage

Train one English action classifier. It recommends `reply`, `archive`,
`escalate`, `ignore` or `review`. It never signs into a mailbox, sends a
message or changes mail. Use the [decision runtime](decision.md) with Node
22.19+ and uv. Commands below assume a new private directory outside Git.

## Prepare labelled data

Start with authorised UTF-8 plain-text JSONL. Export one record per message
and give related messages the same optional `thread_id`. Supply the action
that a reviewer judged appropriate at arrival time. Keep later replies,
folder names and other hints about that action out of the subject and body.

```jsonl
{"subject":"Booking","body":"Can you confirm Monday?","triage":"reply","thread_id":"1"}
{"subject":"Rollout","body":"All updates completed successfully.","triage":"archive","thread_id":"2"}
```

TT also accepts the published [Tuned Tensor email-triage-v1](https://huggingface.co/datasets/tunedtensor/email-triage-v1)
format. It extracts the subject, body and teacher's triage action, discarding
the old prompt, rationale, priority and summary. That mixed public and synthetic
dataset has machine labels, an `other` licence tag and Enron-derived material.
Review source permissions before use. To fetch that exact snapshot, use the
following command and take the training file under the reported `snapshot_path`.

```sh
tt datasets prefetch --repo tunedtensor/email-triage-v1 \
  --revision 34513cd5ec1ee582deaf60e0567e6c2caf78952d \
  --training data/train.jsonl --json
```

For contextual redaction, supply a local [Piiranha v1](https://huggingface.co/iiiorg/piiranha-v1-detect-personal-information)
directory. The tested revision is `255acde67a2f34cf452eb42e365b24d2957352fc`.
A one-time download with the Hugging Face CLI can populate that directory.

```sh
hf download iiiorg/piiranha-v1-detect-personal-information \
  --revision 255acde67a2f34cf452eb42e365b24d2957352fc \
  --include config.json tokenizer.json model.safetensors --local-dir ./piiranha
tt triage prepare --input labelled.jsonl --pii-model ./piiranha
```

Preparation runs locally. It recognises common headers and quoted history,
masks patterns including contacts, long numbers, names, URLs and credential
lines, then applies the detector with overlapping windows. Name tokens use
a deliberately sensitive 0.005 combined probability threshold. For synthetic
fixtures only, `--patterns-only` skips the detector. Both modes can miss
sensitive facts and remove meaningful text. Handle MIME, HTML, attachments
and internal secrets upstream. Each field is limited to 32,000 characters.
Preparation holds the dataset in memory.

**Review the new spec locally before training.** Inspect a sample for missed
identifiers, excessive masking, wrong labels and indirect identification.
Keep the source, spec, run directory and weights private. TT refuses to
overwrite the output and uses owner-only permissions on Unix. Redaction
counts are matches, not a measure of recall or a guarantee of anonymity.

## Train and measure

```sh
tt validate
tt pipeline run --dry-run
tt pipeline run --output run
tt triage benchmark --run run --batch-size 1
tt triage benchmark --run run --batch-size 16
```

TT drops empty messages and collapses identical normalised subject/body
pairs. Conflicting labels stop preparation. Shared thread IDs, normalised
subjects (including reply/forward prefixes) and identical redacted bodies
connect rows transitively. Only opaque group numbers enter the spec.
The split samples 20% of groups, so the email fraction can differ. Repeated
templates and paraphrases can still cross the split. Freeze the run before
comparing models and reserve a separate time period or mailbox for final
human evaluation.

The default recipe measures base and tuned accuracy, macro-F1 across all five
labels, label precision and recall, log-loss and Brier score. Check how often
actionable mail is ignored or archived. Review individual errors locally.
`benchmark` repeats inference on both checkpoints, reusing CUDA weight casts
where supported. It reports how many tuned answers changed from the pipeline.
All triage commands that read a run expect the default `train/model` and
`candidate/report.json` layout.

Three warm-up calls precede timing. The nearest-rank p50 and p95 include
tokenization and prediction. Model loading, redaction and file I/O are
excluded. For batches larger than one the timings are amortized per email.
Rows per second uses the sum of timed calls. Measure batch size one for
interactive use and keep hardware, input order and background load fixed.

## Compare a challenger

Use a trusted local llama.cpp server with the intended model already loaded.
Only `--port` sends redacted inputs to the loopback server. Check its logging,
caching and forwarding settings first.

```sh
tt triage compare --run run --port 8081 --model liquid-local --save-predictions liquid.jsonl
tt triage compare --run run --model liquid-local --predictions liquid.jsonl
```

The request includes the same instructions, option descriptions and email,
with a label-only grammar, temperature zero and 16 output tokens. No reference
labels or thread IDs are sent. The local chat timing includes HTTP and response
parsing. The decision model runs in process. Compare deployed paths with that
difference in mind. Check the actual server model and quantization separately.

For an independently authorised comparison, import one JSONL row per
`run/data/eval-inputs.jsonl` item. Include its `id`, `input_sha256` (lowercase
hex digest of the exact UTF-8 input string), `prediction` (label or null)
and nonnegative `latency_ms` for one request. Never send a run report or spec
to a challenger. Missing, repeated or mismatched IDs fail. Invalid answers
count as errors. Imported timings and model identity are user-supplied.

## Recommend actions

```sh
tt triage predict --run run --input new.jsonl --pii-model ./piiranha --min-confidence 0.9
```

Supply subject/body JSONL without labels. Output IDs follow nonblank input
order from `email-0`, including duplicates. A probability below the threshold
defaults to a review recommendation. The 0.9 default is a starting point.
Calibrate on separate reviewed data before relying on it. A fresh CLI process
loads both models, so send multiple messages per file to amortize startup.
