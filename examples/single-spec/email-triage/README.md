# Local email triage

Train one English action classifier. It recommends `reply`, `archive`,
`escalate`, `ignore` or `review`. It never signs into a mailbox, sends a
message or changes mail. Use the [decision runtime](../../../docs/local-runtime/decision.md) with Node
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

The [converter](convert.py) also accepts the published [Tuned Tensor email-triage-v1](https://huggingface.co/datasets/tunedtensor/email-triage-v1)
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
```

Set `example` to this example directory and run the commands in a private
working directory. Use Python 3.10+ and a TT build on your PATH. The
converter accepts `--tt /path/to/tt` for a local launcher.

```sh
example=/path/to/examples/single-spec/email-triage
python3 "$example/convert.py" labelled.jsonl masked.jsonl --pii-model ./piiranha
tt datasets prepare masked.jsonl --spec "$example/template.json" \
  --fields Subject,Body --group-by thread,topic,masked_topic,content \
  --output tunedtensor.json
```

The converter strips common headers and quoted history, calls
`tt datasets redact` on the two text fields inside a private temporary
directory, and assigns local aliases to thread IDs, original and masked
subjects without reply prefixes, and masked bodies. TT links matching
aliases before deduplicating. A group stays entirely on one side of the
train/eval split. Similar messages can still cross the split.

Review the [redaction limits](../../../docs/datasets.md#redact-selected-text)
and inspect the output locally before training. Handle MIME, HTML and
attachments upstream. Keep sources, masked files, runs and weights private.

## Train and measure

```sh
tt validate
tt pipeline run --dry-run
tt pipeline run --output run
tt runs benchmark run --batch-size 1
tt runs benchmark run --model liquid-local --predictions liquid.jsonl
```

The last command requires [challenger predictions](../../../docs/local-runtime/decision.md#benchmark-a-decision-run)
on the same holdout. Review per-label recall and how often actionable
messages are ignored or archived. Reserve a separate human-labelled mailbox
or time period for a final evaluation.

## Recommend actions

Supply subject and body without labels. This example chooses `review` below
0.9 confidence. Calibrate the threshold on separate reviewed messages.

```sh
python3 "$example/convert.py" new.jsonl inputs.jsonl --unlabelled --pii-model ./piiranha
tt models predict run --input inputs.jsonl --fields Subject,Body \
  --min-confidence 0.9 --fallback review --json
```
