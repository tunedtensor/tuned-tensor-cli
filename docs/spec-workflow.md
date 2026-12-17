# Work from the behavior spec

Explore the [interactive architecture diagram](spec-architecture.html) for source
excerpts, code structure and command examples. Open the HTML file in a browser.

`tunedtensor.json` is the local recipe for the model's behavior, examples and
training settings. Ask the agent to improve that recipe, review the proposed
diff, approve the edit, then preview or execute a pipeline against the saved spec.
The agent reads the actual file before proposing changes; it does not use the
conversation transcript as a replacement for the current spec.

## Review without a model call

Inside the TT shell, in your project directory:

```text
/spec
/spec examples
/spec show
/spec validate
/spec diff
/spec history
```

`/spec` shows a readable overview: name, engine, base model and example count,
then highlighted sections for behavior (system prompt, guidelines, constraints),
the `dataset_prebuilt` data source when set, examples, training settings, evaluation, runtime and pipeline, followed by
validation results. `/spec <section>` shows one section in full; sections are
`identity`, `behavior`, `dataset`, `examples`, `training`, `evaluation`, `runtime` and
`pipeline`. `/spec show` prints the complete file with JSON highlighting,
validation results and SHA-256.

For adapter specs, `dataset_prebuilt` replaces inline examples as training data;
the examples section labels this explicitly. Foundation and decision specs reject
`dataset_prebuilt`; remove it to validate the spec. Foundation corpus settings
are shown under `/spec training`.

`/spec diff` shows pending spec edits in the current conversation; otherwise it
shows the latest approved edit, or external changes since that revision.
`/spec history` lists up to 50 recent revision records. These commands require
no credentials and work before the agent is configured.

Outside the shell, use `tt spec view` (or `tt spec <section>`), `tt spec show`,
`tt spec validate`, `tt spec diff`, and `tt spec history`. Add a workspace-relative path, for example
`tt spec show feedback/tunedtensor.json`. For continued work on a nested
project, `/cd feedback` makes its `tunedtensor.json` the current recipe.
`--json` returns structured review results. `tt spec validate` exits nonzero
for an invalid spec. Its scope is the document. Use `tt pipeline validate`
to check project settings, including conflicting legacy configuration, and
`tt validate` for dataset readiness. Uncached Hugging Face data is reported
as `not_downloaded`. Preview commands never fetch missing data. Unknown fields
are errors, including the retired `eval_cases` field. Preserve old cases
separately before removing them from a spec.

For scripts and external agents, use `tt commands --json` or
`tt commands describe "pipeline run" --json`. Catalog schema version 1 includes
the installed CLI version, usage, flags, positionals, result type, known fields
or variants, streaming behavior and error codes. Check exit status as well as
JSON. Validation may return `valid: false` with errors. Serving and shell
sessions can stay open. Discovery grants no execution privileges.

## Edit, review, approve

```text
› Keep my training settings, but require a single lowercase sentiment label.
  [agent reads the spec and shows the proposed diff]
  ? Save this spec edit? y yes · n no · esc decide later
› /spec
› /spec history
```

`get_local_spec` returns the document, validation diagnostics and content hash.
`prepare_update_local_spec` requires that hash and a patch of supported fields.
`add_examples` appends examples without resending existing ones; other arrays
replace their whole field, and the diff lists only removed and added items.
`hyperparameters` and `foundation` merge by
key. `runtime` and `evaluation` merge recursively; null removes optional settings.
`pipeline` replaces the entire recipe (null restores the derived default). Unmentioned fields remain unchanged. Identity and engine cannot change
through this edit tool. An adapter spec without an `id` gets one on its first
edit, pinned to the ID its earlier runs used, so later edits keep the same run
identity and evaluation split. Specs created by the agent start with an `id`. The full resulting document must pass the runtime's
strict schema, readiness checks, nonblank content checks and distinct-example
checks. Small example sets produce a warning; validation is not a claim of model
quality or GPU readiness.

Proposing an edit does not write anything. tt asks for a decision right after the
answer; pressing `Esc` leaves the edit pending, and `/spec diff` then shows it again
until you run `/approve` or `/reject`. Approval revalidates the workspace,
parent directory, current file bytes and proposed result, acquires the spec's
writer lock and atomically replaces the file. `/reject` leaves it unchanged.
If the file changes after review, prepare a fresh edit. A saved edit invalidates
any previously prepared pipeline preview for the old spec.

Secure agent edits currently require Linux filesystem handles. Reads work on
other supported CLI platforms; edit the JSON with your editor there. Spec reads
and edits are bounded to 200 KB. Large model-facing proposals may hit the
agent's existing smaller review budget; split the request or use your editor.

Revision records live beside the spec under `.tuned-tensor/spec-history/` and
contain before/after snapshots and hashes. They can contain your training
examples. They use private permissions. History records changes made through
this edit workflow; it is not a file watcher or a complete history of external
editor changes. A `prepared` record without an `applied` record is an incomplete
journal entry: inspect the current file and its hash before attempting another
edit. A crashed writer can leave `.tunedtensor-spec.lock`; after confirming no
TT writer is still running, remove that lock manually. The lock coordinates TT
writers; avoid concurrent external editor saves during approval.

## Execute the saved recipe

```bash
tt spec validate
tt pipeline run --spec tunedtensor.json --dry-run
tt pipeline run --spec tunedtensor.json
```

The pipeline uses the optional `pipeline` section or derives from the current spec. An adjacent
`tunedtensor.pipeline.json` is no longer loaded implicitly. To select an advanced
recipe explicitly, pass `--file`; a missing explicit recipe or `--spec` file fails. Foundation
training parameters in an explicit recipe must agree with the spec, including
in previews and the runtime's own execution guard. Change the spec and regenerate
the recipe when they disagree. Explicit recipes may still select supported
stages; `--only` and `--skip` remain available.

CLI planning, validation, execution and agent pipeline proposals share
`pipelineForRunInput` in `src/pipeline.ts`. It uses the same
`validateBehaviorSpec` rules as spec review and editing, defined beside the
runtime parser in `src/local-runtime/local-project.ts`. The edit module only
owns workspace access, patches and revision history.

The command reads one spec snapshot for planning, hardware warnings and execution. Plan/dry-run
JSON and final result JSON identify its path and SHA-256. The spec's compiled
instructions and examples feed training and task evaluation; the independently
configured general-regression suite keeps its own prompt. Provider choice and
GPU placement is configured in `runtime.gpu` in the spec. Model-provider choice
remains in agent configuration. Evaluation policy belongs in `evaluation`;
artifact/store locations and model paths belong in `runtime`. All relative paths
resolve beside the spec. New projects default to `.tuned-tensor/artifacts` and
`.tuned-tensor/store` beside it (unless `TT_LOCAL_HOME` overrides the store).
Foundation supports `runtime.artifactRoot` and `runtime.gpu`; its evaluation
and training settings remain under `foundation`.

`dataset_prebuilt.huggingface` names a Hugging Face dataset repo, an optional
pinned `revision` and optional `columns` (`input`/`output` field names, or
`messages` for a chat column). Its split paths are then `.jsonl` or `.parquet`
files inside that repo; Parquet requires `columns`. `tt datasets prefetch`
downloads them (the agent's `prepare_download` runs it after approval), and `tt pipeline run` downloads them automatically if they are missing.
`prepare_download` and `--repo` also download sources the spec does not name yet;
adopt them with a spec edit afterwards. Spec downloads and the first real run
write `tunedtensor.lock.json` beside the spec, which pins the dataset and
base-model commit and file digests; later runs stop when they disagree with it.
Runs record the resolved commit and file digests in the report. See
[Train on a Hugging Face dataset](datasets.md#train-on-a-hugging-face-dataset).

In the agent, ask which datasets are downloaded, then ask to use one in the
spec. `list_local_datasets` finds TT's local download records;
`inspect_local_dataset` reads actual cached columns and a bounded sample.
The agent can then prepare a `dataset_prebuilt` edit with the exact revision,
training and held-out filenames, and column mapping, without asking you to
paste a manifest or run a schema command. The edit still requires approval.
Inline examples remain in the spec but are not automatically added to prebuilt
training data. A training-only download needs a distinct evaluation split.

Only `tunedtensor.json` is required. `tt pipeline init --spec tunedtensor.json`
embeds an advanced recipe when needed; omit this step to keep automatic derivation.
An explicit `--file` cannot override a conflicting embedded recipe.

For existing projects, run `tt pipeline migrate --spec tunedtensor.json` to
consolidate adjacent pipeline and runner files. It validates the result first,
keeps exclusive `.bak` copies, and preserves resolved paths and the old store
location. Conflicting sources, enabled legacy `dryRun`, or unsupported foundation
runner settings require reconciliation first. Existing `.bak` files are never
overwritten. Avoid concurrent edits during migration. Legacy runner files remain
readable with a warning, but cannot coexist with inline runtime/evaluation settings.
A legacy adjacent pipeline is used only with explicit `--file` or after migration.

Runs write generated `resolved-workflow.json` snapshots for diagnosis and
reproducibility; these are outputs, not additional user-authored configuration.


Agent `/approve` for a pipeline still runs a preview only. Real training uses
the direct command above. The spec is the behavior recipe; approval of a spec
edit is not approval to launch training.

## Splitting an unsplit dataset

Keep the reusable master dataset as one chat JSONL file. For a downloaded
Hugging Face chat dataset, `inspect_local_dataset` returns a pinned `split_source`
(`hf://datasets/org/repo@<commit>/data.jsonl`). The inspection and split tools
accept that reference directly, verifying the recorded checksum without copying
or downloading the master again. Outputs still go into a new workspace directory.
The CLI accepts the same reference in place of `data.jsonl` below.

Ask the agent:

> Split data.jsonl into 80% training and 20% validation, using seed 123.
> Balance metadata.category, save to split-123, and use the files in my spec.

The agent validates the file, previews counts, and asks for approval to create
new split files. It then reads the spec and proposes a separate
`dataset_prebuilt` edit using the recorded output paths. Training remains a
separate step: the agent can preview a dry-run; actual training uses
`tt pipeline run --spec tunedtensor.json`.

The same operation is available without an agent or account:

```sh
tt datasets inspect data.jsonl
tt datasets split data.jsonl --output split-123 \
  --train 0.8 --validation 0.2 --test 0 --seed 123 \
  --stratify-by metadata.category --dry-run
# Remove --dry-run to create the reviewed files.
```

Defaults are 80/10/10 with seed `42`. `--method ordered` assigns groups by source
order instead of seeded random membership. Records retain their source order
within each output; the seed controls membership, not training batch order.
`--group-by group_id` keeps related examples together; without it, normalized
user prompts define groups. Repeated prompts cannot cross splits, including
when using a custom grouping field. Groups containing repeated prompts stay in
training: TT requires unique prompts within each evaluation split. The preview
and manifest report these rows as `training_only_rows`. Ratios are approximate at group boundaries;
requested nonzero splits must contain examples. `--stratify-by` accepts a scalar
field (including dotted metadata paths), and each group must belong to one
stratum. This is not a near-duplicate detector or a time-series split engine.

Inputs must use an optional system message, one user message, and one assistant
answer per row. Metadata is preserved. During adapter training, rows without a
system message receive the current spec’s compiled system prompt, guidelines and
constraints in the run artifact. An explicit system message must match those
instructions; it is never silently replaced. Master and split files stay unchanged. Paths must be inside the current
workspace without symlinks; the output directory must be new, and its parent
must exist. The source and spec remain unchanged by the splitter. A manifest
records the source checksum, options, counts, and relative `dataset_prebuilt`
paths. A prepared agent action refuses a source changed since review.

Source split labels are metadata only. Random/ordered splitting does not enforce
original benchmark holdouts; preserve those holdouts separately when reporting
results against the original benchmark. Never shuffle a published test set into
training and still describe the result as that benchmark's evaluation.

Inspection and splitting stream source records, but the existing adapter training
loader still materializes complete split files and compiled JSONL in memory.
Splitting a multi-gigabyte master does not remove that training-loader limit.
Do not treat a successful split preview as proof that an arbitrarily large split
can train; streaming training ingestion or bounded dataset selection is separate
work. Use `tt validate` on the saved spec to validate the actual training inputs.

## Task acceptance and conversational model use

Adapter specs can set `evaluation.taskQuality` before training. The report records
the criteria; agent activation and serving require passing task and general
regression checks, an unchanged policy, and verified artifacts. The agent can
inspect local datasets and completed runs directly, then prepare activation,
serving, stopping and rollback. See [model quality](local-runtime/model-quality.md)
for policy fields, lifecycle behavior and limits.
