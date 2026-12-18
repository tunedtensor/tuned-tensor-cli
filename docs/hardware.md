# Hardware and platform support

`tt hardware` always inspects the machine running the CLI. When `runtime.gpu`
is configured, `tt doctor tunedtensor.json` checks the remote AWS runtime
instead, so a laptop without a GPU can still train there. See
[AWS GPU setup](local-runtime/aws-gpu.md).

The `/system` panel covers specs/datasets, decision training,
LLM fine-tuning, training from scratch, and serving even before a spec exists.
Decision training can use CPU or Apple MPS; the other training paths currently
require CUDA locally or a configured AWS GPU. A missing NVIDIA GPU does not
prevent spec creation or dataset preparation. Use `/system` for readiness, reasons and next steps.

Guidance distinguishes **Ready**, **Needs setup**, **Limited resources**,
**Remote GPU**, **Needs verification**, and **Unsupported runtime**. On-demand
usage sampling does not install Python dependencies. `tt hardware` explicitly
checks the locked adapter and decision runtimes separately, including MPS
availability; it may install those runtimes on first use. It does not download
models or certify their fit. Old snapshots without a decision probe show
"Needs verification" until refreshed.

| Platform | Decision training | LLM / foundation training | Packaged LLM serving |
| --- | --- | --- | --- |
| Linux x64 / ARM64 | CPU; CUDA when available | NVIDIA CUDA, subject to memory and runtime checks | Linux + NVIDIA CUDA; separate runtime |
| Apple Silicon macOS | CPU / MPS after runtime checks | Remote AWS GPU | Remote Linux/CUDA host |
| Native Windows x64 | CPU path; end-to-end training not yet certified | Not certified natively; check a Linux/WSL2 environment or use AWS | Linux/CUDA host |
| Intel macOS / Windows ARM64 | No compatible wheels in the current lockfiles | Remote AWS GPU | Remote Linux/CUDA host |

The native Windows CI job verifies installation, PowerShell CLI commands,
pipeline previews, hardware discovery and displayed guidance, not model training.
Agent-approved spec creation, editing and history work on native Windows and Linux.
AWS transport/background training should run inside WSL2/Linux. See
[Windows limitations](windows.md#native-cli-scope).
WSL is assessed as its own Linux environment. AMD/Intel GPU
acceleration is not enabled by the packaged CUDA runtime. Decision resource
warnings use conservative advisory thresholds (8 GiB available working memory,
6 GiB free model-cache disk, 4 CPU cores); they are not measured model minima.
Batch size, sequence length, training mode and other running applications matter.
CPU evaluation does not imply that `tt serve` can run on CPU. Agent chat still
needs a model provider; local data commands do not.

## Training and evaluation memory limits

The bundled PyTorch workers check memory on the machine running the job.
Look for `[memory]` in the stage log to see available RAM, the CUDA allocator
limit, estimated peak usage and any batch reduction.

On integrated CUDA hardware such as DGX Spark, the CPU and GPU share RAM.
TT targets a reserve of 20% of physical RAM, up to 24 GiB. It caps the
PyTorch allocator using the smaller of available RAM and free GPU memory,
after subtracting the reserve and a CUDA margin of 5% (up to 4 GiB).
A stricter existing allocator limit wins. Discrete GPUs have separate budgets.
Linux workers use `MemAvailable` and exclude swap. Other systems use host
memory checks when the runtime provides psutil.

TT checks standard local adapter weight headers before loading and estimates
batch memory from model dimensions, trainable parameters and token counts.
When possible, workers shrink physical batches and accumulate gradients to
preserve the requested examples per optimizer update. Throughput and floating
point results can change. Estimates vary with model architecture and input.
A worker can still fail if one example is too large.

Workers check headroom between batches. A sustained drop below one quarter
of the reserve triggers an emergency exit of the worker (code 75). This can
lose progress since the last complete checkpoint. Other programs and allocations
outside PyTorch can still exhaust RAM. These limits apply to the bundled workers.
Separate scripts and the vLLM server manage their own memory.

### Recovering an interrupted run

Free memory on the training host, then run
`tt pipeline run --spec tunedtensor.json --resume <run-directory>` with the
original inputs. Use the run directory containing `request.json` for adapters.
Standard supervised adapter training saves after the first optimizer step and
every 50 steps, keeping two checkpoints per matching configuration under
`recovery/`. Changed worker code, training data, precision or physical batch
settings can require fresh training. Adapter evaluation reuses complete batches
with matching identities. Foundation pretraining saves after the first step
and on its configured schedule. Other interrupted stages may restart from
the beginning. Decision runs require a new output directory.
