# Quantize a tuned model

Once you have reviewed the candidate, export a separate directory on the
machine running TT. This works with local outputs returned from AWS too.
TT leaves the run, active model and serving configuration alone. You can
also ask the agent “Quantize the decision run in trial into compact, check
the holdout and tell me how many answers changed.” Review the command and
approve once. The agent shows the selected exporter and format, including
defaults, and checks that selection again before execution. If the selection
changes, request a fresh proposal.

| Input directory | Export | Use it with |
| --- | --- | --- |
| Complete TT decision run | Weight-only INT8 ONNX, tokenizer, config and saved question | `tt models predict` or Laya ONNXAgent on CPU |
| TT LoRA directory or full Transformers safetensors snapshot | Text GGUF, default Q4_K_M | llama.cpp apps and servers |
| TT foundation model and its training tokenizer | Weight-only INT8 ONNX, config and tokenizer | ONNX Runtime on CPU |

TT selects the default format from the input directory. Use `--format`
to request a specific supported format. If the choice is ambiguous or the
export fails its inference check, TT stops without publishing the bundle
or trying a different exporter. Developers can
[register and test another exporter](../testing.md#adding-a-quantization-backend).

Install `uv`. TT uses locked Python dependencies on demand. Model loading
is offline. Use trusted local checkpoints and tools. Choose a **new directory**
under an existing parent outside your inputs. Export requires enough RAM for
the full model and working copies. Allow disk space for a floating-point
intermediate, the final model and, for LoRA, a merged copy of the base.

## Verify an exported directory

Keep the output directory intact. Save logs and predictions outside it.

```sh
tt models verify compact --json
```

TT checks the model size and SHA-256, plus every required support file,
against `quantization.json`. This works offline for decision ONNX, foundation
ONNX and text GGUF. Verification needs no Python, GPU or original training
run. The manifest records the exporter in `backend`. The model's `kind`
and `format` select its reader. Checksums only establish that the files
match the manifest. Use a trusted source and assess model quality separately.

- A complete match returns `ok: true` and `integrity: "verified"`.
- Earlier unversioned exports remain verifiable if they have all required
  checksums. Missing support checksums give `integrity: "partial"`, list
  `unverified_files` and return exit code 2. Re-export from the trusted
  checkpoint to get full coverage. Prediction requires full verification.
- Changed or missing files, unexpected files, symlinks and unknown manifest
  versions fail verification. Restore a complete copy before trying again.

## Decision run

```sh
tt models quantize .tuned-tensor/decision-runs/<run-id> --output compact --check-holdout
tt models verify compact
tt models predict compact --input messages.jsonl --fields text --min-confidence 0.8
```

Pass the run root so TT can recover the training step and the exact question.
Use a JSONL row such as `{"text":"I was charged twice."}`. Omit
`--check-holdout` for a quick export with a single inference check. With the
flag, TT compares the new predictions with the recorded candidate on the
frozen holdout. Check accuracy, macro F1, changed labels and any confidence
thresholds before switching over. The comparison reports changes without
deciding whether they are acceptable.

Copy the entire output directory to the host that runs your application.
For decision bundles, `tt models predict` checks the model, question,
configuration and tokenizer against checksums in `quantization.json`.
The bundle includes your instructions and label descriptions. Review these before
sharing. Examples, individual predictions and the original weights stay out
of the bundle. For a Python service install
`python -m pip install laya==0.3.22 onnxruntime==1.32.0 transformers==5.18.0`.
Load once per worker.

```python
import json
from pathlib import Path
from laya.onnx_agent import ONNXAgent

root = Path("compact")
agent = ONNXAgent(str(root), str(root / "model.onnx"))
question = json.loads((root / "question.json").read_text(encoding="utf-8"))

def decide(text):
    return agent.predict(text, {"decision": question})["answers"]["decision"]
```

In the [self-hosted HTTP example](hosting.md), use this loader and call
`decide(body["input"])` in the handler. Keep the question server-side.

## LoRA and full text checkpoints

Build [llama.cpp](https://github.com/ggml-org/llama.cpp) once. Set
`TT_LLAMA_CPP` to the absolute path of that trusted checkout before starting
TT or the agent. TT runs its converter, quantizer and completion binary.
The revision below was tested on Linux ARM64.

```sh
git clone https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp checkout 84e908c625fb60992b4cdef8180fb12fa9b4c4bf
export TT_LLAMA_CPP="$PWD/llama.cpp"
cmake -S "$TT_LLAMA_CPP" -B "$TT_LLAMA_CPP/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$TT_LLAMA_CPP/build" --config Release -j 4 --target llama-quantize llama-completion llama-server
```

For a TT adapter use the run's `training/model` directory. TT merges the
adapter with the pinned base from the local Hugging Face cache. For a custom
cache set `HF_HOME` first. If the original base is a local directory or the
revision is missing from the cache, pass `--base /path/to/original/snapshot`.
For a standalone copy you are responsible for matching the original bytes.
For a full model pass the snapshot directory directly.

```sh
tt models quantize path/to/run/training/model --output compact-chat
tt models quantize path/to/full-snapshot --format q8_0 --output higher-precision
"$TT_LLAMA_CPP/build/bin/llama-server" -m compact-chat/model.gguf --host 127.0.0.1 --port 8080
```

Point the app at `http://127.0.0.1:8080/v1/chat/completions`. Include the
system message used during evaluation. On a cloud VM, copy the GGUF to a
compatible llama.cpp installation and keep the endpoint private or behind
your authenticated TLS proxy. TT does not upload files or provision hosts.

Formats are `q4_k_m`, `q5_k_m` and `q8_0`. Use a higher precision and retest
if your task regresses. Support depends on llama.cpp's architecture,
tokenizer and tensor shape support. Only text inference is exported, including
for multimodal bases. No vision projector, speculative head or custom model
code is required for the tested Qwen path. An export must contain quantized
tensors and pass a CPU generation check.

## Foundation

```sh
tt models quantize path/to/pretrain/output --tokenizer path/to/tokenize/output/tokenizer.json --output compact-gpt
```

Use the exact tokenizer used in training. Install `onnxruntime==1.32.0`,
`numpy` and `tokenizers`. The graph accepts int64 token IDs with dynamic
batch and sequence dimensions up to the context limit in `config.json`.
It returns logits for the full sequence. This example performs one greedy
step without a KV cache.

```python
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

tok = Tokenizer.from_file("compact-gpt/tokenizer.json")
session = ort.InferenceSession("compact-gpt/model.onnx", providers=["CPUExecutionProvider"])
ids = tok.encode("Hello").ids
logits, = session.run(["logits"], {"input_ids": np.array([ids], dtype=np.int64)})
print(tok.decode([int(logits[0, -1].argmax())]))
```

## Choosing a backend

TT writes `quantization.json` with a SHA-256 of the model file, its size,
and the original weight bytes (including the base for LoRA). Size changes
can include omitted vision weights. Tokenizers, other sidecars and runtime
memory are separate. Benchmark latency on the intended device.

- [ONNX Runtime](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
  provides calibration-free quantization and [Laya](https://pypi.org/project/laya/0.3.22/)
  supplies a compatible inference API. TT uses 8-bit blocks of 64 for
  constant matrix weights and leaves activations in floating point. The
  graph uses ONNX Runtime's MatMulNBits operator. Other ONNX engines may
  lack it. Use small models whose floating-point graph fits a single
  protobuf file (under 2 GB).
- [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)
  converts supported text models to a portable GGUF with a matching local
  server. No calibration corpus is needed for these presets.
- [TorchAO](https://github.com/pytorch/ao) is useful for PyTorch-native
  inference. [LLM Compressor](https://github.com/vllm-project/llm-compressor)
  targets optimized vLLM deployments. Those paths depend on the serving stack
  and available kernels. Neither is needed to run the exported files above.
