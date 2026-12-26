# Muse Glimmer 1.5 30B in Q4_K_M GGUF

This recipe converts the pinned Meta checkpoint to one text-only GGUF and evaluates that file with llama.cpp. The GGUF runs independently of TT. It includes the tokenizer and a text chat template for system, user and assistant messages. Vision and tool calls are outside this recipe.

## Run the comparison

We used a 128 GB NVIDIA DGX Spark on Linux. Install Node.js 22.19 or later, uv, Git, CMake, a C++ compiler and the CUDA toolkit. Allow about 150 GB of free disk space for the original checkpoint, temporary conversion and output, plus room for dependencies. Build the tested llama.cpp revision in a trusted directory.

```sh
npm install -g @tuned-tensor/cli@0.38.0
git clone https://github.com/ggml-org/llama.cpp
export TT_LLAMA_CPP="$PWD/llama.cpp"
git -C "$TT_LLAMA_CPP" checkout 84e908c625fb60992b4cdef8180fb12fa9b4c4bf
cmake -S "$TT_LLAMA_CPP" -B "$TT_LLAMA_CPP/build" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$TT_LLAMA_CPP/build" -j 4 --target llama-quantize llama-completion llama-server llama-cli
tt pipeline run --spec builtin:muse15-30b-gguf --dry-run
tt pipeline run --spec builtin:muse15-30b-gguf --output ./muse-gguf
```

Choose a fresh output directory. The first run needs internet access. TT checks the original model revision, exports directly from unquantized weights and checks that llama.cpp can load the GGUF. The recipe skips distillation.

## Try the exported file

```sh
"$TT_LLAMA_CPP/build/bin/llama-cli" -m ./muse-gguf/student/model.gguf -c 4096
```

The tokenizer and chat template travel with the GGUF. The text template uses the original model’s low reasoning setting, omits the current date and opens the direct response channel. No external prompt file is needed.

## Read the results

Compare `bf16` and `packed` under `combined` and `generated.combined` in `muse-gguf/report.json`. The first set covers two disjoint samples of 250 questions each from ARC-Challenge, WinoGrande, HellaSwag and MMLU. The second covers 128 prompts each from GSM8K, CRUXEval-O, BFCL v3 simple and IFEval.

TT runs the original text model with Transformers, then uses a private Unix socket to score the GGUF with llama-server. Both receive the same tokenized prompts. For multiple choice the server ranks only the answer labels. The 512 greedy completions use the same graders as the BF16 run, including checksum-verified IFEval code. Differences can come from quantization and the inference runtime. Sampling, hardware and software versions matter when comparing results.
