"""Run the Muse comparison against the actual Q4_K_M download using llama.cpp."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
import time

import muse_compression as muse

SLOTS = 16
CONTEXT = 4096


class Server(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.host)


def request(address, payload=None):
    connection = Server(address, timeout=900)
    try:
        if payload is None:
            connection.request("GET", "/health")
        else:
            connection.request("POST", "/completion", json.dumps(payload), {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"llama-server returned HTTP {response.status}")
        return json.loads(response.read())
    finally:
        connection.close()


@contextmanager
def server(binary, model, log):
    # A private socket prevents access from the network and other local users.
    with TemporaryDirectory() as tmp, log.open("x") as stream:
        address = str(Path(tmp) / "tt.sock")
        command = [
            str(binary), "-m", str(model), "--host", address, "--offline", "--no-webui",
            "--no-mmproj", "--no-warmup", "-ngl", "all", "-np", str(SLOTS),
            "-c", str(SLOTS * CONTEXT), "--threads-http", str(SLOTS + 2),
        ]
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
        try:
            start = time.monotonic()
            while True:
                if process.poll() is not None or time.monotonic() - start > 300:
                    raise RuntimeError(f"Could not start llama-server. See {log}")
                try:
                    if request(address).get("status") == "ok":
                        break
                except (OSError, RuntimeError, http.client.HTTPException):
                    pass
                time.sleep(0.25)
            yield address
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def predict(address, ids, limit, choices=None):
    if not ids or len(ids) + limit > CONTEXT:
        raise ValueError("Refusing to truncate a Muse prompt")
    data = {
        "prompt": ids, "n_predict": limit, "temperature": 0, "seed": 42,
        "cache_prompt": False, "return_tokens": True, "stream": False,
    }
    if choices:
        # Muse caps logits at +/-20. A common boost restricts argmax to the labels.
        data["logit_bias"] = [[token, 100.0] for token in choices]
    response = request(address, data)
    if response["truncated"] or response["tokens_evaluated"] != len(ids):
        raise ValueError("llama.cpp changed the prompt length")
    tokens = response["tokens"]
    if choices and (len(tokens) != 1 or tokens[0] not in choices):
        raise ValueError("Expected one answer label")
    return tokens


def prompt(tok, messages):
    text = muse.as_chat(tok, messages) + " to=user<|message|>"
    return tok.encode(text, add_special_tokens=False)


def score(address, tok, system, items, pool, digest):
    inputs = [
        prompt(tok, [{"role": "system", "content": system}, {"role": "user", "content": q}])
        for q, _, _ in items
    ]

    def answer(row):
        ids, (_, labels, correct) = row
        encoded = [tok.encode(label, add_special_tokens=False) for label in labels]
        if any(len(seq) != 1 for seq in encoded):
            raise ValueError("Expected single-token labels")
        choices = [seq[0] for seq in encoded]
        token = predict(address, ids, 1, choices)[0]
        return int(choices.index(token) == correct)

    answers = list(pool.map(answer, zip(inputs, items, strict=True)))
    return {
        "correct": sum(answers), "total": len(answers), "outcomes": "".join(map(str, answers)),
        "items_sha256": digest([system, items]), "max_tokens": max(map(len, inputs)),
    }


def generate(address, tok, evaluation, pool, output):
    from muse_eval import settings

    def answer(row):
        ids = prompt(tok, [{"role": "user", "content": row["prompt"]}])
        limit = settings[row["group"]][1]
        tokens = predict(address, ids, limit)
        end = next((i for i, t in enumerate(tokens) if t in (200001, 200008)), len(tokens))
        return {
            "key": row["key"], "tokens": end, "capped": end == limit,
            "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            "response": tok.decode(tokens[:end], skip_special_tokens=False),
        }

    for group, (batch, _) in settings.items():
        rows = [row for row in evaluation.cases if row["group"] == group]
        for start in range(0, len(rows), batch):
            answers = list(pool.map(answer, rows[start:start + batch]))
            with (output / f"packed-{group}-{start}.json").open("x") as file:
                json.dump(answers, file, ensure_ascii=False)
            print("GGUF", group, start + len(answers), flush=True)
    scores = evaluation.grade("packed", output)
    (output / "packed-generated.json").write_text(json.dumps(scores, indent=2) + "\n")


def evaluate(args, tok, first, second, digest):
    binary = Path(os.environ["TT_LLAMA_CPP"]) / "build/bin/llama-server"
    model = args.folder / "model.gguf"
    result = {}
    with server(binary, model, args.output / "llama-server.log") as address, ThreadPoolExecutor(SLOTS) as pool:
        for split, data in (("primary", first), ("holdout", second)):
            result[split] = {"suites": {}}
            for name, (system, items) in data.items():
                row = score(address, tok, system, items, pool, digest)
                result[split]["suites"][name] = row
                print("GGUF", split, name, row["correct"], "/", row["total"], flush=True)
                (args.output / "packed.json").write_text(json.dumps(result, indent=2) + "\n")
        if args.generated:
            generate(address, tok, args.generated, pool, args.output)
    return result
