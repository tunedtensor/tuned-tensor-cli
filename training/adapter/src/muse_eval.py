"""Opt-in 512 prompt Muse evaluation. Pinned inputs, greedy decoding and local checks."""

import ast
import hashlib
import io
import json
import random
import re
import sys
import time
import urllib.request
import zipfile
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import muse_compression as m
import torch
from compression_metrics import paired
from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

PROMPTS = "561bee3f42debd33b809474596a03995fcc891548ab2e63487ad9d814271d374"
TARGETS = "9ca5ea57c265c2e99fae14b914ed3a930dabfa6657118568b29b3a2cf8b574b7"
settings = {
    "bfcl": (64, 128),
    "crux": (128, 128),
    "gsm8k": (128, 320),
    "ifeval": (128, 1024),
}


def checked(data, expected, name):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected content for {name}")
    return data


def prepare(cache, download=False):
    """Read only pinned sources. Never import anything from the writable cache."""
    import nltk
    from langdetect import DetectorFactory

    manifest = json.loads(Path(__file__).with_name("muse_eval_sources.json").read_text())
    cache.mkdir(parents=True, exist_ok=True)
    DetectorFactory.seed = 0
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        package = work / "instruction_following_eval"
        package.mkdir()
        (package / "__init__.py").touch()
        for name, spec in manifest.items():
            path = cache / name
            if path.exists():
                data = checked(path.read_bytes(), spec["sha256"], name)
            elif download:
                print("Fetching", name, flush=True)
                with urllib.request.urlopen(spec["url"], timeout=90) as response:
                    data = checked(response.read(spec["bytes"] + 1), spec["sha256"], name)
                with TemporaryDirectory(dir=cache) as staging:
                    candidate = Path(staging) / name
                    candidate.write_bytes(data)
                    candidate.replace(path)
            else:
                raise FileNotFoundError(f"Missing offline Muse input {path}")
            if name == "punkt_tab.zip":
                english = work / "tokenizers" / "punkt_tab" / "english"
                for directory in (english.parent.parent, english.parent, english):
                    directory.mkdir(mode=0o700)
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    for file in [
                        "abbrev_types.txt",
                        "collocations.tab",
                        "ortho_context.tab",
                        "sent_starters.txt",
                    ]:
                        dest = english / file
                        dest.write_bytes(z.read("punkt_tab/english/" + file))
                        dest.chmod(0o600)
            else:
                ((package if name.endswith(".py") else work) / name).write_bytes(data)
        # Import only the reviewed Google Research revision in the private directory.
        sys.path.insert(0, str(work))
        previous = nltk.data.path
        nltk.data.path = [str(work)]
        try:
            from instruction_following_eval import evaluation_lib, instructions_util

            instructions_util.nltk.word_tokenize("Check Punkt.")
            instructions_util.count_sentences("Check Punkt.")
            cases, answers = select_cases(work)
            return Evaluation(cases, answers, evaluation_lib)
        finally:
            sys.path.remove(str(work))
            nltk.data.path = previous


def select_cases(p):
    import pyarrow.parquet as pq

    def read(name):
        return [json.loads(x) for x in (p / name).read_text().splitlines()]

    def select(rows):
        return random.Random(42).sample(rows, 128)

    questions = []
    answers = {}

    def add(group, key, prompt, target):
        key = group + "/" + str(key)
        questions.append({"group": group, "key": key, "prompt": prompt})
        answers[key] = target

    for i, item in select(list(enumerate(pq.read_table(p / "gsm8k.parquet").to_pylist()))):
        add(
            "gsm8k",
            i,
            item["question"]
            + "\nShow your work briefly, then give the final numeric answer on its own line as #### <number>.",
            item["answer"].split("####")[-1].strip(),
        )
    for x in select(read("crux.jsonl")):
        add(
            "crux",
            x["id"],
            f"""What does the following Python function return for the given input? Reply with only the Python literal for the return value, no explanation or markdown.

{x["code"]}

f({x["input"]})""",
            x["output"],
        )
    gt = {r["id"]: r["ground_truth"] for r in read("bfcl-answers.jsonl")}
    for x in select(read("bfcl.jsonl")):
        assert (
            len(x["function"]) == 1
            and len(gt[x["id"]]) == 1
            and len(x["question"]) == 1
            and len(x["question"][0]) == 1
        )
        schema = json.dumps(x["function"][0], ensure_ascii=False, separators=(",", ":"))
        add(
            "bfcl",
            x["id"],
            'Choose arguments for the function below. Return a single JSON object with exactly two keys: "name" (the exact function name) and "arguments" (an object of parameter values). Omit optional parameters unless the request supplies them. Do not run the function. No markdown or explanation.\n\nFunction: '
            + schema
            + "\n\nRequest: "
            + x["question"][0][0]["content"],
            gt[x["id"]][0],
        )
    for x in select(read("ifeval.jsonl")):
        add("ifeval", x["key"], x["prompt"], x)

    payload = "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in questions)
    checked(payload.encode(), PROMPTS, "generated prompts")
    checked(
        json.dumps(answers, ensure_ascii=False).encode(),
        TARGETS,
        "generated references",
    )
    return questions, answers


def typed_equal(a, b):
    if type(a) in (int, float) and type(b) in (int, float):
        return a == b
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return a.keys() == b.keys() and all(typed_equal(a[k], b[k]) for k in a)
    if type(a) in (list, tuple):
        return len(a) == len(b) and all(typed_equal(x, y) for x, y in zip(a, b))
    return a == b


def no_duplicates(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate argument")
    return dict(pairs)


def function_match(r, gt):
    try:
        obj = json.loads(r, object_pairs_hook=no_duplicates)
    except (ValueError, RecursionError):
        return False
    if type(obj) != dict or set(obj) != {"name", "arguments"}:
        return False
    name, params = next(iter(gt.items()))
    args = obj["arguments"]
    if obj["name"] != name or type(args) != dict or args.keys() - params.keys():
        return False
    return all(any(typed_equal(args.get(k, ""), v) for v in options) for k, options in params.items())


def math_match(r, gt):
    # The last numeric answer after the delimiter, or the last number if it is missing.
    xs = re.findall(r"[-+]?\d+(?:\.\d+)?", r.split("####")[-1].replace(",", ""))
    return bool(xs) and Decimal(xs[-1]) == Decimal(gt.replace(",", ""))


def python_match(r, gt):
    if r.startswith("```") and r.endswith("```"):
        r = re.sub(r"^```(?:python|py)?\s*", "", r[:-3]).strip()
    try:
        pred = ast.literal_eval(r)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False
    return typed_equal(pred, ast.literal_eval(gt))


class Monitor(StoppingCriteria):
    def __init__(self, guard, width, t0):
        self.guard = guard
        self.width = width
        self.t0 = t0

    def __call__(self, ids, scores, **kw):
        n = ids.shape[1] - self.width
        if n == 1 or n % 64 == 0:
            self.guard.check()
            print(
                "step",
                n,
                "seconds",
                round(time.monotonic() - self.t0, 1),
                "GiB",
                round(torch.cuda.max_memory_allocated() / 2**30, 1),
                flush=True,
            )
        return torch.zeros(ids.shape[0], device=ids.device, dtype=torch.bool)


@torch.inference_mode()
def generate(model, tok, group, guard, variant, cases, root):
    batch_size, limit = settings[group]
    rows = [r for r in cases if r["group"] == group]
    prompts = [
        m.as_chat(tok, [{"role": "user", "content": r["prompt"]}]) + " to=user<|message|>" for r in rows
    ]
    all_ids = tok(prompts, add_special_tokens=False)["input_ids"]
    order = sorted(range(len(rows)), key=lambda i: len(all_ids[i]))
    eos = [200001, 200008]
    cfg = GenerationConfig(
        do_sample=False,
        eos_token_id=eos,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        max_new_tokens=limit,
        use_cache=True,
    )
    for i in range(0, len(rows), batch_size):
        outfile = root / f"{variant}-{group}-{i}.json"
        if outfile.exists():
            raise FileExistsError(outfile)
        idx = order[i : i + batch_size]
        enc = tok(
            [prompts[j] for j in idx],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to("cuda")
        width = enc.input_ids.shape[1]
        print(variant, group, i, len(idx), "width", width, "cap", limit, flush=True)
        t = time.monotonic()
        monitor = Monitor(guard, width, t)
        result = (
            model.generate(
                **enc,
                generation_config=cfg,
                stopping_criteria=StoppingCriteriaList([monitor]),
                logits_to_keep=1,
            )[:, width:]
            .cpu()
            .tolist()
        )
        outputs = []
        for j, seq in zip(idx, result):
            length = next((k for k, x in enumerate(seq) if x in eos), len(seq))
            outputs.append(
                {
                    "key": rows[j]["key"],
                    "tokens": length,
                    "capped": length == limit,
                    "prompt_sha256": hashlib.sha256(json.dumps(all_ids[j]).encode()).hexdigest(),
                    "response": tok.decode(seq[:length], skip_special_tokens=False),
                }
            )
        tmp = outfile.with_suffix(".tmp")
        tmp.write_text(json.dumps(outputs, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(outfile)
        print(
            "saved",
            outfile.name,
            "time",
            round(time.monotonic() - t, 2),
            "capped",
            sum(r["capped"] for r in outputs),
            flush=True,
        )
        m.clear()


class Evaluation:
    def __init__(self, cases, answers, evaluation_lib):
        self.cases = cases
        self.answers = answers
        self.ifeval = evaluation_lib
        self.results = {}
        self.hashes = {}

    def check(self, key, response):
        target = self.answers[key]
        group = key.split("/")[0]
        if group == "ifeval":
            example = self.ifeval.InputExample(**target)
            return self.ifeval.test_instruction_following_strict(
                example, {example.prompt: response}
            ).follow_all_instructions
        return {"bfcl": function_match, "crux": python_match, "gsm8k": math_match}[group](
            response.strip(), target
        )

    def run(self, model, tok, guard, variant, root):
        for group in settings:
            generate(model, tok, group, guard, variant, self.cases, root)
        return self.grade(variant, root)

    def grade(self, variant, root):
        random.seed(42)
        grades = {}
        for group, (batch, _) in settings.items():
            rows = [
                row
                for start in range(0, 128, batch)
                for row in json.loads((root / f"{variant}-{group}-{start}.json").read_text())
            ]
            outputs = {r["key"]: r for r in rows}
            keys = [k for k in self.answers if k.startswith(group + "/")]
            if len(rows) != 128 or len(outputs) != 128 or set(outputs) != set(keys):
                raise ValueError("Mismatched generated answers")
            hashes = [outputs[key]["prompt_sha256"] for key in keys]
            if self.hashes.setdefault(group, hashes) != hashes:
                raise ValueError("Tokenized prompts differ between variants")
            passed = [bool(self.check(k, outputs[k]["response"])) for k in keys]
            capped = [outputs[k]["capped"] for k in keys]
            grades[group] = {
                "keys": keys,
                "prompt_sha256": hashes,
                "outcomes": "".join(str(int(ok)) for ok in passed),
                "correct": sum(passed),
                "total": len(passed),
                "capped": sum(capped),
                "uncapped_correct": sum(ok and not cut for ok, cut in zip(passed, capped)),
            }
            print(
                variant,
                group,
                sum(passed),
                "/",
                len(passed),
                "capped",
                sum(capped),
                flush=True,
            )
        self.results[variant] = grades
        return grades

    def summary(self):
        def outcomes(variant, group):
            return "".join(variant[g]["outcomes"] for g in (settings if group == "combined" else [group]))

        report = {}
        for group in [*settings, "combined"]:
            base = outcomes(self.results["bf16"], group)
            scores = {}
            for name, results in self.results.items():
                seq = outcomes(results, group)
                n = seq.count("1")
                total = base.count("1")
                scores[name] = {
                    "correct": n,
                    "total": len(seq),
                    "accuracy_pct": round(100 * n / len(seq), 2),
                    "retained_pct": round(100 * n / total, 2) if total else None,
                    "vs_bf16": paired(base, seq),
                }
            report[group] = scores
        return report
