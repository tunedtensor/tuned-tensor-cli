"""Read labelled local mail. Emit only scrubbed decision examples and aggregate counts."""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

LABELS = ("reply", "archive", "escalate", "ignore", "review")
RULES = [
    ("SECRET", r"(?im)^.*(?:authorization\s*:|bearer\s+|(?:password|passcode|api[ _-]?key|access[ _-]?token|secret|otp)\s*(?:[:=]|is\b)\s*\S).*?$"),
    ("SECRET", r"\b(?:sk-|ghp_|github_pat_|xox[baprs]-)[\w-]{8,}"),
    # Tokenized archives often space out every separator. Discard the
    # remainder of that line when a URL boundary cannot be recovered.
    ("URL", r"(?i)\b(?:https?\s+:|https?:\s+/|www\s+\.).*"),
    ("URL", r"(?i)\b(?:https?\s*:\s*/\s*/|www\.)\S+"),
    ("EMAIL", r"(?i)[\w.+%'-]+\s*@\s*[\w-]+(?:\.[\w-]+|[ \t]+\.[ \t]+[\w-]+)*"),
    ("EMAIL", r"@\s*\S*"),
    ("NAME", r"(?i:\b(?:hi|hello|dear|regards|sincerely|thanks|thank you)\b)[,! ]+[ \t]*[\w'-]+(?:[ \t]+[A-Z][\w'-]+)?"),
    ("NAME", r"\b[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?(?: [A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?)+\b"),
    ("NUMBER", r"(?:\+|\()?\d(?:[\s()./-]*\d){6,}"),
    ("ID", r"(?i)\b(?:iban|account|routing|ssn|tax id|passport)\s*(?:no\.?|number)?\s*[:#=]?\s*[a-z0-9-]*\d[\w-]*"),
    ("ID", r"\b[\w-]{24,}\b"),
]
QUOTE = re.compile(r"(?im)^\s*(?:>+|on .{1,300}wrote\s*:|(?:-\s*){2,}(?:original message|forwarded message)|--\s*$)|(?:-\s*){3,}original message")
HEADER = re.compile(r"(?im)^\s*(?:from|to|cc|bcc|reply-to|message-id|received|return-path|sent)\s*:.*$")
PREFIX = re.compile(r"(?i)^(?:(?:re|fw|fwd)\s*:\s*)+")


def fields(row, labelled=True):
    if not labelled:
        subject, body, label = row["subject"], row["body"], None
    elif "input" in row:
        # TT email-triage-v1. Drop the old task prompt and all teacher explanations.
        match = re.search(r"(?ms)^Subject:[ \t]*(.*?)\r?\nBody:[ \t]*(.*)$", row["input"])
        if not match:
            raise ValueError
        subject, body = match.groups()
        label = json.loads(row["output"])["triage"]
    else:
        subject, body, label = row["subject"], row["body"], row["triage"]
    thread = row.get("thread_id")
    if not all(isinstance(s, str) for s in (subject, body)) or (labelled and label not in LABELS):
        raise ValueError
    if thread is not None and (not isinstance(thread, str) or not thread.strip()):
        raise ValueError
    return subject, body, label, thread


def scrub(text, counts):
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)
    text = QUOTE.split(text, maxsplit=1)[0]
    text = HEADER.sub("", text)
    for kind, pattern in RULES:
        text, n = re.subn(pattern, f"[{kind}]", text)
        counts[kind] += n
    return " ".join(text.split())


def mask_spans(text, spans, counts):
    # Union overlapping detections from adjacent tokenizer windows.
    parts = []
    end = 0
    for start, stop in sorted(set(spans)):
        if stop <= end:
            continue
        if not parts or start > end:
            parts.extend([text[end:start], "[PII]"])
            counts["PII"] += 1
        end = stop
    return "".join(parts) + text[end:]


def detect(texts, folder, counts):
    import torch
    from transformers import AutoModelForTokenClassification, PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(folder / "tokenizer.json"), pad_token="[PAD]")
    model = AutoModelForTokenClassification.from_pretrained(
        str(folder), local_files_only=True, use_safetensors=True, trust_remote_code=False,
    ).eval()
    outside = model.config.label2id["O"]
    if "I-GIVENNAME" not in model.config.label2id or "I-SURNAME" not in model.config.label2id:
        raise ValueError("Expected Piiranha labels")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    with torch.inference_mode():
        for start in range(0, len(texts), 16):
            batch = texts[start:start + 16]
            tokens = tokenizer(batch, truncation=True, max_length=512, stride=64, padding=True,
                               return_offsets_mapping=True, return_overflowing_tokens=True, return_tensors="pt")
            indexes = tokens.pop("overflow_to_sample_mapping").tolist()
            offsets = tokens.pop("offset_mapping").tolist()
            spans = [[] for _ in batch]
            for i in range(0, len(indexes), 8):
                inputs = {k: v[i:i + 8].to(device) for k, v in tokens.items()}
                # Prefer recall for names. The detector can assign most mass to O
                # even on a salutation or a short subject with little context.
                probs = model(**inputs).logits.softmax(-1)
                names = [model.config.label2id[k] for k in ("I-GIVENNAME", "I-SURNAME")]
                labels = ((probs.argmax(-1) != outside) | (probs[..., names].sum(-1) >= 0.005)).tolist()
                for j, window in enumerate(labels, i):
                    for label, (a, b) in zip(window, offsets[j], strict=True):
                        if label and b > a:
                            text = batch[indexes[j]]
                            if not text[a:b].strip():
                                continue
                            while a > 0 and text[a-1].isalnum() and text[a].isalnum():
                                a -= 1
                            while b < len(text) and text[b].isalnum() and text[b-1].isalnum():
                                b += 1
                            spans[indexes[j]].append((a, b))
            for text, found in zip(batch, spans, strict=True):
                yield mask_spans(text, found, counts)


def redact(lines, folder, *, labelled):
    counts = Counter()
    rows = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            subject, body, label, thread = fields(json.loads(line), labelled)
            if max(len(subject), len(body)) > 32000:
                raise ValueError
            original = PREFIX.sub("", " ".join(subject.split())).strip().casefold()
            rows.append((scrub(subject, counts), scrub(body, counts), label, thread, original))
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            raise ValueError(f"Invalid or oversized email at line {number}") from None
    texts = [text for row in rows for text in row[:2]]
    if folder:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        masked = detect([texts[i] for i in order], folder, counts)
        for i, text in zip(order, masked, strict=True):
            texts[i] = text

    return rows, texts, counts


def prediction_inputs(lines, folder):
    rows, texts, _ = redact(lines, folder, labelled=False)
    inputs = []
    for i in range(len(rows)):
        subject, body = texts[2*i:2*i + 2]
        if not (subject.strip() or body.strip()):
            raise ValueError("Empty email after redaction.")
        inputs.append({"id": f"email-{i}", "input": f"Subject: {subject}\nBody: {body}"})
    if not inputs:
        raise ValueError("Empty email file.")
    return inputs


def prepare(lines, folder=None):
    rows, texts, counts = redact(lines, folder, labelled=True)
    # A duplicate can bridge two threads. Union these before dropping any rows.
    parents = list(range(len(rows)))
    seen = {}
    unique = {}
    empty = 0

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, (_, _, label, thread, original) in enumerate(rows):
        subject, body = texts[2*i:2*i + 2]
        if not (subject.strip() or body.strip()):
            empty += 1
            continue
        topic = PREFIX.sub("", subject).strip().casefold()
        content = body.casefold()
        key = (topic, content)
        for kind, value in (("thread", thread), ("original", original), ("topic", topic), ("body", content)):
            if value:
                previous = seen.setdefault((kind, value), i)
                parents[root(i)] = root(previous)
        if key in unique:
            if unique[key][1] != label:
                raise ValueError("Conflicting labels after redaction. Review the source locally.")
            continue
        unique[key] = (i, label, f"Subject: {subject}\nBody: {body}")
    examples = [{"input": text, "output": label, "group": f"g{root(i)}"} for i, label, text in unique.values()]
    return {"examples": examples, "summary": {
        "source_rows": len(rows), "retained": len(examples), "empty": empty,
        "duplicates": len(rows) - len(examples) - empty,
        "groups": len({e["group"] for e in examples}),
        "labels": Counter(e["output"] for e in examples), "redactions": counts,
        "detector": "piiranha+patterns" if folder else "patterns",
    }}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--unlabelled", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pii-model", type=Path)
    mode.add_argument("--patterns-only", action="store_true")
    args = parser.parse_args()
    try:
        with args.input.open(encoding="utf-8-sig") as source:
            result = (prediction_inputs if args.unlabelled else prepare)(source, args.pii_model)
        with args.result.open("x", encoding="utf-8") as output:
            json.dump(result, output)
    except Exception as error:
        # Never relay parser excerpts, model exceptions or input strings.
        message = str(error)
        if not (re.fullmatch(r"Invalid or oversized email at line \d+", message)
                or message.startswith("Conflicting labels after redaction.")):
            message = "Check the UTF-8 JSONL input and local detector files."
        print("Email preparation failed. " + message, file=sys.stderr)
        sys.exit(1)
