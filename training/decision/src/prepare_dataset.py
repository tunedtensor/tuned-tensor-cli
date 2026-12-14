"""Select text columns from JSONL and optionally mask sensitive spans before export."""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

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

def scrub(text, counts):
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)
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


class DatasetError(ValueError):
    """Safe to display. Never include source values or parser excerpts."""


def select_rows(lines, fields, label_field=None, groups=()):
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            values = [row[key] for key in fields]
            if not all(isinstance(v, str) and len(v) <= 32000 for v in values):
                raise ValueError
            label = row[label_field] if label_field else None
            if label_field and not isinstance(label, (str, bool, int)):
                raise ValueError
            keys = []
            for key in groups:
                value = row[key]
                if value is None:
                    continue
                if type(value) not in (str, int):
                    raise ValueError
                if str(value).strip():
                    keys.append((key, str(value).strip()))
            yield values, str(label).strip() if label_field else None, keys
        except (ValueError, KeyError, TypeError, RecursionError):
            raise DatasetError(f"Invalid fields or oversized text at line {number}.") from None


def prepare(lines, *, fields, mode, folder=None, patterns=False, label_field=None, groups=()):
    counts = Counter()
    rows = list(select_rows(lines, fields, label_field, groups))
    if not rows:
        raise DatasetError("Expected at least one JSONL record.")
    texts = [text for values, _, _ in rows for text in values]
    if folder or patterns:
        texts = [scrub(t, counts) for t in texts]
    if folder:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        masked = detect([texts[i] for i in order], folder, counts)
        for i, text in zip(order, masked, strict=True):
            texts[i] = text

    summary = {
        "source_rows": len(rows), "redactions": counts,
        "detector": "piiranha+patterns" if folder else "patterns" if patterns else "none",
    }
    records = [dict(zip(fields, texts[i:i + len(fields)], strict=True))
               for i in range(0, len(texts), len(fields))]
    if mode == "redact":
        return {"records": records, "summary": summary}

    # Union before deduplication because a duplicate can connect different groups.
    parents = list(range(len(rows)))
    seen = {}
    unique = {}
    inputs = []
    empty = 0

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, (record, (_, label, keys)) in enumerate(zip(records, rows, strict=True)):
        if not any(text.strip() for text in record.values()):
            if mode == "predict":
                raise DatasetError("An input is empty after preparation.")
            empty += 1
            continue
        text = record[fields[0]] if len(fields) == 1 else "\n".join(f"{k}: {v}" for k, v in record.items())
        if mode == "predict":
            inputs.append({"id": f"row-{i}", "input": text})
            continue

        for key in groups:
            if key in record and record[key].strip():
                keys.append((key, record[key].strip().casefold()))
        identity = " ".join(text.split()).casefold()
        for key in [*keys, (None, identity)]:
            previous = seen.setdefault(key, i)
            parents[root(i)] = root(previous)
        if identity in unique:
            if unique[identity][1].lower() != label.lower():
                raise DatasetError("Conflicting labels for duplicate inputs after preparation.")
            continue
        unique[identity] = (i, label, text)

    if mode == "predict":
        return {"records": inputs, "summary": summary}
    examples = [{"input": text, "output": label, **({"group": f"g{root(i)}"} if groups else {})}
                for i, label, text in unique.values()]
    return {"records": examples, "summary": {
        **summary, "retained": len(examples), "empty": empty,
        "duplicates": len(rows) - len(examples) - empty,
        "groups": len({e["group"] for e in examples}) if groups else None,
    }}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--mode", choices=["prepare", "redact", "predict"], required=True)
    parser.add_argument("--field", action="append", required=True)
    parser.add_argument("--label-field")
    parser.add_argument("--group-by", action="append", default=[])
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--pii-model", type=Path)
    policy.add_argument("--patterns-only", action="store_true")
    args = parser.parse_args()
    if args.mode == "redact" and not (args.pii_model or args.patterns_only):
        parser.error("Redaction requires a detector or patterns.")
    if args.mode == "prepare" and not args.label_field:
        parser.error("A label field is required.")
    try:
        with args.input.open(encoding="utf-8-sig") as source:
            result = prepare(source, fields=args.field, mode=args.mode, folder=args.pii_model,
                             patterns=args.patterns_only, label_field=args.label_field, groups=args.group_by)
        with args.result.open("x", encoding="utf-8") as output:
            json.dump(result, output)
    except Exception as error:
        message = str(error) if isinstance(error, DatasetError) else "Check UTF-8 JSONL and local detector files."
        print("Dataset preparation failed. " + message, file=sys.stderr)
        sys.exit(1)
