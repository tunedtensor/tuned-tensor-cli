"""Map a local mail export to redacted JSONL for TT. Only this example knows the source schema."""
import argparse
import json
import os
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path

QUOTE = re.compile(r"(?im)^\s*(?:>+|on .{1,300}wrote\s*:|(?:-\s*){2,}(?:original message|forwarded message)|--\s*$)|(?:-\s*){3,}original message")
HEADER = re.compile(r"(?im)^\s*(?:from|to|cc|bcc|reply-to|message-id|received|return-path|sent)\s*:.*$")
PREFIX = re.compile(r"(?i)^(?:(?:re|fw|fwd)\s*:\s*)+")


def clean(value):
    value = unicodedata.normalize("NFKC", value).replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[\u200b-\u200f\ufeff]", "", value)
    return HEADER.sub("", QUOTE.split(value, maxsplit=1)[0])


def convert(row, labelled):
    if "subject" in row:
        subject, body = row["subject"], row["body"]
        if labelled:
            label = row["triage"]
    else:
        match = re.search(r"(?ms)^Subject:[ \t]*(.*?)\r?\nBody:[ \t]*(.*)$", row["input"])
        if not match:
            raise ValueError
        subject, body = match.groups()
        if labelled:
            label = json.loads(row["output"])["triage"]
    result = {"Subject": clean(subject), "Body": clean(body)}
    if labelled:
        result.update(output=label, thread=row.get("thread_id"),
                      topic=PREFIX.sub("", " ".join(subject.split())).strip().casefold())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--unlabelled", action="store_true")
    parser.add_argument("--pii-model", type=Path, required=True)
    parser.add_argument("--tt", default="tt", help="Path to the TT executable")
    args = parser.parse_args()
    os.umask(0o077)
    template = json.loads(Path(__file__).with_name("template.json").read_text(encoding="utf-8"))
    labels = template["decision"]["criteria"]
    with tempfile.TemporaryDirectory() as tmp:
        fields, masked = Path(tmp) / "fields.jsonl", Path(tmp) / "masked.jsonl"
        keys = []
        with args.source.open(encoding="utf-8-sig") as src, fields.open("x", encoding="utf-8") as dst:
            for number, line in enumerate(src, 1):
                if not line.strip():
                    continue
                try:
                    row = convert(json.loads(line), not args.unlabelled)
                    if not args.unlabelled:
                        if row["output"] not in labels or type(row["thread"]) not in (type(None), int, str):
                            raise ValueError
                    dst.write(json.dumps({k: row.pop(k) for k in ("Subject", "Body")}) + "\n")
                    keys.append(row)
                except (KeyError, TypeError, ValueError, AttributeError):
                    raise SystemExit(f"Malformed message on line {number}") from None

        subprocess.run([args.tt, "datasets", "redact", str(fields), "--fields", "Subject,Body",
                        "--pii-model", str(args.pii_model), "--output", str(masked)], check=True)
        # TT preserves order and cardinality. Never export original subjects or thread IDs.
        aliases = {}
        with masked.open(encoding="utf-8") as src, args.destination.open("x", encoding="utf-8") as dst:
            for line, metadata in zip(src, keys, strict=True):
                row = json.loads(line)
                if not args.unlabelled:
                    row["output"] = metadata.pop("output")
                    metadata["masked_topic"] = PREFIX.sub("", row["Subject"]).strip().casefold()
                    metadata["content"] = row["Body"].casefold()
                    for field, value in metadata.items():
                        row[field] = aliases.setdefault((field, value), len(aliases)) if value is not None and str(value).strip() else None
                dst.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
