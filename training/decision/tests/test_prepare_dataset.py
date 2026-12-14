import json
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prepare_dataset import mask_spans, prepare


def ticket(text, account, label="Billing"):
    return json.dumps(dict(text=text, queue=label, account=account, metadata="hidden"))


class PrepareDatasetTests(unittest.TestCase):
    def test_redact_only_selected_fields_and_keep_order(self):
        line = ticket("Call Michelle Thompson at +44 7812 123456 or a@b.example.\n"
                      "Visit https://example.org/x?p=secret\nAPI_key = incomplete", "private")
        result = prepare([line, line], mode="redact", fields=["text"], patterns=True)
        self.assertEqual(len(result["records"]), 2)
        self.assertEqual(list(result["records"][0]), ["text"])
        for value in ("Michelle", "7812", "example.org", "@b", "hidden", "incomplete", "private", "Billing"):
            self.assertNotIn(value, json.dumps(result))
        self.assertEqual(result["summary"]["redactions"]["SECRET"], 2)

    def test_group_bridge_and_redaction_collisions(self):
        lines = [ticket("ask a@b.test", "alpha"), ticket("ask c@d.test", "beta"),
                 ticket("different", "beta"), ticket("more", "alpha")]
        opts = dict(mode="prepare", fields=["text"], patterns=True, groups=["account"], label_field="queue")
        result = prepare(lines, **opts)
        self.assertEqual(result["summary"]["duplicates"], 1)
        self.assertEqual(result["summary"]["groups"], 1)
        self.assertNotIn("alpha", json.dumps(result))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            prepare(lines + [ticket("ask x@y.com", "beta", "Dev")], **opts)

    def test_no_parser_excerpts_or_missing_groups(self):
        for line in ("secret", '{"text":"secret","queue":true}', '{"text":null}'):
            with self.assertRaisesRegex(ValueError, "^Invalid fields or oversized text at line 1"):
                prepare([line], mode="prepare", fields=["text"], groups=["account"], label_field="queue")

    def test_boolean_and_ordinal_labels(self):
        for value, expected in [(False, "False"), (2, "2")]:
            result = prepare([ticket("ok", 1, value)], mode="prepare", fields=["text"], label_field="queue")
            self.assertEqual(result["records"], [{"input": "ok", "output": expected}])

    def test_prediction_preserves_order_and_unmasked_content(self):
        line = json.dumps({"title": "Ready", "details": "Phase 1\n  Done", "ignored": "hidden"})
        result = prepare([line, line], mode="predict", fields=["title", "details"])
        self.assertEqual(result["records"], [
            {"id": f"row-{i}", "input": "title: Ready\ndetails: Phase 1\n  Done"} for i in range(2)])
        with self.assertRaises(ValueError):
            prepare([ticket("", 1)], mode="predict", fields=["text"])

    def test_overlap_from_multiple_windows(self):
        counts = Counter()
        self.assertEqual(mask_spans("a secret here", [(4, 8), (2, 7), (2, 7)], counts), "a [PII] here")
        self.assertEqual(counts["PII"], 1)
