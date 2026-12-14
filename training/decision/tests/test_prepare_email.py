import json
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prepare_email import mask_spans, prepare, prediction_inputs


def email(subject, body, label="reply", thread=None):
    return json.dumps(dict(subject=subject, body=body, triage=label, thread_id=thread, cc="hidden"))


class PrepareEmailTests(unittest.TestCase):
    def test_drop_headers_quotes_identifiers_secrets_and_teacher(self):
        row = {
            "input": "teacher prompt\nSubject: Call Michelle Thompson\nBody: Hi Daniel, ask a@b.example. "
                     "Visit https://example.com/x?p=secret or call +44 7812 123456.\n"
                     "Bcc: Somebody\nAPI_key = incomplete\n> private",
            "output": json.dumps({"triage": "review", "reason": "hidden"}),
        }
        result = prepare([json.dumps(row)])
        text = json.dumps(result)
        for value in ("Michelle", "Daniel", "7812", "example.com", "a@b", "hidden", "Somebody",
                      "incomplete", "private", "teacher", "prompt"):
            self.assertNotIn(value, text)
        self.assertEqual(result["examples"][0]["output"], "review")

    def test_group_bridge_and_redaction_collisions(self):
        lines = [email("Update", "ask a@b.test", thread="alpha"),
                 email("Re: update", "ask c@d.test", thread="beta"),
                 email("New", "different", thread="beta"),
                 email("Other", "more", thread="alpha"),
                 email("Third", "more")]
        result = prepare(lines)
        self.assertEqual(result["summary"]["duplicates"], 1)
        self.assertEqual(result["summary"]["groups"], 1)
        self.assertNotIn("alpha", json.dumps(result))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            prepare(lines + [email("update", "ask x@y.com", "archive")])

    def test_no_parser_excerpts_and_empty_rows(self):
        for line in ("secret", email("abc", "secret", "unknown"), '{"input":"secret"}'):
            with self.assertRaisesRegex(ValueError, "^Invalid or oversized email at line 1$"):
                prepare([line])
        self.assertEqual(prepare([email("", "> thread")])["summary"]["empty"], 1)

    def test_prediction_retains_order_and_duplicates_without_metadata(self):
        row = json.dumps({"subject": "Status", "body": "visit http : / / private . org", "from": "hidden"})
        inputs = prediction_inputs([row, row], None)
        self.assertEqual([x["id"] for x in inputs], ["email-0", "email-1"])
        self.assertEqual(inputs[0]["input"], "Subject: Status\nBody: visit [URL]")
        self.assertEqual(set(inputs[1]), {"input", "id"})
        with self.assertRaises(ValueError):
            prediction_inputs([email("", "> only quoted text")], None)

    def test_overlap_from_multiple_windows(self):
        counts = Counter()
        self.assertEqual(mask_spans("a secret here", [(4, 8), (2, 7), (2, 7)], counts), "a [PII] here")
        self.assertEqual(counts["PII"], 1)
