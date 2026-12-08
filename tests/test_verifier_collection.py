"""Mock HTTP tests: no model endpoint or external network is contacted."""

import copy
import hashlib
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

from PIL import Image

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "collect_verifier_cache.py"
SPEC = importlib.util.spec_from_file_location("collect_verifier_cache", MODULE_PATH)
collector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collector)


def response(model="test/model"):
    return {"id": "mock-response", "model": model, "choices": [
        {"message": {"content": "True"}, "logprobs": {"content": [
            {"token": "True", "top_logprobs": [
                {"token": "True", "logprob": -.2, "bytes": [84, 114, 117, 101]},
                {"token": "False", "logprob": -2., "bytes": [70, 97, 108, 115, 101]}]}]}}]}


def prepared_input():
    instruction = "Make the depicted item green."
    candidates = [f"candidate-{i}" for i in range(20)]
    return {"query_id": "q0", "intent_id": "i0", "reference_group": "r0",
            "candidate_ids": candidates, "positives": [candidates[0]], "negatives": [candidates[1]],
            "instruction": instruction, "rewrites": ["Change the shown item to green.",
                                                      "Recolor this item green."],
            "reference_image": "https://example.invalid/reference.jpg",
            "candidate_images": {x: f"https://example.invalid/{x}.jpg" for x in candidates},
            "rewrite_provenance": {"source_query_id": "q0",
                "source_instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
                "generator_id": "synthetic-unit-fixture", "benchmark_paraphrases_used": False}}


class MockResponse:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


class MockSession:
    def __init__(self, fail_first=False, model="test/model"):
        self.headers = {}
        self.post_count = 0
        self.get_count = 0
        self.fail_first = fail_first
        self.model = model

    def get(self, url, timeout):
        self.get_count += 1
        return MockResponse({"data": [{"id": self.model}]})

    def post(self, url, json, timeout):
        self.post_count += 1
        data = response(self.model)
        if self.fail_first and self.post_count == 1:
            data["choices"][0]["logprobs"]["content"][0]["top_logprobs"].pop()
        return MockResponse(data)


class StrictTokenTests(unittest.TestCase):
    def test_both_exact_labels_normalize_at_one_position(self):
        result = collector.strict_binary_logprobs(response(), "test/model")
        self.assertAlmostEqual(result["score"], 1/(1+math.exp(-1.8)))

    def test_missing_label_has_no_zero_or_one_fallback(self):
        data = response()
        data["choices"][0]["logprobs"]["content"][0]["top_logprobs"].pop()
        with self.assertRaisesRegex(ValueError, "Both exact"):
            collector.strict_binary_logprobs(data, "test/model")

    def test_reject_whitespace_duplicates_and_mismatched_bytes(self):
        for mutation in ("whitespace", "duplicate", "bytes"):
            data = response()
            alternatives = data["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            if mutation == "whitespace":
                alternatives.append({"token": " True", "logprob": -3.})
            elif mutation == "duplicate":
                alternatives.append(dict(alternatives[0]))
            else:
                alternatives[0]["bytes"] = [0]
            with self.assertRaises(ValueError):
                collector.strict_binary_logprobs(data, "test/model")

    def test_reject_multiple_tokens_nonfinite_and_model_mismatch(self):
        for mutation in ("multiple", "nan", "positive", "model", "split_label"):
            data = response()
            content = data["choices"][0]["logprobs"]["content"]
            if mutation == "multiple":
                content.append(copy.deepcopy(content[0]))
            elif mutation == "nan":
                content[0]["top_logprobs"][0]["logprob"] = math.nan
            elif mutation == "positive":
                content[0]["top_logprobs"][0]["logprob"] = 1.
            elif mutation == "model":
                data["model"] = "wrong/model"
            else:
                content[0]["token"] = "Tr"
            with self.assertRaises(ValueError):
                collector.strict_binary_logprobs(data, "test/model")


class PreparedInputTests(unittest.TestCase):
    def test_input_only_rewrite_provenance_is_required(self):
        item = prepared_input()
        item["rewrite_provenance"]["benchmark_paraphrases_used"] = True
        with self.assertRaises(ValueError):
            collector.prepare_record(item, Path("."))
        item = prepared_input()
        item["instruction"] += " extra constraints"
        with self.assertRaises(ValueError):
            collector.prepare_record(item, Path("."))

    def test_local_image_gets_content_hash_and_decodable_base64(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "image.png"
            Image.new("RGB", (4, 3), "blue").save(path)
            encoded, provenance = collector.prepare_image("image.png", Path(temporary))
            self.assertTrue(encoded.startswith("data:image/png;base64,"))
            self.assertEqual(provenance["input_dimensions"], [4, 3])
            self.assertEqual(provenance["content_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_payload_orders_reference_candidate_and_single_wording(self):
        prepared = collector.prepare_record(prepared_input(), Path("."))
        payload = collector.build_payload(prepared, "candidate-0", 1, "test/model", 586)
        parts = payload["messages"][1]["content"]
        self.assertEqual(parts[1]["image_url"]["url"], prepared["reference_url"])
        self.assertEqual(parts[3]["image_url"]["url"], prepared["candidate_urls"]["candidate-0"])
        self.assertIn(prepared["wordings"][1], parts[4]["text"])
        self.assertNotIn(prepared["wordings"][0], parts[4]["text"])


class CollectionTests(unittest.TestCase):
    def test_model_listing_mismatch_prevents_any_scoring(self):
        session = MockSession(model="wrong/model")
        client = collector.VLMClient("http://127.0.0.1:8000/v1", "test/model", session=session)
        with self.assertRaises(ValueError):
            client.verify_model()
        self.assertEqual(session.post_count, 0)

    def test_collection_resumes_without_duplicate_judgments(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "cache.jsonl"
            prepared = [collector.prepare_record(prepared_input(), Path("."))]
            session = MockSession()
            client = collector.VLMClient("http://127.0.0.1:8000/v1", "test/model", session=session)
            first = collector.collect(prepared, client, output, "fixture-input-hash")
            self.assertEqual(first["complete_inputs"], 1)
            self.assertEqual(first["new_judgment_requests"], 60)
            row = json.loads(output.read_text())
            self.assertEqual(len(row["scores"]), 20)
            self.assertEqual(len(row["scores"][0]), 3)
            second = collector.collect(prepared, client, output, "fixture-input-hash")
            self.assertEqual(second["new_judgment_requests"], 0)
            self.assertEqual(session.post_count, 60)
            with self.assertRaisesRegex(ValueError, "provenance conflicts"):
                collector.collect(prepared, client, output, "changed-input-hash")
            self.assertEqual(session.post_count, 60)

    def test_failed_request_remains_missing_and_resume_repairs_only_that_key(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "cache.jsonl"
            prepared = [collector.prepare_record(prepared_input(), Path("."))]
            session = MockSession(fail_first=True)
            client = collector.VLMClient("http://127.0.0.1:8000/v1", "test/model", session=session)
            first = collector.collect(prepared, client, output, "fixture-input-hash")
            self.assertEqual(first["failed_requests_this_run"], 1)
            self.assertEqual(first["complete_inputs"], 0)
            self.assertEqual(output.read_text(), "")
            self.assertTrue(output.with_suffix(".jsonl.failures.jsonl").exists())
            second = collector.collect(prepared, client, output, "fixture-input-hash")
            self.assertEqual(second["new_judgment_requests"], 1)
            self.assertEqual(second["complete_inputs"], 1)
            self.assertEqual(session.post_count, 61)

    def test_duplicate_journal_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            journal = Path(temporary) / "judgments.jsonl"
            row = {"run_fingerprint": "run", "query_id": "q", "candidate_id": "c", "view_index": 0,
                   "result": {"score": .5, "true_logprob": -1., "false_logprob": -1.}}
            journal.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "Duplicate successful"):
                collector.load_journal(journal, "run")


if __name__ == "__main__":
    unittest.main()
