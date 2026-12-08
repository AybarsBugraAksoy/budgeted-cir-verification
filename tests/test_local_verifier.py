"""Direct driver contract tests; real GPU inference is a separate smoke test."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_local_verifier.py"
SPEC = importlib.util.spec_from_file_location("run_local_verifier", SCRIPT)
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


class BoundaryTokenizer:
    def __init__(self, split=False, merge=False, wrong_decode=False):
        self.split = split
        self.merge = merge
        self.wrong_decode = wrong_decode

    def encode(self, text, add_special_tokens):
        if text in ("True", "False"):
            if self.split:
                return [10, 11]
            return [10 if text == "True" else 11]
        if text.endswith("True") or text.endswith("False"):
            label = "True" if text.endswith("True") else "False"
            prefix = text[:-len(label)]
            return self.encode(prefix, False) + ([99] if self.merge else self.encode(label, False))
        return [ord(x) for x in text]

    def decode(self, ids, skip_special_tokens):
        if self.wrong_decode:
            return " True"
        return "True" if ids == [10] else "False"


def fixture(path):
    instruction = "Remove waves from the hair."
    candidates = [f"c{i}" for i in range(20)]
    return {"query_id": "q0", "intent_id": "i0", "reference_group": "r0",
            "instruction": instruction, "rewrites": ["Make the hair nonwavy.", "Take away the hair waves."],
            "reference_image": str(path), "candidate_images": {x: str(path) for x in candidates},
            "candidate_ids": candidates, "positives": ["c0"], "negatives": ["c1"],
            "rewrite_provenance": {"source_query_id": "q0",
                "source_instruction_sha256": driver.digest(instruction.encode()),
                "generator_id": "test_fixture", "benchmark_paraphrases_used": False}}


class LocalVerifierTests(unittest.TestCase):
    def test_label_ids_must_be_single_exact_tokens_at_actual_boundary(self):
        self.assertEqual(driver.answer_token_ids(BoundaryTokenizer(), "assistant\n"), {"True": 10, "False": 11})
        for tokenizer in (BoundaryTokenizer(split=True), BoundaryTokenizer(merge=True),
                          BoundaryTokenizer(wrong_decode=True)):
            with self.assertRaises(ValueError):
                driver.answer_token_ids(tokenizer, "assistant\n")

    def test_rewrite_parser_rejects_missing_extra_and_duplicated_strings(self):
        result = driver.parse_rewrites('```json\n{"rewrites":["Make this green.","Recolor this green."]}\n```', "Turn this green.")
        self.assertEqual(len(result), 2)
        for raw in ('{"rewrites":["x"]}', '{"rewrites":["x","x"]}',
                    '{"rewrites":["x","y"],"explanation":"z"}',
                    'Here are rewrites: {"rewrites":["x","y"]}'):
            with self.assertRaises(ValueError):
                driver.parse_rewrites(raw, "original")

    def test_custom_rewrite_prompt_is_exact_and_gets_only_current_instruction(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "prompt.txt"
            custom = "Preserve bindings and quantifiers exactly.\n"
            path.write_text(custom)
            self.assertEqual(driver.read_rewrite_system(path), custom)
            messages = driver.rewrite_messages("Modify this item.", driver.read_rewrite_system(path))
            self.assertEqual(messages, [{"role": "system", "content": custom},
                                       {"role": "user", "content": "Original instruction: Modify this item."}])
            self.assertEqual(driver.read_rewrite_system(None), driver.REWRITE_SYSTEM)
            path.write_text(" \n")
            with self.assertRaises(ValueError):
                driver.read_rewrite_system(path)

    def test_anchor_gate_preserves_binding_and_ambiguous_design_without_added_scope(self):
        source = "Make this the same design shown in the image."
        constraints = driver.source_anchor_constraints(source)
        violations = driver.anchor_violations(["Create a pattern for every part.",
                                              "Keep this the same design in the reference image."], constraints)
        self.assertIn("rewrite_1:missing_exact_token:this", violations)
        self.assertIn("rewrite_1:missing_exact_token:same", violations)
        self.assertIn("rewrite_1:missing_exact_token:design", violations)
        self.assertIn("rewrite_1:missing_image_reference_binding", violations)
        self.assertIn("rewrite_1:introduced_quantifier:every", violations)
        self.assertIn("rewrite_1:introduced_pattern_interpretation", violations)
        self.assertFalse(any(x.startswith("rewrite_2:") for x in violations))

    def test_anchor_gate_scope_exceptions_and_retry_feedback_are_source_only(self):
        constraints = driver.source_anchor_constraints("Change these pictured objects all over.")
        self.assertNotIn("all", constraints["forbidden_new_quantifiers"])
        self.assertNotIn("entire", constraints["forbidden_new_quantifiers"])
        self.assertIn("each", constraints["forbidden_new_quantifiers"])
        messages = driver.rewrite_messages("Change these pictured objects all over.", "system", constraints,
                                           ["rewrite_1:missing_exact_token:these"])
        self.assertIn("required_exact_tokens", messages[1]["content"])
        self.assertIn("rewrite_1:missing_exact_token:these", messages[1]["content"])
        self.assertEqual(driver.anchor_violations([
            "Change these objects in the image all over.",
            "Modify these pictured objects across the entire surface."], constraints), [])

    def test_prepared_inputs_require_local_frozen_images_and_original_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "image.png"
            Image.new("RGB", (3, 4), "red").save(image)
            source = root / "input.jsonl"
            item = fixture(image)
            source.write_text(json.dumps(item) + "\n")
            prepared = driver.read_inputs(source, True)
            manifest = driver.image_manifest(prepared)
            self.assertEqual(manifest[str(image)]["dimensions"], [3, 4])
            self.assertEqual(manifest[str(image)]["sha256"], driver.digest(image.read_bytes()))
            item["rewrite_provenance"]["source_instruction_sha256"] = "wrong"
            source.write_text(json.dumps(item) + "\n")
            with self.assertRaises(ValueError):
                driver.read_inputs(source, True)
            with self.assertRaises(ValueError):
                driver.local_image("https://example.invalid/image.jpg", root)

    def test_generation_inputs_can_have_empty_rewrites_but_scoring_cannot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "image.png"
            Image.new("RGB", (1, 1), "red").save(image)
            item = fixture(image)
            item["rewrites"] = []
            source = root / "input.jsonl"
            source.write_text(json.dumps(item) + "\n")
            self.assertEqual(len(driver.read_inputs(source, False)), 1)
            with self.assertRaises(ValueError):
                driver.read_inputs(source, True)

    def test_score_journal_requires_exact_provenance_unique_keys_and_logits(self):
        with tempfile.TemporaryDirectory() as temporary:
            journal = Path(temporary) / "journal.jsonl"
            row = {"run_fingerprint": "run", "query_id": "q", "candidate_id": "c", "view_index": 0,
                   "result": {"score": .5, "true_logit": 1., "false_logit": 1.}}
            driver.append_jsonl(journal, row)
            self.assertEqual(len(driver.load_journal(journal, "run", False)), 1)
            with self.assertRaises(ValueError):
                driver.load_journal(journal, "other_run", False)
            driver.append_jsonl(journal, row)
            with self.assertRaises(ValueError):
                driver.load_journal(journal, "run", False)
            row["result"]["score"] = .9
            journal.write_text(json.dumps(row) + "\n")
            with self.assertRaises(ValueError):
                driver.load_journal(journal, "run", False)

    def test_only_complete_sixty_judgment_inputs_enter_replay_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "image.png"
            Image.new("RGB", (1, 1), "red").save(image)
            source = root / "input.jsonl"
            source.write_text(json.dumps(fixture(image)) + "\n")
            records = driver.read_inputs(source, True)
            rows = {("q0", f"c{i}", view): {"result": {"score": (i+view)/30}}
                    for i in range(20) for view in range(3)}
            output = root / "cache.jsonl"
            omitted = rows.pop(("q0", "c0", 0))
            self.assertEqual(driver.score_cache(records, rows, output, "run"), 0)
            rows[("q0", "c0", 0)] = omitted
            self.assertEqual(driver.score_cache(records, rows, output, "run"), 1)
            result = json.loads(output.read_text())
            self.assertEqual(result["scores"][3], [3/30, 4/30, 5/30])


if __name__ == "__main__":
    unittest.main()
