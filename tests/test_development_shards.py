"""Synthetic, temporary development-shard contracts; no model outputs inferred."""
import hashlib
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1]/"scripts"
sys.path.insert(0, str(SCRIPTS))
import prepare_development_shards as shards
import merge_development_scores as merger
import curate_development_rewrites as curator


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))


def fixture(root):
    image = root/"image.png"
    Image.new("RGB", (1, 1), "red").save(image)
    expected, actual, audited = [], [], []
    candidates = [f"candidate_{i}" for i in range(20)]
    for group in range(4):
        for wording in range(6):
            qid = f"{group*6+wording:05d}"
            base = {"query_id": qid, "intent_id": f"intent_{group}",
                    "reference_group": f"group_{group}", "component_id": f"group_{group}",
                    "reference_signature": f"reference_{group}", "instruction": f"Modify this item, wording {wording}.",
                    "positive_candidates": [f"positive_{group}"], "negative_candidates": [f"negative_{group}"],
                    "split": "development"}
            expected.append(dict(base))
            audited.append({**base, "normalized_query_id": qid, "eligible": True})
            actual.append({**base, "candidate_ids": candidates,
                           "candidate_images": {c: str(image) for c in candidates},
                           "reference_image": str(image), "positives": base["positive_candidates"],
                           "negatives": base["negative_candidates"], "restricted_gallery": False, "gallery_size": 32})
    source, queries, strict, index, provenance = [root/name for name in
        ("retrieval.jsonl", "queries.jsonl", "strict.jsonl", "index.txt", "retrieval_run.json")]
    write_rows(source, actual)
    write_rows(queries, expected)
    write_rows(strict, audited)
    index.write_text("\n".join(candidates+[f"{prefix}_{g}" for prefix in ("reference", "positive", "negative") for g in range(4)])+"\n")
    provenance.write_text(json.dumps({"full_release_index_scope": True, "restricted_gallery": False,
        "heldout_inputs_used": False, "n_queries": 24, "n_gallery_images": 32, "n_failed_gallery_downloads": 0,
        "input_hashes": {"queries": shards.sha256(queries), "release_index": shards.sha256(index)}}))
    return {"source": source, "expected_queries": queries, "strict_manifest": strict,
            "retrieval_provenance": provenance, "index_signatures": index,
            "output_dir": root/"shards", "expected_count": 24}


def completed_fixture(root):
    paths = fixture(root)
    plan = shards.prepare_shards(**paths)
    model_id, revision, prompt = "synthetic_model_for_contract_test", "a"*40, "synthetic_prompt"
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
    runtime = {"torch": "synthetic", "transformers": "synthetic", "cuda": "synthetic",
               "cudnn": 1, "gpu_name": "synthetic_no_GPU", "model_load_seconds": 1.}
    for entry in plan["shards"]:
        inputs = shards.read_rows(Path(entry["inputs"]))
        generated, raw = [], []
        for original in inputs:
            item = json.loads(json.dumps(original))
            texts = ["Rewrite A: "+item["instruction"], "Rewrite B: "+item["instruction"]]
            raw_text = json.dumps({"rewrites": texts})
            item["rewrites"] = texts
            item["rewrite_provenance"] = {"source_query_id": item["query_id"],
                "source_instruction_sha256": hashlib.sha256(item["instruction"].encode()).hexdigest(),
                "generator_id": model_id, "generator_revision": revision,
                "generator_run_fingerprint": f"generation_{entry['shard_id']}",
                "prompt_sha256": prompt_hash, "benchmark_paraphrases_used": False,
                "image_input_used": False, "raw_response_sha256": hashlib.sha256(raw_text.encode()).hexdigest()}
            generated.append(item)
            raw.append({"query_id": item["query_id"], "run_fingerprint": f"generation_{entry['shard_id']}",
                        "rewrites": texts, "raw_response": raw_text})
        genpath = Path(entry["generated_rewrites"])
        write_rows(genpath, generated)
        write_rows(genpath.with_suffix(".jsonl.judgments.jsonl"), raw)
        gen_config = {"input_sha256": shards.sha256(Path(entry["inputs"])), "mode": "generate_rewrites",
            "model_id": model_id, "model_revision": revision, "system_prompt": prompt,
            "rewrite_system_sha256": prompt_hash, "max_new_tokens": 160, "enforce_anchor_gate": False,
            "dtype": "bfloat16", "attention_implementation": "sdpa", "seed": 586,
            "script_sha256": "s"*64, "packages": {"all": "synthetic"}}
        genpath.with_suffix(".jsonl.provenance.json").write_text(json.dumps({
            "run_fingerprint": f"generation_{entry['shard_id']}", "configuration": gen_config}))
        reviewed, reviews = [], []
        for original in generated:
            item = json.loads(json.dumps(original))
            item["rewrite_provenance"]["post_edit"] = {
                "source_file_sha256": shards.sha256(genpath), "source_model_rewrites": original["rewrites"],
                "source_instruction_sha256": item["rewrite_provenance"]["source_instruction_sha256"],
                "benchmark_wordings_substituted": False, "candidate_labels_changed": False}
            reviewed.append(item)
            reviews.append({"query_id": item["query_id"], "instruction": item["instruction"],
                "source_model_rewrites": original["rewrites"], "scored_rewrites": item["rewrites"],
                "passed_for_controlled_diagnostic": True})
        reviewed_path = Path(entry["reviewed_rewrites"])
        write_rows(reviewed_path, reviewed)
        Path(entry["rewrite_review"]).write_text(json.dumps({"passed_for_diagnostic_scoring": True,
            "source_generation_sha256": shards.sha256(genpath), "source_sha256": shards.sha256(reviewed_path),
            "inputs_reviewed": len(inputs), "rewrites_reviewed": len(inputs)*2,
            "reviews": reviews, "reviewer": "synthetic contract test", "scope": "synthetic engineering fixture"}))
        scored, judgments = [], []
        run = f"score_{entry['shard_id']}"
        for item in reviewed:
            scored.append({key: item[key] for key in
                ("query_id", "intent_id", "reference_group", "candidate_ids", "positives", "negatives")})
            scored[-1].update(scores=[[.5, .5, .5]]*20, run_fingerprint=run)
            for candidate in item["candidate_ids"]:
                for view in range(3):
                    judgments.append({"query_id": item["query_id"], "candidate_id": candidate,
                        "view_index": view, "run_fingerprint": run,
                        "result": {"true_logit": 0., "false_logit": 0., "score": .5,
                            "true_logprob": -math.log(2), "false_logprob": -math.log(2),
                            "label_token_ids": {"True": 2514, "False": 4049}, "input_tokens": 1000,
                            "image_grid_thw": [[1, 32, 32], [1, 32, 32]], "top_logprobs_truncation": False}})
        cache = Path(entry["model_scores"])
        write_rows(cache, scored)
        write_rows(cache.with_suffix(".jsonl.judgments.jsonl"), judgments)
        write_rows(cache.with_suffix(".jsonl.batches.jsonl"), [{"run_fingerprint": run, "batch_size": 2,
            "gpu_forward_seconds": .1, "preprocessing_seconds": .05,
            "peak_memory_allocated_bytes": 1024, "peak_memory_reserved_bytes": 2048}
            for _ in range(len(judgments)//2)])
        cache.with_suffix(".jsonl.summary.json").write_text(json.dumps({"wall_seconds": 30., "new_judgments": len(judgments)}))
        config = {"model_id": model_id, "model_revision": revision, "model_path": "/synthetic/model",
            "system_prompt": "synthetic score prompt", "dtype": "bfloat16", "attention_implementation": "sdpa",
            "min_pixels": 200704, "max_pixels": 401408, "seed": 586, "batch_size": 2,
            "script_sha256": "s"*64, "model_files": {}, "packages": {"all": "synthetic"},
            "input_sha256": shards.sha256(reviewed_path), "mode": "score"}
        cache.with_suffix(".jsonl.provenance.json").write_text(json.dumps({
            "run_fingerprint": run, "configuration": config, "runtime": runtime}))
    return paths, plan


class DevelopmentShardTests(unittest.TestCase):
    def test_balanced_reference_groups_keep_complete_wording_families_and_resume_exactly(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = fixture(Path(temporary))
            plan = shards.prepare_shards(**paths)
            self.assertEqual([s["input_count"] for s in plan["shards"]], [6]*4)
            self.assertEqual(len({g for s in plan["shards"] for g in s["reference_groups"]}), 4)
            self.assertEqual(len({q for s in plan["shards"] for q in s["query_ids"]}), 24)
            before = {p: p.read_bytes() for p in paths["output_dir"].rglob("*") if p.is_file()}
            shards.prepare_shards(**paths)
            self.assertEqual(before, {p: p.read_bytes() for p in before})
            for entry in plan["shards"]:
                self.assertEqual(shards.sha256(Path(entry["inputs"])), entry["inputs_sha256"])
                rows = shards.read_rows(Path(entry["inputs"]))
                self.assertTrue(all(r["component_id"] == r["reference_group"] for r in rows))

    def test_incompatible_existing_inputs_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = fixture(Path(temporary))
            plan = shards.prepare_shards(**paths)
            target = Path(plan["shards"][0]["inputs"])
            target.write_text("incompatible source\n")
            with self.assertRaisesRegex(ValueError, "overwrite incompatible"):
                shards.prepare_shards(**paths)
            self.assertEqual(target.read_text(), "incompatible source\n")

    def test_heldout_restricted_duplicate_candidate_and_missing_input_are_rejected(self):
        for mutation in ("heldout", "restricted", "duplicate_candidate", "missing_query", "changed_labels"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                paths = fixture(Path(temporary))
                rows = shards.read_rows(paths["source"])
                if mutation == "heldout":
                    rows[0]["split"] = "heldout"
                elif mutation == "restricted":
                    rows[0]["restricted_gallery"] = True
                elif mutation == "duplicate_candidate":
                    rows[0]["candidate_ids"][1] = rows[0]["candidate_ids"][0]
                elif mutation == "missing_query":
                    rows.pop()
                else:
                    rows[0]["positives"] = ["new_positive"]
                write_rows(paths["source"], rows)
                with self.assertRaises(ValueError):
                    shards.prepare_shards(**paths)
                self.assertFalse(paths["output_dir"].exists())


class DevelopmentMergeTests(unittest.TestCase):
    def test_complete_reviewed_panel_merges_every_expected_judgment_key_and_preserves_groups(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths, plan = completed_fixture(root)
            result = merger.merge_shards(paths["output_dir"]/"shards.json", root/"merged.jsonl", expected_count=24)
            self.assertEqual(result["actual_judgment_count"], 24*60)
            self.assertEqual(result["reference_groups"], 4)
            merged = shards.read_rows(root/"merged.jsonl")
            self.assertEqual([r["query_id"] for r in merged], sorted(plan["query_ids"]))
            self.assertTrue(all(r["component_id"] == r["reference_group"] for r in merged))
            self.assertEqual(len(result["shards"]), 4)
            self.assertEqual(sum(s["runtime_sanity"]["successful_unique_judgments"] for s in result["shards"]), 1440)

    def test_merge_refuses_missing_judgments_profile_mismatch_and_unbound_review(self):
        for mutation in ("missing_judgment", "profile", "review_hash"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                paths, plan = completed_fixture(root)
                entry = plan["shards"][3]
                if mutation == "missing_judgment":
                    path = Path(entry["model_scores"]).with_suffix(".jsonl.judgments.jsonl")
                    write_rows(path, shards.read_rows(path)[1:])
                elif mutation == "profile":
                    path = Path(entry["model_scores"]).with_suffix(".jsonl.provenance.json")
                    value = json.loads(path.read_text())
                    value["configuration"]["max_pixels"] += 1
                    path.write_text(json.dumps(value))
                else:
                    path = Path(entry["rewrite_review"])
                    value = json.loads(path.read_text())
                    value["source_sha256"] = "wrong"
                    path.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    merger.merge_shards(paths["output_dir"]/"shards.json", root/"merged.jsonl", expected_count=24)
                self.assertFalse((root/"merged.jsonl").exists())


class DevelopmentCurationTests(unittest.TestCase):
    def setup_curation(self, root):
        paths, plan = completed_fixture(root)
        entry = plan["shards"][0]
        folder = Path(entry["inputs"]).parent
        Path(entry["model_scores"]).with_suffix(".jsonl.provenance.json").unlink()
        generated = shards.read_rows(Path(entry["generated_rewrites"]))
        decisions = {"source_generation_sha256": shards.sha256(Path(entry["generated_rewrites"])),
            "reviewer": "AI-assisted synthetic contract reviewer",
            "decisions": [{"query_id": row["query_id"], "status": "pass", "edits": [], "notes": "Synthetic review fixture"}
                          for row in generated]}
        decision_path = folder/"decisions.json"
        decision_path.write_text(json.dumps(decisions))
        return folder, generated, decisions, decision_path

    def test_documented_correction_preserves_raw_generation_inputs_and_ledger_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder, generated, decisions, path = self.setup_curation(Path(temporary))
            before_hash = shards.sha256(folder/"generated_rewrites.jsonl")
            decisions["decisions"][0].update(status="corrected", edits=[{"view_index": 1,
                "before": generated[0]["rewrites"][0], "after": "Source-preserving reviewed variant.",
                "reason": "Synthetic test of explicit correction provenance."}])
            path.write_text(json.dumps(decisions))
            ledger = curator.curate(folder, path, expected_count=6)
            self.assertEqual(shards.sha256(folder/"generated_rewrites.jsonl"), before_hash)
            self.assertEqual(ledger["rewrites_edited"], 1)
            self.assertEqual(ledger["source_sha256"], shards.sha256(folder/"reviewed_rewrites.jsonl"))
            reviewed = shards.read_rows(folder/"reviewed_rewrites.jsonl")
            self.assertEqual(reviewed[0]["rewrites"][0], "Source-preserving reviewed variant.")
            merger.preserve_inputs(shards.unique_by_id(generated), shards.unique_by_id(reviewed), "Test output")
            self.assertEqual(reviewed[0]["rewrite_provenance"]["post_edit"]["source_file_sha256"], before_hash)

    def test_stale_source_unreviewed_input_and_changed_before_wording_are_rejected(self):
        for mutation in ("stale_hash", "unreviewed", "changed_before"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                folder, generated, decisions, path = self.setup_curation(Path(temporary))
                if mutation == "stale_hash":
                    decisions["source_generation_sha256"] = "stale"
                elif mutation == "unreviewed":
                    decisions["decisions"].pop()
                else:
                    decisions["decisions"][0].update(status="corrected", edits=[{
                        "view_index": 1, "before": "different model text", "after": "revised text", "reason": "test"}])
                path.write_text(json.dumps(decisions))
                with self.assertRaises(ValueError):
                    curator.curate(folder, path, expected_count=6)

    def test_scored_inputs_cannot_be_revised_but_exact_idempotent_review_is_allowed(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder, generated, decisions, path = self.setup_curation(Path(temporary))
            curator.curate(folder, path, expected_count=6)
            (folder/"model_scores.jsonl.provenance.json").write_text("{}")
            before = (folder/"reviewed_rewrites.jsonl").read_bytes()
            curator.curate(folder, path, expected_count=6)
            decisions["decisions"][0].update(status="corrected", edits=[{
                "view_index": 1, "before": generated[0]["rewrites"][0],
                "after": "Different reviewed wording.", "reason": "test of immutable scored input"}])
            path.write_text(json.dumps(decisions))
            with self.assertRaisesRegex(ValueError, "Scoring provenance already exists"):
                curator.curate(folder, path, expected_count=6)
            self.assertEqual((folder/"reviewed_rewrites.jsonl").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
