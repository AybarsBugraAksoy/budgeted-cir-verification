#!/usr/bin/env python3
"""Protocol-bound query-only LinCIR retrieval for fresh supplemental AP inputs.

Reuses the unchanged gallery embedding matrix read-only. No gallery encoding,
six-wording-family assumption, Slurm submission, or verifier inference occurs.
One known development query is a compatibility check only and is never emitted
as a fresh evaluation input. All outputs belong to the NEW breadth study.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import platform
import time

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path("/leonardo_scratch/large/userexternal/aaksoy00/ee586")
SPLIT = "fresh_supplemental_ap_validation"
_spec = importlib.util.spec_from_file_location("unchanged_full_gallery_lincir", ROOT / "scripts/run_lincir_full_gallery.py")
_full = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_full)


def sha(path: Path) -> str:
    return _full.sha256(path)


def rows(path: Path) -> list[dict]:
    return list(_full.jsonl(path))


def validate(args):
    """Validate the frozen source panel without importing GPU dependencies."""
    protocol_path = args.protocol.resolve()
    digest = sha(protocol_path)
    sidecar = protocol_path.with_suffix(".sha256")
    if not sidecar.is_file() or sidecar.read_text().split()[0] != digest:
        raise ValueError("Fresh protocol digest missing or changed")
    protocol = json.loads(protocol_path.read_text())
    if (protocol.get("split") != SPLIT or protocol.get("expected_inputs") != 96
            or protocol.get("expected_reference_components") != 96 or protocol.get("top_k") != 50):
        raise ValueError("Require frozen 96-component supplemental AP protocol with top_k50")
    bound = {}
    for item in protocol.get("source_artifacts", []):
        path = Path(item["path"])
        path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
        if path in bound:
            raise ValueError("Duplicate frozen source path")
        if sha(path) != item["sha256"]:
            raise ValueError(f"Frozen source changed: {path}")
        bound[path] = item["sha256"]
    required = [
        Path(__file__), ROOT / "scripts/run_lincir_full_gallery.py",
        ROOT / "scripts/run_lincir_pilot.py", args.queries, args.selection,
        args.gallery, args.index_signatures, args.strict_manifest,
        args.cache_dir / "gallery_embeddings.npy", args.cache_dir / "gallery_signatures.txt",
        args.development_dir / "retrieval_run.json",
        args.development_dir / "query_embeddings.npz",
        args.development_dir / "retrieval_manifest.jsonl",
    ]
    for path in required:
        if path.resolve() not in bound:
            raise ValueError(f"Protocol does not bind required source: {path}")
    selected = json.loads(args.selection.read_text())
    if (selected.get("status") != "SELECTION_FIXED_BEFORE_NEW_METHOD_RETRIEVAL_OR_VERIFIER_OUTPUTS"
            or selected["manifest"]["sha256"] != sha(args.queries)
            or Path(selected["manifest"]["path"]).resolve() != args.queries.resolve()):
        raise ValueError("Fresh selection record does not bind this manifest")
    for item in selected["source_files"].values():
        if sha(Path(item["path"])) != item["sha256"]:
            raise ValueError("Selection ancestry changed")
    queries = rows(args.queries)
    if len(queries) != 96 or len({q["query_id"] for q in queries}) != 96:
        raise ValueError("Fresh inputs omitted or duplicated")
    if any(q.get("split") != SPLIT or q.get("evaluation_wordings_per_component") != 1 for q in queries):
        raise ValueError("Fresh inputs must be one-wording supplemental AP records")
    components = {q["component_id"] for q in queries}
    if len(components) != 96 or any(q["reference_group"] != q["component_id"] for q in queries):
        raise ValueError("Require one input per distinct linked reference component")
    if sorted(components) != sorted(selected["selected_component_ids"]):
        raise ValueError("Selection component identities changed")
    if sorted(q["query_id"] for q in queries) != sorted(selected["selected_query_ids"]):
        raise ValueError("Selection query identities changed")
    strict = rows(args.strict_manifest)
    seen_components = {q["component_id"] for q in strict if q.get("eligible")}
    if components & seen_components:
        raise ValueError("Fresh components overlap the old development/held-out study")
    old = json.loads((args.development_dir / "retrieval_run.json").read_text())
    matrix_path = args.cache_dir / "gallery_embeddings.npy"
    if sha(matrix_path) != old["embedding_cache"]["matrix_sha256"]:
        raise ValueError("Read-only gallery matrix differs from original frozen retrieval")
    if sha(args.gallery) != old["input_hashes"]["gallery"] or sha(args.index_signatures) != old["input_hashes"]["release_index"]:
        raise ValueError("Gallery manifest/index differs from original frozen retrieval")
    gallery, failures = _full.load_gallery(args.gallery)
    names = [r["signature"] for r in gallery]
    if len(names) != 109598 or names != (args.cache_dir / "gallery_signatures.txt").read_text().splitlines():
        raise ValueError("Cached matrix row identities differ from gallery manifest")
    if set(names) | {r["signature"] for r in failures} != set(args.index_signatures.read_text().splitlines()):
        raise ValueError("The full pinned release gallery was not attempted")
    by_sig = {r["signature"]: r for r in gallery}
    for q in queries:
        sig = q["reference_signature"]
        if sig not in by_sig or sha(Path(q["reference_image_path"])) != q["reference_image_sha256"]:
            raise ValueError("Fresh reference absent or changed")
        if q["reference_image_sha256"] != by_sig[sig]["sha256"]:
            raise ValueError("Fresh reference does not match frozen gallery bytes")
        positives, negatives = set(q["positive_candidates"]), set(q["negative_candidates"])
        if (not positives or positives & negatives or not positives.issubset(by_sig)
                or len(positives) != len(q["positive_candidates"])
                or len(negatives) != len(q["negative_candidates"])):
            raise ValueError("Fresh canonical labels overlap, duplicate, or lack available positives")
    if args.dtype != "float16":
        raise ValueError("Match the original FP16/eager retriever")
    binding = {"path": str(protocol_path), "sha256": digest}
    return protocol, binding, queries, gallery, failures, old


def run(args):
    protocol, binding, queries, gallery, failures, old = validate(args)
    if args.validate_only:
        print(json.dumps({"validated": True, "inputs": len(queries), "components": 96,
                          "split": SPLIT, "protocol": binding,
                          "model_inference_performed": False}, indent=2))
        return
    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers
    from PIL import Image
    from transformers import (CLIPImageProcessor, CLIPTokenizer,
                              CLIPVisionModelWithProjection, CLIPTextModelWithProjection)

    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("Launch query inference in an allocated CUDA GPU job")
    if torch.__version__ != old["torch"] or transformers.__version__ != old["transformers"]:
        raise ValueError("GPU library versions differ from original LinCIR retrieval")
    if torch.cuda.get_device_name(args.device) != old["gpu"]:
        raise ValueError("GPU model differs from the fixed A100 retrieval profile")
    output = args.output.resolve()
    if output.is_relative_to(args.cache_dir.resolve()) or output.is_relative_to(args.development_dir.resolve()):
        raise ValueError("Fresh output must not overwrite historical gallery/development artifacts")
    if any((output / name).exists() for name in ("retrieval.json", "retrieval_manifest.jsonl", "query_embeddings.npz", "retrieval_run.json")):
        raise FileExistsError("Fresh retrieval outputs already exist; preserve them and use a new directory")
    output.mkdir(parents=True, exist_ok=True)
    started_utc = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, total = torch.cuda.mem_get_info(args.device)
    if free < 4 * (1 << 30):
        raise RuntimeError("At least 4GiB free GPU memory is required")
    torch.cuda.set_per_process_memory_fraction(min(args.max_vram_gib * (1 << 30) / total, 1.), args.device)
    dtype = torch.float16
    clip_hash = sha(args.clip_path / "model.safetensors")
    phi_hash = sha(args.phi_path)
    if clip_hash != _full.CLIP_SHA256 or phi_hash != _full.SOURCES["phi"]["sha256"]:
        raise ValueError("Official CLIP/Phi asset checksums differ")
    Phi, encode_pseudo, revision, compatibility = _full._pilot.official_symbols(args.lincir_repo, torch, transformers)
    if (sha(args.lincir_repo / "models.py") != old["input_hashes"]["official_models"]
            or sha(args.lincir_repo / "encode_with_pseudo_tokens.py") != old["input_hashes"]["official_pseudo_encoder"]):
        raise ValueError("Official LinCIR source changed")
    processor = CLIPImageProcessor(
        crop_size={"height": 224, "width": 224}, do_center_crop=True,
        do_convert_rgb=True, do_normalize=True, do_rescale=True, do_resize=True,
        image_mean=[.48145466, .4578275, .40821073], image_std=[.26862954, .26130258, .27577711],
        resample=3, size={"shortest_edge": 224},
    )
    profile = {"clip": _full.SOURCES["clip"], "clip_sha256": clip_hash,
               "processor": processor.to_dict(), "dtype": args.dtype,
               "torch": torch.__version__, "transformers": transformers.__version__,
               "normalized_output": "float32_l2", "tf32": False}
    if _full.fingerprint(profile) != old["embedding_cache"]["encoding_key"]:
        raise ValueError("Gallery encoder profile does not match fresh query backbone/preprocessing")
    print("Loading unchanged CLIP/LinCIR and read-only gallery matrix", flush=True)
    vision = CLIPVisionModelWithProjection.from_pretrained(
        str(args.clip_path), local_files_only=True, torch_dtype=dtype,
        attn_implementation="eager").to(args.device).eval()
    text = CLIPTextModelWithProjection.from_pretrained(
        str(args.clip_path), local_files_only=True, torch_dtype=dtype,
        attn_implementation="eager").to(args.device).eval()
    tokenizer = CLIPTokenizer.from_pretrained(str(args.tokenizer_path), local_files_only=True)
    tokenizer.add_special_tokens({"additional_special_tokens": ["[$]"]})
    if (tokenizer.encode("$", add_special_tokens=False) != [259]
            or tokenizer.encode("[$]", add_special_tokens=False) != [49408]
            or tokenizer.eos_token_id != 49407 or tokenizer.model_max_length != 77):
        raise ValueError("Official tokenizer marker/EOS/context assumptions differ")
    phi = Phi(input_dim=text.config.projection_dim, hidden_dim=text.config.projection_dim * 4,
              output_dim=text.config.hidden_size, dropout=0.).to(args.device, dtype=dtype).eval()
    phi.load_state_dict(torch.load(args.phi_path, map_location="cpu", weights_only=True)["Phi"], strict=True)
    for model in (vision, text, phi):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    torch.cuda.reset_peak_memory_stats(args.device)
    matrix_path = args.cache_dir / "gallery_embeddings.npy"
    matrix = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
    if matrix.shape != (109598, 768) or matrix.dtype != np.float32:
        raise ValueError("Invalid read-only cached gallery matrix")
    # Copy to GPU; never expose a mutable view of the memory-mapped cache.
    gallery_tensor = torch.tensor(np.array(matrix, copy=True), device=args.device)
    names = np.array([r["signature"] for r in gallery])
    by_sig = {r["signature"]: r for r in gallery}
    indices = {s: i for i, s in enumerate(names.tolist())}

    def prepare_image(record):
        raw = Path(record["image_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError("Reference bytes differ from pinned gallery source")
        with Image.open(io.BytesIO(raw)) as image:
            rgb = image.convert("RGB")
        return processor(images=rgb, return_tensors="pt")["pixel_values"].to(args.device, dtype=dtype)

    def encode_query(query):
        caption = f'a photo of $ that {query["instruction"]}'
        tokens = tokenizer(caption, return_tensors="pt", padding="max_length",
                           truncation=True, max_length=77)["input_ids"].to(args.device)
        if int((tokens == 259).sum()) != 1 or int(tokens.max()) >= 49408:
            raise ValueError(f'Invalid pseudo-token marker for {query["query_id"]}')
        pixels = prepare_image(by_sig[query["reference_signature"]])
        pseudo = phi(vision(pixel_values=pixels).image_embeds)
        vector = F.normalize(encode_pseudo(text, tokens, pseudo).float(), dim=-1)
        return vector, caption, len(tokenizer(caption, truncation=False)["input_ids"]) > 77

    def retrieve(vector, reference, k):
        values = (vector @ gallery_tensor.T)[0].cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite query/gallery similarities")
        values[indices[reference]] = -np.inf
        order = np.lexsort((names, -values))[:k]
        return names[order].tolist(), [float(values[i]) for i in order]

    old_queries = rows(args.development_dir / "retrieval_manifest.jsonl")
    old_vectors = np.load(args.development_dir / "query_embeddings.npz", allow_pickle=False)
    preflight = old_queries[0]
    preflight_index = old_vectors["query_ids"].tolist().index(preflight["query_id"])
    if preflight["query_id"] in {q["query_id"] for q in queries}:
        raise ValueError("Compatibility query would contaminate supplemental outputs")
    with torch.inference_mode():
        vector, _, _ = encode_query(preflight)
        actual = vector.cpu().numpy()[0]
        expected = old_vectors["embeddings"][preflight_index]
        match = bool(np.array_equal(actual, expected))
        max_absolute = float(np.max(np.abs(actual - expected)))
        top20, _ = retrieve(vector, preflight["reference_signature"], 20)
        exact_ranking = top20 == preflight["candidate_ids"]
        compatibility_check = {
            "development_query_id": preflight["query_id"],
            "exact_query_embedding_match": match,
            "maximum_embedding_absolute_difference": max_absolute,
            "exact_original_top20_identity_order_match": exact_ranking,
            "excluded_from_fresh_outputs": True,
        }
        print("Compatibility preflight " + json.dumps(compatibility_check), flush=True)
        if not match or not exact_ranking:
            raise ValueError("Fresh query encoder does not reproduce the original development preflight exactly")
        torch.cuda.synchronize(args.device)
        setup_seconds = time.monotonic() - started
        query_started = time.monotonic()
        records, rankings, vectors, truncated = [], {}, [], []
        for i, query in enumerate(queries):
            vector, caption, is_truncated = encode_query(query)
            candidate_ids, scores = retrieve(vector, query["reference_signature"], 50)
            if len(set(candidate_ids)) != 50 or query["reference_signature"] in candidate_ids:
                raise ValueError("Incomplete or self-containing fresh shortlist")
            record = dict(query)
            record.update(
                reference_image=query["reference_image_path"],
                candidate_ids=candidate_ids,
                candidate_images={s: by_sig[s]["image_path"] for s in candidate_ids},
                positives=query["positive_candidates"], negatives=query["negative_candidates"],
                retrieval_scores=scores, query_template=caption,
                restricted_gallery=False, gallery_size=len(gallery),
                evaluation_protocol=binding,
            )
            records.append(record)
            rankings[query["query_id"]] = {"retrieved_items": candidate_ids, "cosine_scores": scores}
            vectors.append(vector.cpu().numpy()[0])
            if is_truncated:
                truncated.append(query["query_id"])
            print(json.dumps({"fresh_queries_completed": i + 1, "total": 96}), flush=True)
        torch.cuda.synchronize(args.device)
        query_seconds = time.monotonic() - query_started

    _full.dump(output / "retrieval.json", rankings)
    (output / "retrieval_manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    np.savez(output / "query_embeddings.npz", query_ids=np.array([r["query_id"] for r in queries]), embeddings=np.stack(vectors))
    # Validate ancestry again before declaring complete; never rewrite sources.
    validate(args)
    if sha(matrix_path) != old["embedding_cache"]["matrix_sha256"]:
        raise ValueError("Gallery matrix changed during fresh retrieval")
    metadata = {
        "experiment": "Frozen query-only LinCIR retrieval for fresh supplemental candidate-breadth AP validation",
        "split": SPLIT, "protocol": binding,
        "n_queries": 96, "n_reference_components": 96, "evaluation_wordings_per_component": 1,
        "native_six_wording_robustness_evaluation": False,
        "old_study_components_disjoint": True, "full_release_index_scope": True,
        "n_gallery_images": len(gallery), "n_failed_gallery_downloads": len(failures),
        "failed_gallery": failures, "top_k": 50,
        "original_public_labels_preserved": True,
        "sources": _full.SOURCES, "official_repository_revision": revision,
        "compatibility_adaptations": compatibility, "compatibility_preflight": compatibility_check,
        "query_template": "a photo of $ that {instruction}",
        "pseudo_token_id": 259, "phi_input_normalized": False,
        "final_embeddings_normalized": True, "reference_images_excluded_from_shortlists": True,
        "truncated_query_ids": truncated,
        "retrieval_profile": profile,
        "model_hashes": {"clip": clip_hash, "phi": phi_hash},
        "tokenizer_file_hashes": {p.name: sha(p) for p in sorted(args.tokenizer_path.iterdir()) if p.is_file()},
        "embedding_cache": {"matrix_path": str(matrix_path), "matrix_sha256": sha(matrix_path),
                            "read_only": True, "gallery_images_reencoded": 0},
        "selection_manifest": {"path": str(args.queries.resolve()), "sha256": sha(args.queries)},
        "selection_record": {"path": str(args.selection.resolve()), "sha256": sha(args.selection)},
        "output_hashes": {name: sha(output / name) for name in ("retrieval.json", "retrieval_manifest.jsonl", "query_embeddings.npz")},
        "script_sha256": sha(Path(__file__)),
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(args.device),
        "dtype": args.dtype, "attention": "eager", "tf32": False, "seed": 0,
        "started_utc": started_utc, "completed_utc": datetime.now(timezone.utc).isoformat(),
        "timings_seconds": {"setup_and_development_preflight": setup_seconds,
                            "fresh_queries_and_ranking": query_seconds,
                            "total": time.monotonic() - started},
        "peak_vram_bytes": torch.cuda.max_memory_allocated(args.device),
        "limitations": [
            "Fresh same-release supplemental AP inputs, not an external benchmark or native six-wording robustness study.",
            "Selected incomplete-family components and public labels are not independently human certified.",
            "Global public release metadata and released-baseline auditing preceded this new-method query reservation.",
        ],
    }
    _full.dump(output / "retrieval_run.json", metadata)
    print(json.dumps({"status": "complete", "n_queries": 96, "split": SPLIT,
                      "output": str(output), "timings_seconds": metadata["timings_seconds"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--queries", type=Path, default=ROOT / "results/breadth_fresh/selection/manifest.jsonl")
    parser.add_argument("--selection", type=Path, default=ROOT / "results/breadth_fresh/selection/selection.json")
    parser.add_argument("--strict-manifest", type=Path, default=ROOT / "results/data_audit/strict_manifest.jsonl")
    parser.add_argument("--development-dir", type=Path, default=ROOT / "results/development_full/lincir")
    parser.add_argument("--gallery", type=Path, default=ROOT / "results/full_gallery/full_gallery_manifest.jsonl")
    parser.add_argument("--index-signatures", type=Path, default=ROOT / "external/pinpoint-dataset/index_signatures.txt")
    parser.add_argument("--cache-dir", type=Path, default=SCRATCH / "full_gallery/lincir")
    parser.add_argument("--lincir-repo", type=Path, default=ROOT / "external/lincir")
    parser.add_argument("--clip-path", type=Path, default=SCRATCH / "models/lincir_clip")
    parser.add_argument("--phi-path", type=Path, default=SCRATCH / "models/lincir_phi/lincir_large.pt")
    parser.add_argument("--tokenizer-path", type=Path, default=SCRATCH / "models/lincir_tokenizer/tokenizer_2")
    parser.add_argument("--output", type=Path, default=ROOT / "results/breadth_fresh/lincir")
    parser.add_argument("--dtype", choices=["float16"], default="float16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-vram-gib", type=float, default=16.)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.max_vram_gib <= 0:
        raise ValueError("Positive GPU memory guard required")
    run(args)


if __name__ == "__main__":
    main()
