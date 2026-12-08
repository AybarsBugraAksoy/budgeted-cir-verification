#!/usr/bin/env python3
"""Prepare a reproducible, tiny DEVELOPMENT-only semantic feasibility screen.

Downloads one reference, two distinct annotated positives, and one annotated
negative for each of six seeded metadata families. This is a review aid and
never changes annotations, cohort eligibility or splits.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from audit_pinpoint import fetch_image


def main():
    out = Path("results/data_audit")
    families = defaultdict(list)
    with (out / "strict_manifest.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["eligible"] and row["split"] == "development":
                families[row["intent_id"]].append(row)
    ids = random.Random(586).sample(sorted(families), 6)
    image_dir = out / "semantic_images"
    image_dir.mkdir(exist_ok=True)
    selection = []
    for index, fid in enumerate(ids, 1):
        rows = sorted(families[fid], key=lambda x: x["query_id"])
        r = rows[0]
        assert r["split"] == "development" and len(rows) == 6
        selection.append({"screen_index": index, "intent_id": fid,
                          "split": "development", "reference_signature": r["reference_signature"],
                          "query_ids": [x["query_id"] for x in rows],
                          "instructions": [x["instruction"] for x in rows],
                          "sampled_positive_signatures": r["positive_candidates"][:2],
                          "sampled_negative_signature": r["negative_candidates"][0],
                          "positive_count": len(r["positive_candidates"]),
                          "negative_count": len(r["negative_candidates"])})
    signatures = sorted({sig for s in selection for sig in [s["reference_signature"],
                         *s["sampled_positive_signatures"], s["sampled_negative_signature"]]})
    assert len(signatures) <= 24
    with ThreadPoolExecutor(max_workers=4) as pool:
        downloads = list(pool.map(lambda sig: fetch_image(sig, image_dir), signatures))
    (out / "semantic_screen_downloads.json").write_text(json.dumps(downloads, indent=2) + "\n")
    for sample in selection:
        images = [sample["reference_signature"], *sample["sampled_positive_signatures"],
                  sample["sampled_negative_signature"]]
        labels = ["Reference", "Annotated positive 1", "Annotated positive 2", "Annotated hard negative"]
        fig, axes = plt.subplots(1, 4, figsize=(16, 5))
        for ax, sig, label in zip(axes, images, labels):
            path = image_dir / (sig + ".jpg")
            if path.exists():
                with Image.open(path) as im:
                    ax.imshow(im)
            ax.set_title(label + "\n" + sig[:12], fontsize=11)
            ax.axis("off")
        fig.suptitle(f"Screen {sample['screen_index']}: {sample['intent_id']} | Development only\n"
                     + sample["instructions"][0], fontsize=12)
        fig.tight_layout()
        path = out / f"semantic_screen_{sample['screen_index']}.png"
        fig.savefig(path, dpi=125, bbox_inches="tight")
        plt.close(fig)
        sample["contact_sheet"] = str(path)
    (out / "semantic_screen_selection.json").write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(selection, indent=2, ensure_ascii=False), flush=True)
    print("Decoded", sum(x["decoded"] for x in downloads), "of", len(downloads), flush=True)


if __name__ == "__main__":
    main()
