#!/usr/bin/env python3
"""Plot the two completed within-cohort breadth comparisons, with provenance."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paths = [ROOT / f"results/{name}/analysis_summary.json"
             for name in ["breadth_development", "breadth_fresh"]]
    dev, fresh = [json.loads(p.read_text()) for p in paths]
    for path in paths:
        audit = json.loads((path.parent / "independent_audit.json").read_text())
        if audit["status"] != "PASS" or audit["analysis_summary_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("A complete matching independent result audit is required")
    datasets = [dev, fresh]
    palette = ["#267A80", "#BB6A38"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.2]})
    for j, (method, label) in enumerate([("original20", "Original20: 20 checks"), ("original50", "Original50: 50 checks")]):
        axes[0].bar([x + (j - .5) * .32 for x in range(2)],
                    [100 * data["summaries"][method]["mean_ap10"] for data in datasets],
                    width=.32, label=label, color=["#90A7B1", "#267A80"][j])
    axes[0].set_xticks([0, 1], ["Development\n36 families / 216 inputs", "Supplemental\n96 components / 96 inputs"])
    axes[0].set_ylabel("Mean AP@10 (%)")
    axes[0].set_ylim(0, 35)
    axes[0].legend(frameon=False, fontsize=9)
    comparisons = [dev["contrasts"]["original50_minus_original20"]["mean_ap10"],
                   fresh["original50_minus_original20"]["mean_ap10"]]
    for i, (row, color) in enumerate(zip(comparisons, palette)):
        lo, hi = [100 * x for x in row["ci95"]]
        point = 100 * row["difference"]
        axes[1].hlines(1 - i, lo, hi, color=color, linewidth=2)
        axes[1].plot(point, 1 - i, "o", color=color, markersize=7)
        axes[1].text(point, 1 - i + .15, f"{point:+.3f} [{lo:+.3f}, {hi:+.3f}]", ha="center", fontsize=9)
    axes[1].axvline(0, color="0.5", linewidth=1, linestyle="--")
    axes[1].set_yticks([1, 0], ["Development", "Supplemental"])
    axes[1].set_ylim(-.45, 1.55)
    axes[1].set_xlim(-4, 7)
    axes[1].set_xlabel("Original50 − original20 mean AP change (pp)")
    axes[1].set_title("Nominal paired 95% component-bootstrap intervals", fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Development breadth gain was not confirmed in the fixed supplement", fontsize=12)
    fig.text(.5, .015,
             "Within-cohort comparisons; frozen models and public labels. Supplement uses one wording per component; no fresh D50 arm.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .055, 1, .94))
    out = ROOT / "results/breadth_fresh"
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"breadth_validation.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    (out / "plot_inputs.json").write_text(json.dumps({
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "analysis_sources": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths],
        "scope": "Actual paired mean differences; cohort AP levels are not a training progression",
    }, indent=2) + "\n")
    print(out / "breadth_validation.pdf")


if __name__ == "__main__":
    main()
