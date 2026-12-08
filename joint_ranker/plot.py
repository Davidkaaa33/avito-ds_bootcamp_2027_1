"""Plot paired macro-F1 differences from the verified research aggregate."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(results, output):
    data = json.loads(results.read_text())
    splits = (
        ("Train OOF", data["oof"], "#176388", 0.15),
        ("Val", data["val"]["published"]["primary"], "#b95424", -0.15),
    )
    variants = "BCDEF"
    labels = ["B   PairLogit", "C   B + RuBERT", "D   B + NLI", "E   B + RuBERT + NLI", "F   Переключение"]
    with plt.rc_context({"svg.hashsalt": "avito-joint-actions", "svg.fonttype": "none", "font.size": 10}):
        fig, ax = plt.subplots(figsize=(8.4, 3.5), constrained_layout=True)
        ax.axvline(0, color="#424950", lw=1, ls="--", zorder=1)
        for title, cohort, color, offset in splits:
            ref = cohort["metrics"]["A"]["macro_f1"]
            for i, variant in enumerate(variants):
                point = 100 * (cohort["metrics"][variant]["macro_f1"] - ref)
                low, high = cohort["bootstrap"]["delta_macro_intervals"][variant + "-A"]
                y = len(variants) - 1 - i + offset
                ax.hlines(y, 100 * low, 100 * high, color=color, linewidth=2)
                ax.scatter(point, y, s=37, color=color, label=title if i == 0 else None, zorder=3)
        ax.set_yticks(range(len(labels)), labels[::-1])
        ax.set_xlabel("Изменение Macro-F1 к baseline, процентные пункты")
        ax.set_ylim(-0.55, len(labels) - 0.38)
        ax.grid(axis="x", color="#e2e5e8", lw=0.7)
        for edge in ("top", "right", "left"):
            ax.spines[edge].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=10)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=2, frameon=False)
        fig.savefig(output, metadata={"Date": None})
        plt.close(fig)
    if output.suffix.lower() == ".svg":
        lines = output.read_text().splitlines()
        output.write_text("\n".join(line.rstrip() for line in lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    plot(a.results, a.output)
