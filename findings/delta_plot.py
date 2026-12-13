"""Plot matched changes and the number of corrected/spoiled exact responses."""

import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(results, output):
    r = json.loads(results.read_text())
    train = r["source_oof"]
    val = r["source_val"]["full"]["primary"]
    labels = ("B · Ценовой ансамбль", "C · Контекст Realty")
    with plt.rc_context(
        {"svg.hashsalt": "claude-findings-avito", "svg.fonttype": "none", "font.size": 10}
    ):
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(10, 3.55), gridspec_kw={"width_ratios": [1.45, 1]}, constrained_layout=True
        )
        for t, offset, color, label in [
            (train, 0.12, "#086383", "Train OOF"),
            (val, -0.12, "#ba592b", "Grouped val"),
        ]:
            for j, n in enumerate("BC"):
                y = 1 - j + offset
                ref = t["metrics"]["A"]["macro_f1"]
                d = 100 * (t["metrics"][n]["macro_f1"] - ref)
                lo, hi = t["intervals"][n + "-A"]
                left.hlines(y, lo * 100, hi * 100, lw=2.2, color=color)
                left.scatter(d, y, color=color, s=32, label=label if j == 0 else None)
        left.axvline(0, color="#434950", ls="--", lw=1)
        left.set_yticks([1, 0], labels)
        left.set_ylim(-0.5, 1.52)
        left.set_xlabel("Изменение Macro-F1 к A, п. п.")
        left.legend(loc="lower right", frameon=False)
        left.set_title("Парные 95% интервалы", loc="left", size=12)
        for j, n in enumerate("BC"):
            z = train["metrics"][n]["verticals"]
            for field, off, color, lbl in [
                ("fixed", 0.13, "#086383", "Исправлено"),
                ("regressed", -0.13, "#9b6151", "Испорчено"),
            ]:
                count = sum(m[field] for m in z.values())
                right.barh(1 - j + off, count, height=0.21, color=color, label=lbl if j == 0 else None)
                right.text(count, 1 - j + off, " " + str(count), va="center", size=9)
        right.set_yticks([1, 0], ["B", "C"])
        right.set_ylim(-0.5, 1.52)
        right.margins(x=0.18)
        right.legend(loc="lower right", frameon=False)
        right.set_xlabel("Число train-диалогов")
        right.set_title("Изменение ответов к A", loc="left", size=12)
        for ax in (left, right):
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e5e8ea", lw=0.8)
            for edge in ("top", "right", "left"):
                ax.spines[edge].set_visible(False)
            ax.tick_params(axis="y", length=0)
        fig.savefig(output, metadata={"Date": None})
        plt.close(fig)
    if output.suffix == ".svg":
        output.write_text("\n".join(x.rstrip() for x in output.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    render(a.results, a.output)
