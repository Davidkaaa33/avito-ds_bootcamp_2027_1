"""Plot paired changes on identical validation dialogues for each calibration scheme."""

import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(source, output):
    report = json.loads(source.read_text())
    cases = [
        ("Train OOF · калибровка 20%", report["train"]),
        ("Train OOF · калибровка 30%", report["stress_calibration"]["large_calibration"]),
        ("Val · пороги из train", report["sealed"]["cohorts"]["clean"]["0"]),
        ("Val · исторические фолды", report["historical"]["full"]["primary"]),
    ]
    with plt.rc_context(
        {"svg.hashsalt": "price-validation-v1", "svg.fonttype": "none", "font.size": 10}
    ):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, sharex=True, layout="constrained")
        colors = ["#23637a", "#528798", "#b55d32", "#c68d64"]
        for ax, (candidate, base), title in zip(
            axes, [("B", "A"), ("C", "B")], ["B − A · ранжирование", "C − B · контекст Realty"]
        ):
            ax.axvline(0, color="#44494d", linestyle="--", linewidth=1)
            for i, (label, z) in enumerate(cases):
                point = 100 * (z["metrics"][candidate]["macro_f1"] - z["metrics"][base]["macro_f1"])
                lo, hi = z["intervals"][candidate + "-" + base]
                y = len(cases) - 1 - i
                ax.plot(
                    [100 * lo, 100 * hi], [y, y], color=colors[i], linewidth=2, solid_capstyle="round"
                )
                ax.scatter(point, y, s=40, color=colors[i], zorder=3)
            ax.set(
                yticks=list(range(len(cases))),
                yticklabels=[label for label, _ in reversed(cases)],
                ylim=(-0.5, 3.5),
            )
            ax.set_title(title, loc="left", size=13)
            ax.set_xlabel("Разница Macro-F1, п. п.")
            ax.grid(axis="x", color="#e4e6e8", lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)
            for edge in ("top", "right", "left"):
                ax.spines[edge].set_visible(False)
        fig.suptitle("Парные 95% интервалы по группам диалогов", fontsize=14)
        fig.savefig(output, metadata={"Date": None})
        plt.close(fig)
    if output.suffix == ".svg":
        output.write_text("\n".join(x.rstrip() for x in output.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    plot(a.results, a.output)
