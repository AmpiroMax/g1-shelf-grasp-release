"""Plot the three-neighbor PPO evaluations exported by export_milestones.py."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


PRODUCTS = {
    "cola": "Coca-Cola",
    "nutella": "Nutella",
    "barilla": "Barilla",
    "milk": "Молоко",
    "havregryn": "HavreGryn",
    "oreo": "Oreo · исходный прогон",
}


def plot(entries, output):
    figure, axes = plt.subplots(2, 3, figsize=(10.5, 5.1), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.09, right=0.985, wspace=0.13, hspace=0.34, bottom=0.22, top=0.92)
    max_updates = max(entry["actual_updates"] for entry in entries)
    for (product, label), axis in zip(PRODUCTS.items(), axes.flat, strict=True):
        series = sorted((entry for entry in entries if entry["product"] == product),
                        key=lambda entry: entry["actual_updates"])
        updates = [entry["actual_updates"] for entry in series]
        axis.plot(updates, [entry["counts"]["hold10"] for entry in series], color="#226eb2",
                  linewidth=2, marker="o", markersize=5, label="Удержание 10 тактов")
        axis.plot(updates, [entry["counts"]["clean_hold10"] for entry in series], color="#9c481c",
                  linewidth=1.6, linestyle="--", marker="s", markersize=4, markerfacecolor="white",
                  label="Удержание без нарушения допуска соседей")
        axis.set_title(label, fontsize=11, loc="left", pad=6, fontweight="bold")
        axis.set_xlim(350, max_updates + 120)
        axis.set_ylim(-2.5, 55)
        axis.xaxis.set_major_locator(MultipleLocator(500))
        axis.set_yticks([0, 15, 30, 45, 55])
        axis.tick_params(axis="both", length=0, labelsize=8, pad=5)
        axis.grid(axis="y", color="#e0e5eb", linewidth=0.75)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_color("#d0d7df")
    figure.supxlabel("Фактические обновления PPO", y=0.11, fontsize=10)
    figure.supylabel("Успехи из 55 попыток", x=0.027, fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=2,
                  frameon=False, fontsize=9)
    figure.savefig(output, dpi=170, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.snapshot.read_text())["evaluations"], args.output)
