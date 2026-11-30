# -*- coding: utf-8 -*-
"""epoch_sweep 결과를 best-epoch 기준으로 시각화합니다."""

from pathlib import Path

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader((ROOT / "experiments/epoch_sweep.csv").open(encoding="utf-8")))
curves = list(
    csv.DictReader((ROOT / "experiments/epoch_sweep_curves.csv").open(encoding="utf-8"))
)

activation_names = {
    "relu": "ReLU",
    "leaky_relu": "LeakyReLU",
    "sigmoid": "Sigmoid",
    "tanh": "Tanh",
    "linear": "Linear",
}
optimizer_names = {
    "sgd": "SGD",
    "momentum": "Momentum",
    "adam": "Adam",
    "adagrad": "AdaGrad",
}


def label(row):
    return (
        f"{activation_names.get(row['activation'], row['activation'])} · "
        f"{optimizer_names.get(row['optimizer'], row['optimizer'])} "
        f"{float(row['lr']):g} · h{row['hidden_size']} · b{row['batch_size']}"
    )


top = sorted(
    rows,
    key=lambda row: (float(row["best_test_acc"]), -float(row["best_test_loss"])),
    reverse=True,
)[:10]
values = [float(row["best_test_acc"]) for row in top]
labels = [label(row) for row in top]

fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.3, 1]})

y = list(range(len(top)))
bars = axes[0].barh(y, values, color="tab:blue", alpha=0.85)
axes[0].set_yticks(y, labels, fontsize=8)
axes[0].invert_yaxis()
axes[0].set_xlim(97.0, max(values) + 0.35)
axes[0].set_xlabel("Best test accuracy (%)")
axes[0].set_title("Best epoch per configuration")
axes[0].axvline(98.58, color="tab:orange", linestyle="--", label="previous best 98.58%")
axes[0].axvline(97.05, color="tab:gray", linestyle=":", label="baseline 97.05%")
axes[0].legend(fontsize=8)
axes[0].grid(axis="x", alpha=0.25)
for bar, row in zip(bars, top):
    axes[0].text(
        bar.get_width() + 0.02,
        bar.get_y() + bar.get_height() / 2,
        f"{float(row['best_test_acc']):.2f}% @ ep{row['best_epoch']}",
        va="center",
        fontsize=8,
    )

# Top 5 curves
for top_row in top[:5]:
    subset = [row for row in curves if row["label"] == top_row["label"]]
    if not subset:
        continue
    axes[1].plot(
        [int(row["epoch"]) for row in subset],
        [float(row["test_acc"]) for row in subset],
        marker="o",
        markersize=3,
        label=label(top_row),
    )
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Test accuracy (%)")
axes[1].set_title("Test accuracy curves (top 5 by best epoch)")
axes[1].set_ylim(90, 99)
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=7)

fig.suptitle("Epoch sweep: early peaks vs final performance", fontsize=12)
fig.tight_layout()
fig.savefig(ROOT / "experiments/plots/18_epoch_sweep_best.png", dpi=160)
print("saved experiments/plots/18_epoch_sweep_best.png")
