# -*- coding: utf-8 -*-
"""joint_search.csv 상위 unique 결과를 가로 bar chart로 저장합니다."""

from pathlib import Path

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader((ROOT / "experiments/joint_search.csv").open(encoding="utf-8")))


def key(row):
    return (
        row["activation"],
        row["optimizer"],
        round(float(row["lr"]), 6),
        int(row["hidden_size"]),
        int(row["batch_size"]),
        int(row["epochs"]),
        row["use_batchnorm"] == "True",
        row["use_dropout"] == "True",
        round(float(row["dropout_ratio"]), 6),
        round(float(row["weight_decay"]), 8),
    )


def label(row):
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
    activation = activation_names.get(row["activation"], row["activation"])
    optimizer = optimizer_names.get(row["optimizer"], row["optimizer"])
    parts = [
        activation,
        f"{optimizer} {float(row['lr']):g}",
        f"h{row['hidden_size']}",
        f"b{row['batch_size']}",
        f"{row['epochs']}ep",
    ]
    if row["use_batchnorm"] == "True":
        parts.append("BN")
    if row["use_dropout"] == "True":
        parts.append(f"dropout {float(row['dropout_ratio']):g}")
    if float(row["weight_decay"]) > 0:
        parts.append(f"wd {float(row['weight_decay']):g}")
    return " · ".join(parts)


def score(row):
    return (float(row["test_accuracy"]), -float(row["test_loss"]))


unique = {}
for row in sorted(rows, key=score, reverse=True):
    unique.setdefault(key(row), row)
top = list(unique.values())[:10]

labels = [label(row) for row in top]
values = [float(row["test_accuracy"]) for row in top]

fig, ax = plt.subplots(figsize=(12, 5.8))
y = list(range(len(top)))
bars = ax.barh(y, values, color="tab:blue", alpha=0.85)
ax.set_yticks(y, labels, fontsize=8)
ax.invert_yaxis()
ax.set_xlim(96.9, max(values) + 0.3)
ax.set_xlabel("Test accuracy (%)")
ax.set_title("Joint search: top unique configurations")
ax.axvline(98.33, color="tab:orange", linestyle="--", label="previous best 98.33%")
ax.axvline(97.05, color="tab:gray", linestyle=":", label="baseline 97.05%")
ax.legend(fontsize=8)
ax.grid(axis="x", alpha=0.25)
for bar, value in zip(bars, values):
    ax.text(
        value + 0.02,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.2f}%",
        va="center",
        fontsize=8,
    )
fig.tight_layout()
fig.savefig(ROOT / "experiments/plots/17_joint_search_top.png", dpi=160)
print("saved experiments/plots/17_joint_search_top.png")
