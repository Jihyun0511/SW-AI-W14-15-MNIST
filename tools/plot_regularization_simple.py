# -*- coding: utf-8 -*-
"""REPORT용 regularization 요약 그래프.

세 가지 대표 설정만 사용해 "효과가 크지 않다"는 메시지만 보여줍니다.
자세한 수치는 EXPERIMENTS.md와 experiments/에 남깁니다.
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
results = json.loads((ROOT / "experiments/results.json").read_text(encoding="utf-8"))
regularization = {
    row["label"]: row for row in results if row["group"] == "regularization"
}

labels = ["none", "dropout=0.5", "wd=1e-2"]
display = ["none", "dropout 0.5", "weight decay 1e-2"]
train = [regularization[label]["train_accuracy"] for label in labels]
test = [regularization[label]["test_accuracy"] for label in labels]

x = list(range(len(labels)))
width = 0.36

fig, ax = plt.subplots(figsize=(8, 4.5))
train_bars = ax.bar([value - width / 2 for value in x], train, width,
                    label="train", color="#bdbdbd")
test_bars = ax.bar([value + width / 2 for value in x], test, width,
                   label="test", color="#1f77b4")

ax.set_xticks(x, display)
ax.set_ylim(80, 101)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Regularization effect is small (1,000 train samples)")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(ROOT / "experiments/plots/08_regularization_simple.png", dpi=160)
print("saved experiments/plots/08_regularization_simple.png")
