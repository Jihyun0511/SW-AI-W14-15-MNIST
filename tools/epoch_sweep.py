# -*- coding: utf-8 -*-
"""20 epoch 동안 매 epoch test accuracy를 기록하는 광범위한 sweep.

목적:
- final epoch 성능뿐 아니라, 중간 epoch에서의 best test accuracy를 찾는다.
- activation × optimizer × hidden × batch 조합 36개를 탐색한다.

결과:
    experiments/epoch_sweep.csv
    experiments/epoch_sweep.json
    experiments/epoch_sweep_curves.csv
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from data import load_mnist
from experiments import run_config

OUTDIR = ROOT / "experiments"
OUTDIR.mkdir(exist_ok=True)

ACTIVATIONS = ["relu", "leaky_relu", "tanh"]
OPTIMIZERS = [
    ("sgd", 0.5),
    ("momentum", 0.05),
    ("adam", 0.001),
]
HIDDEN_SIZES = [256, 512]
BATCH_SIZES = [32, 64]
EPOCHS = 20


def save(rows, curve_rows):
    with open(OUTDIR / "epoch_sweep.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(OUTDIR / "epoch_sweep.json", "w", encoding="utf-8") as file:
        json.dump(rows, file, ensure_ascii=False, indent=2)
    if curve_rows:
        with open(OUTDIR / "epoch_sweep_curves.csv", "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(curve_rows[0].keys()))
            writer.writeheader()
            writer.writerows(curve_rows)


def main():
    (x_train, y_train), (x_test, y_test) = load_mnist()
    data = (x_train, y_train, x_test, y_test)
    rows = []
    curve_rows = []
    total = len(ACTIVATIONS) * len(OPTIMIZERS) * len(HIDDEN_SIZES) * len(BATCH_SIZES)
    index = 0

    for activation in ACTIVATIONS:
        for optimizer, lr in OPTIMIZERS:
            for hidden_size in HIDDEN_SIZES:
                for batch_size in BATCH_SIZES:
                    index += 1
                    label = (
                        f"{activation}|{optimizer}|lr={lr:g}|"
                        f"h={hidden_size}|b={batch_size}"
                    )
                    started = time.perf_counter()
                    result = run_config(
                        "epoch_sweep", label, data,
                        activation=activation,
                        init="he",
                        optimizer=optimizer,
                        lr=lr,
                        hidden_size=hidden_size,
                        batch_size=batch_size,
                        epochs=EPOCHS,
                        seed=0,
                        epoch_test_eval=True,
                    )
                    history = result["epoch_history"]
                    best = max(
                        history,
                        key=lambda row: (row["test_acc"], -row["test_loss"]),
                    )
                    final = history[-1]
                    row = {
                        "label": label,
                        "activation": activation,
                        "optimizer": optimizer,
                        "lr": lr,
                        "hidden_size": hidden_size,
                        "batch_size": batch_size,
                        "epochs": EPOCHS,
                        "best_epoch": best["epoch"],
                        "best_test_acc": best["test_acc"],
                        "best_test_loss": best["test_loss"],
                        "final_test_acc": final["test_acc"],
                        "final_test_loss": final["test_loss"],
                        "early_gain": best["test_acc"] - final["test_acc"],
                        "train_accuracy": result["train_accuracy"],
                        "elapsed_sec": result["elapsed_sec"],
                    }
                    rows.append(row)
                    for epoch_row in history:
                        curve_rows.append({
                            "label": label,
                            "epoch": epoch_row["epoch"],
                            "train_loss": epoch_row["train_loss"],
                            "test_acc": epoch_row["test_acc"],
                            "test_loss": epoch_row["test_loss"],
                        })
                    save(rows, curve_rows)
                    print(
                        f"[{index:2d}/{total}] {label:52s} "
                        f"best {best['test_acc']:6.2f}% @ {best['epoch']:2d}  "
                        f"final {final['test_acc']:6.2f}%  "
                        f"gain {row['early_gain']:+.2f}%p  "
                        f"({time.perf_counter() - started:.1f}s)",
                        flush=True,
                    )

    print("\n=== Best by best-epoch test accuracy ===", flush=True)
    for row in sorted(
        rows, key=lambda item: (item["best_test_acc"], -item["best_test_loss"]), reverse=True
    )[:15]:
        print(
            f"{row['best_test_acc']:6.2f}% @ {row['best_epoch']:2d}  "
            f"(final {row['final_test_acc']:6.2f}%, gain {row['early_gain']:+.2f}%p)  "
            f"{row['label']}",
            flush=True,
        )

    print("\n=== Best by final test accuracy ===", flush=True)
    for row in sorted(
        rows, key=lambda item: (item["final_test_acc"], -item["final_test_loss"]), reverse=True
    )[:15]:
        print(
            f"{row['final_test_acc']:6.2f}%  "
            f"(best {row['best_test_acc']:6.2f}% @ {row['best_epoch']:2d})  "
            f"{row['label']}",
            flush=True,
        )

    print(f"\n결과: {OUTDIR / 'epoch_sweep.csv'}", flush=True)


if __name__ == "__main__":
    main()
