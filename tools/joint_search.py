# -*- coding: utf-8 -*-
"""현재 최고 조합 주변을 단계적으로 탐색하는 joint search.

Stage 1: activation × optimizer (hidden 256, batch 64, 20 epochs)
Stage 2: best activation/optimizer × hidden {128,256,512} × batch {32,64,128}
Stage 3: best config × optimizer별 learning rate 후보
Stage 4: best config × BN/dropout/weight decay
Stage 5: best config × 30 epochs

결과:
    experiments/joint_search.csv
    experiments/joint_search.json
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
    ("momentum", 0.05),
    ("adam", 0.001),
    ("sgd", 0.5),
    ("adagrad", 0.05),
]
LR_GRID = {
    "momentum": [0.02, 0.05, 0.1],
    "adam": [0.0005, 0.001, 0.002],
    "sgd": [0.3, 0.5, 1.0],
    "adagrad": [0.02, 0.05, 0.1],
}


def result_row(label, result):
    config = result["config"]
    return {
        "label": label,
        "activation": config["activation"],
        "optimizer": config["optimizer"],
        "lr": config["lr"],
        "hidden_size": config["hidden_size"],
        "batch_size": config["batch_size"],
        "epochs": config["epochs"],
        "use_batchnorm": config["use_batchnorm"],
        "use_dropout": config["use_dropout"],
        "dropout_ratio": config["dropout_ratio"],
        "weight_decay": config["weight_decay"],
        "train_accuracy": result["train_accuracy"],
        "test_accuracy": result["test_accuracy"],
        "test_loss": result["test_loss"],
        "elapsed_sec": result["elapsed_sec"],
    }


def save(rows):
    with open(OUTDIR / "joint_search.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(OUTDIR / "joint_search.json", "w", encoding="utf-8") as file:
        json.dump(rows, file, ensure_ascii=False, indent=2)


def main():
    (x_train, y_train), (x_test, y_test) = load_mnist()
    data = (x_train, y_train, x_test, y_test)
    rows = []

    def run(label, **kwargs):
        base = {
            "activation": "relu",
            "init": "he",
            "optimizer": "momentum",
            "lr": 0.05,
            "hidden_size": 256,
            "batch_size": 64,
            "epochs": 20,
            "use_batchnorm": False,
            "use_dropout": False,
            "dropout_ratio": 0.2,
            "weight_decay": 0.0,
            "seed": 0,
        }
        base.update(kwargs)
        started = time.perf_counter()
        result = run_config("joint", label, data, **base)
        row = result_row(label, result)
        rows.append(row)
        save(rows)
        print(
            f"[{len(rows):2d}] {label:52s} "
            f"test {row['test_accuracy']:6.2f}%  "
            f"train {row['train_accuracy']:6.2f}%  "
            f"loss {row['test_loss']:.4f}  "
            f"({time.perf_counter() - started:.1f}s)",
            flush=True,
        )
        return result, row

    def best_row():
        return max(rows, key=lambda r: (r["test_accuracy"], -r["test_loss"]))

    # Stage 1: activation × optimizer
    print("=== Stage 1: activation x optimizer ===", flush=True)
    for activation in ACTIVATIONS:
        for optimizer, lr in OPTIMIZERS:
            run(
                f"s1|{activation}|{optimizer}|lr={lr:g}",
                activation=activation,
                optimizer=optimizer,
                lr=lr,
            )
    best = best_row()
    print("stage 1 best:", best, flush=True)

    # Stage 2: hidden × batch around the stage-1 best
    print("=== Stage 2: hidden x batch ===", flush=True)
    for hidden_size in [128, 256, 512]:
        for batch_size in [32, 64, 128]:
            run(
                f"s2|{best['activation']}|{best['optimizer']}|"
                f"h={hidden_size}|b={batch_size}",
                activation=best["activation"],
                optimizer=best["optimizer"],
                lr=best["lr"],
                hidden_size=hidden_size,
                batch_size=batch_size,
            )
    best = best_row()
    print("stage 2 best:", best, flush=True)

    # Stage 3: learning rate candidates for the best optimizer
    print("=== Stage 3: learning rate ===", flush=True)
    for lr in LR_GRID[best["optimizer"]]:
        run(
            f"s3|{best['activation']}|{best['optimizer']}|lr={lr:g}|"
            f"h={best['hidden_size']}|b={best['batch_size']}",
            activation=best["activation"],
            optimizer=best["optimizer"],
            lr=lr,
            hidden_size=best["hidden_size"],
            batch_size=best["batch_size"],
        )
    best = best_row()
    print("stage 3 best:", best, flush=True)

    # Stage 4: BN / dropout / weight decay on the best config
    print("=== Stage 4: regularization ===", flush=True)
    for label, kwargs in [
        ("bn", {"use_batchnorm": True}),
        ("dropout=0.2", {"use_dropout": True, "dropout_ratio": 0.2}),
        ("dropout=0.5", {"use_dropout": True, "dropout_ratio": 0.5}),
        (
            "bn+dropout=0.2",
            {"use_batchnorm": True, "use_dropout": True, "dropout_ratio": 0.2},
        ),
        ("wd=1e-4", {"weight_decay": 1e-4}),
    ]:
        run(
            f"s4|{label}|{best['activation']}|{best['optimizer']}|"
            f"lr={best['lr']:g}|h={best['hidden_size']}|b={best['batch_size']}",
            activation=best["activation"],
            optimizer=best["optimizer"],
            lr=best["lr"],
            hidden_size=best["hidden_size"],
            batch_size=best["batch_size"],
            **kwargs,
        )
    best = best_row()
    print("stage 4 best:", best, flush=True)

    # Stage 5: 30 epochs with the best config
    print("=== Stage 5: 30 epochs ===", flush=True)
    run(
        f"s5|30ep|{best['activation']}|{best['optimizer']}|"
        f"lr={best['lr']:g}|h={best['hidden_size']}|b={best['batch_size']}",
        activation=best["activation"],
        optimizer=best["optimizer"],
        lr=best["lr"],
        hidden_size=best["hidden_size"],
        batch_size=best["batch_size"],
        use_batchnorm=best["use_batchnorm"],
        use_dropout=best["use_dropout"],
        dropout_ratio=best["dropout_ratio"],
        weight_decay=best["weight_decay"],
        epochs=30,
    )
    best = best_row()

    print("\n=== Top 10 ===", flush=True)
    for row in sorted(rows, key=lambda r: (r["test_accuracy"], -r["test_loss"]), reverse=True)[:10]:
        print(
            f"{row['label']:70s} test {row['test_accuracy']:6.2f}% "
            f"loss {row['test_loss']:.4f}",
            flush=True,
        )
    print("\nbest:", json.dumps(best, ensure_ascii=False, indent=2), flush=True)
    print(f"\n결과: {OUTDIR / 'joint_search.csv'}", flush=True)


if __name__ == "__main__":
    main()
