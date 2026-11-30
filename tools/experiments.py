# -*- coding: utf-8 -*-
"""MNIST 2-layer MLP 비교 실험.

비교 항목:
- 활성화 함수: ReLU, LeakyReLU, Sigmoid, Tanh, Linear(항등)
- 가중치 초기화: He, Xavier, small(0.01), large(0.1), zeros
- optimizer: SGD, Momentum, AdaGrad, Adam (+ learning rate)
- BatchNorm on/off
- Dropout, L2 weight decay (작은 학습 데이터로 과대적합 유도)
- hidden size, learning rate, batch size, epochs
- 은닉층 활성화 분포/포화/dead unit 통계

실행:
    python tools/experiments.py --quick
    python tools/experiments.py --full
    python tools/experiments.py --only activation,optimizer

결과:
    experiments/results.json
    experiments/summary.csv
    experiments/epoch_metrics.csv
    experiments/summary.md
    experiments/plots/*.png
    experiments/activations/*.npz
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from activations import Identity, LeakyReLU, ReLU, Sigmoid, Tanh
from data import load_mnist
from losses import SoftmaxWithLoss
from network import TwoLayerNet
from optimizers import AdaGrad, Adam, Momentum, SGD, WeightDecay
from training import iterate_minibatches

ACTIVATIONS = {
    "relu": ReLU,
    "leaky_relu": lambda: LeakyReLU(0.01),
    "sigmoid": Sigmoid,
    "tanh": Tanh,
    "linear": Identity,
}

INITS = ["he", "xavier", "small", "large", "zeros"]

OPTIMIZER_LRS = {
    "sgd": [0.001, 0.01, 0.1, 0.5],
    "momentum": [0.001, 0.01, 0.05, 0.1],
    "adagrad": [0.001, 0.01, 0.05, 0.1],
    "adam": [0.0001, 0.001, 0.01, 0.05],
}

GROUP_ORDER = [
    "activation",
    "optimizer",
    "batchnorm",
    "regularization",
    "hidden",
    "lr",
    "batch",
    "epochs",
]


def build_model(activation="relu", init="he", hidden_size=128,
                use_batchnorm=False, use_dropout=False, dropout_ratio=0.2,
                seed=0):
    """TwoLayerNet을 만든 뒤 활성화 함수와 초기화만 실험 설정으로 바꿉니다.

    레이어가 params dict와 같은 배열을 공유하므로, 초기화는 새 배열을
    대입하지 않고 params[key][...] = ... 로 제자리에서 바꿉니다.
    """
    model = TwoLayerNet(
        hidden_size=hidden_size,
        use_batchnorm=use_batchnorm,
        use_dropout=use_dropout,
        dropout_ratio=dropout_ratio,
        seed=seed,
    )
    activation_layer = ACTIVATIONS[activation]()
    model.layers = [
        activation_layer if isinstance(layer, ReLU) else layer
        for layer in model.layers
    ]
    model.activation_layer = activation_layer
    model.activation_name = activation

    # 모든 scheme이 같은 표준정규분포 draw를 공유하도록 rng를 하나만 씁니다.
    # init="he"는 TwoLayerNet의 기본 초기화와 같은 draw/scale이므로 baseline과 일치합니다.
    rng = np.random.default_rng(seed)

    def draw(shape, fan_in):
        if init == "he":
            scale = math.sqrt(2.0 / fan_in)
        elif init == "xavier":
            scale = math.sqrt(1.0 / fan_in)
        elif init == "small":
            scale = 0.01
        elif init == "large":
            scale = 0.1
        elif init == "zeros":
            return np.zeros(shape)
        else:
            raise ValueError(f"unknown init: {init}")
        return rng.standard_normal(shape) * scale

    W1, b1 = model.params["W1"], model.params["b1"]
    W2, b2 = model.params["W2"], model.params["b2"]
    W1[...] = draw(W1.shape, W1.shape[0])
    W2[...] = draw(W2.shape, W2.shape[0])
    b1[...] = 0.0
    b2[...] = 0.0
    return model


def make_optimizer(name, lr, momentum=0.9, weight_decay=0.0):
    if name == "sgd":
        optimizer = SGD(lr=lr)
    elif name == "momentum":
        optimizer = Momentum(lr=lr, momentum=momentum)
    elif name == "adagrad":
        optimizer = AdaGrad(lr=lr)
    elif name == "adam":
        optimizer = Adam(lr=lr)
    else:
        raise ValueError(f"unknown optimizer: {name}")

    if weight_decay:
        optimizer = WeightDecay(optimizer, weight_decay)
    return optimizer


def evaluate_metrics(model, x, y):
    """정확도(%)와 cross entropy loss를 반환합니다."""
    logits = model.predict(x)
    accuracy = float(np.mean(np.argmax(logits, axis=1) == y) * 100.0)
    loss = float(SoftmaxWithLoss().forward(logits, y))
    return accuracy, loss


def activation_matrix(model, x, batch_size=1000):
    """eval 모드로 forward하면서 은닉 활성화 출력을 모읍니다."""
    chunks = []
    for start in range(0, len(x), batch_size):
        out = x[start:start + batch_size]
        for layer in model.layers:
            if getattr(layer, "train_mode_layer", False):
                out = layer.forward(out, train=False)
            else:
                out = layer.forward(out)

            if layer is model.activation_layer:
                chunks.append(np.array(out, copy=True))

    if not chunks:
        raise RuntimeError("activation layer output을 찾지 못했습니다.")
    return np.concatenate(chunks, axis=0)


def activation_summary(model, x):
    """은닉 활성화의 분포, 0 비율, dead unit, 포화 비율을 요약합니다."""
    activations = activation_matrix(model, x)
    flat = activations.reshape(-1)
    unit_std = activations.std(axis=0)

    if model.activation_name == "sigmoid":
        saturation = float(np.mean((activations > 0.99) | (activations < 0.01)))
    elif model.activation_name == "tanh":
        saturation = float(np.mean(np.abs(activations) > 0.99))
    else:
        saturation = None

    summary = {
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "zero_frac": float(np.mean(activations == 0.0)),
        "dead_unit_frac": float(np.mean(unit_std < 1e-8)),
        "saturation_frac": saturation,
        "unit_std_mean": float(unit_std.mean()),
        "unit_std_min": float(unit_std.min()),
        "unit_std_max": float(unit_std.max()),
    }
    return summary, activations


def train_model(model, optimizer, x_train, y_train, epochs, batch_size,
                seed=0, epoch_callback=None):
    """실험용 학습 루프. train()과 같은 네 단계를 사용합니다."""
    criterion = SoftmaxWithLoss()
    rng = np.random.default_rng(seed)
    history = []
    start = time.perf_counter()

    for epoch in range(epochs):
        batch_losses = []
        for x_batch, y_batch in iterate_minibatches(
            x_train, y_train, batch_size, rng=rng
        ):
            logits = model.forward(x_batch, train=True)
            loss = criterion.forward(logits, y_batch)
            model.backward(criterion.backward())
            optimizer.update(model.params, model.grads)
            batch_losses.append(float(loss))

        epoch_loss = float(np.mean(batch_losses))
        history.append(epoch_loss)
        if epoch_callback is not None:
            epoch_callback(epoch, model, epoch_loss)

    return history, time.perf_counter() - start


def safe_name(text):
    return "".join(
        character if (character.isalnum() or character in "-_.") else "_"
        for character in text
    )


def run_config(group, label, data, *, outdir=None, train_subset=None,
               activation="relu", init="he", hidden_size=128,
               use_batchnorm=False, use_dropout=False, dropout_ratio=0.2,
               optimizer="sgd", lr=0.1, momentum=0.9, weight_decay=0.0,
               epochs=10, batch_size=128, seed=0,
               epoch_train_eval=False, epoch_test_eval=False,
               epoch_activation_stats=False, save_activation=False):
    """한 설정을 학습/평가하고 결과 dict를 반환합니다."""
    x_train_full, y_train_full, x_test, y_test = data
    if train_subset is None:
        x_train, y_train = x_train_full, y_train_full
    else:
        x_train, y_train = train_subset

    model = build_model(
        activation=activation,
        init=init,
        hidden_size=hidden_size,
        use_batchnorm=use_batchnorm,
        use_dropout=use_dropout,
        dropout_ratio=dropout_ratio,
        seed=seed,
    )
    optimizer_object = make_optimizer(
        optimizer, lr, momentum=momentum, weight_decay=weight_decay
    )
    x_probe = x_test[:1000]
    epoch_rows = []

    def callback(epoch, current_model, epoch_loss):
        row = {"epoch": epoch + 1, "train_loss": epoch_loss}
        if epoch_train_eval:
            train_acc, train_loss = evaluate_metrics(current_model, x_train, y_train)
            row["train_acc"] = train_acc
            row["train_loss_eval"] = train_loss
        if epoch_test_eval:
            test_acc, test_loss = evaluate_metrics(current_model, x_test, y_test)
            row["test_acc"] = test_acc
            row["test_loss"] = test_loss
        if epoch_activation_stats:
            summary, _ = activation_summary(current_model, x_probe)
            row.update({f"act_{key}": value for key, value in summary.items()})
        epoch_rows.append(row)

    history, elapsed = train_model(
        model, optimizer_object, x_train, y_train, epochs, batch_size,
        seed=seed, epoch_callback=callback,
    )

    train_acc, train_loss = evaluate_metrics(model, x_train, y_train)
    test_acc, test_loss = evaluate_metrics(model, x_test, y_test)
    act_summary, act_values = activation_summary(model, x_probe)

    config = {
        "activation": activation,
        "init": init,
        "hidden_size": hidden_size,
        "use_batchnorm": bool(use_batchnorm),
        "use_dropout": bool(use_dropout),
        "dropout_ratio": dropout_ratio,
        "optimizer": optimizer,
        "lr": lr,
        "momentum": momentum,
        "weight_decay": weight_decay,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
    }
    result = {
        "group": group,
        "label": label,
        "config": config,
        "n_params": int(sum(param.size for param in model.params.values())),
        "history": history,
        "elapsed_sec": float(elapsed),
        "train_accuracy": train_acc,
        "train_loss": train_loss,
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "activation": act_summary,
    }
    if epoch_rows:
        result["epoch_history"] = epoch_rows

    if save_activation and outdir is not None:
        activation_dir = outdir / "activations"
        activation_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            activation_dir / f"{safe_name(label)}.npz",
            activations=act_values[:100].astype(np.float32),
            activation=np.array([activation]),
            hidden_size=np.array([hidden_size]),
        )

    return result


def make_subset(x, y, size, seed):
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(x), size=size, replace=False)
    return x[indices], y[indices]


# ---------------------------------------------------------------------------
# 실험 group
# ---------------------------------------------------------------------------

def run_activation_experiments(data, outdir, epochs, seed, quick):
    activations = ["relu", "sigmoid"] if quick else list(ACTIVATIONS)
    inits = ["he", "zeros"] if quick else INITS
    results = []
    total = len(activations) * len(inits)
    done = 0

    for activation in activations:
        for init in inits:
            done += 1
            label = f"act={activation}|init={init}"
            result = run_config(
                "activation", label, data, outdir=outdir,
                activation=activation, init=init,
                optimizer="sgd", lr=0.1, epochs=epochs, batch_size=128,
                seed=seed, epoch_test_eval=True,
                epoch_activation_stats=True, save_activation=True,
            )
            results.append(result)
            print(
                f"[activation {done:2d}/{total}] {label:28s} "
                f"test {result['test_accuracy']:6.2f}% "
                f"loss {result['test_loss']:.4f} ({result['elapsed_sec']:.2f}s)",
                flush=True,
            )
    return results


def run_optimizer_experiments(data, outdir, epochs, seed, quick):
    if quick:
        grid = {"sgd": [0.01, 0.1], "adam": [0.001, 0.01]}
    else:
        grid = OPTIMIZER_LRS
    results = []
    total = sum(len(values) for values in grid.values())
    done = 0

    for optimizer, lrs in grid.items():
        for lr in lrs:
            done += 1
            label = f"opt={optimizer}|lr={lr:g}"
            result = run_config(
                "optimizer", label, data, outdir=outdir,
                activation="relu", init="he",
                optimizer=optimizer, lr=lr,
                epochs=epochs, batch_size=128, seed=seed,
                epoch_test_eval=True,
            )
            results.append(result)
            print(
                f"[optimizer {done:2d}/{total}] {label:28s} "
                f"test {result['test_accuracy']:6.2f}% "
                f"loss {result['test_loss']:.4f} ({result['elapsed_sec']:.2f}s)",
                flush=True,
            )
    return results


def run_batchnorm_experiments(data, outdir, epochs, seed, quick):
    settings = [("relu", "he")] if quick else [
        ("relu", "he"), ("tanh", "xavier"), ("sigmoid", "xavier")
    ]
    results = []
    total = len(settings) * 2
    done = 0

    for activation, init in settings:
        for use_batchnorm in [False, True]:
            done += 1
            label = f"act={activation}|bn={use_batchnorm}"
            result = run_config(
                "batchnorm", label, data, outdir=outdir,
                activation=activation, init=init,
                use_batchnorm=use_batchnorm,
                optimizer="adam", lr=0.001,
                epochs=epochs, batch_size=128, seed=seed,
                epoch_test_eval=True,
            )
            results.append(result)
            print(
                f"[batchnorm {done:2d}/{total}] {label:28s} "
                f"test {result['test_accuracy']:6.2f}% "
                f"loss {result['test_loss']:.4f} ({result['elapsed_sec']:.2f}s)",
                flush=True,
            )
    return results


def run_regularization_experiments(data, outdir, seed, quick):
    x_train, y_train, _, _ = data
    subset_size = 500 if quick else 1000
    subset = make_subset(x_train, y_train, subset_size, seed=321)
    epochs = 5 if quick else 30
    if quick:
        settings = [
            ("none", {}, 0.0),
            ("dropout=0.5", {"use_dropout": True, "dropout_ratio": 0.5}, 0.0),
            ("wd=1e-3", {}, 1e-3),
        ]
    else:
        settings = [
            ("none", {}, 0.0),
            ("dropout=0.2", {"use_dropout": True, "dropout_ratio": 0.2}, 0.0),
            ("dropout=0.5", {"use_dropout": True, "dropout_ratio": 0.5}, 0.0),
            ("wd=1e-4", {}, 1e-4),
            ("wd=1e-3", {}, 1e-3),
            ("wd=1e-2", {}, 1e-2),
            ("dropout=0.2+wd=1e-3", {"use_dropout": True, "dropout_ratio": 0.2}, 1e-3),
        ]

    results = []
    for index, (label, kwargs, weight_decay) in enumerate(settings, 1):
        result = run_config(
            "regularization", label, data, outdir=outdir,
            hidden_size=256, activation="relu", init="he",
            use_dropout=bool(kwargs.get("use_dropout", False)),
            dropout_ratio=kwargs.get("dropout_ratio", 0.2),
            optimizer="adam", lr=0.001, weight_decay=weight_decay,
            epochs=epochs, batch_size=128, seed=seed,
            train_subset=subset,
            epoch_train_eval=True, epoch_test_eval=True,
        )
        results.append(result)
        print(
            f"[regularization {index:2d}/{len(settings)}] {label:22s} "
            f"train {result['train_accuracy']:6.2f}% "
            f"test {result['test_accuracy']:6.2f}% "
            f"gap {result['train_accuracy'] - result['test_accuracy']:5.2f}",
            flush=True,
        )
    return results


def run_hidden_experiments(data, outdir, epochs, seed, quick):
    sizes = [32, 128] if quick else [16, 32, 64, 128, 256, 512]
    results = []
    for index, hidden_size in enumerate(sizes, 1):
        label = f"hidden={hidden_size}"
        result = run_config(
            "hidden", label, data, outdir=outdir,
            hidden_size=hidden_size, activation="relu", init="he",
            optimizer="adam", lr=0.001,
            epochs=epochs, batch_size=128, seed=seed,
        )
        results.append(result)
        print(
            f"[hidden {index:2d}/{len(sizes)}] {label:16s} "
            f"test {result['test_accuracy']:6.2f}% "
            f"params {result['n_params']:,} ({result['elapsed_sec']:.2f}s)",
            flush=True,
        )
    return results


def run_lr_experiments(data, outdir, epochs, seed, quick):
    if quick:
        grid = {"sgd": [0.01, 0.1], "adam": [0.001, 0.01]}
    else:
        grid = {
            "sgd": [0.001, 0.01, 0.05, 0.1, 0.5, 1.0],
            "adam": [0.0001, 0.001, 0.01, 0.05],
        }
    results = []
    total = sum(len(values) for values in grid.values())
    done = 0

    for optimizer, lrs in grid.items():
        for lr in lrs:
            done += 1
            label = f"opt={optimizer}|lr={lr:g}"
            result = run_config(
                "lr", label, data, outdir=outdir,
                activation="relu", init="he",
                optimizer=optimizer, lr=lr,
                epochs=epochs, batch_size=128, seed=seed,
                epoch_test_eval=True,
            )
            results.append(result)
            print(
                f"[lr {done:2d}/{total}] {label:24s} "
                f"test {result['test_accuracy']:6.2f}% "
                f"train_loss {result['train_loss']:.4f}",
                flush=True,
            )
    return results


def run_batch_experiments(data, outdir, epochs, seed, quick):
    sizes = [32, 128] if quick else [16, 32, 64, 128, 256, 512]
    results = []
    for index, batch_size in enumerate(sizes, 1):
        label = f"batch={batch_size}"
        result = run_config(
            "batch", label, data, outdir=outdir,
            activation="relu", init="he",
            optimizer="sgd", lr=0.1,
            epochs=epochs, batch_size=batch_size, seed=seed,
        )
        results.append(result)
        print(
            f"[batch {index:2d}/{len(sizes)}] {label:14s} "
            f"test {result['test_accuracy']:6.2f}% "
            f"time {result['elapsed_sec']:.2f}s",
            flush=True,
        )
    return results


def run_epoch_experiments(data, outdir, seed, quick):
    epochs_list = [1, 3] if quick else [1, 2, 5, 10, 20]
    results = []
    for index, epochs in enumerate(epochs_list, 1):
        label = f"epochs={epochs}"
        result = run_config(
            "epochs", label, data, outdir=outdir,
            activation="relu", init="he",
            optimizer="sgd", lr=0.1,
            epochs=epochs, batch_size=128, seed=seed,
        )
        results.append(result)
        print(
            f"[epochs {index:2d}/{len(epochs_list)}] {label:14s} "
            f"test {result['test_accuracy']:6.2f}% "
            f"last_train_loss {result['history'][-1]:.4f}",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# 결과 저장
# ---------------------------------------------------------------------------

def to_builtin(value):
    if isinstance(value, dict):
        return {key: to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_json(results, path):
    with path.open("w", encoding="utf-8") as file:
        json.dump(to_builtin(results), file, ensure_ascii=False, indent=2)


def flatten_result(result):
    config = result["config"]
    activation = result["activation"]
    return {
        "group": result["group"],
        "label": result["label"],
        "activation": config["activation"],
        "init": config["init"],
        "hidden_size": config["hidden_size"],
        "use_batchnorm": config["use_batchnorm"],
        "use_dropout": config["use_dropout"],
        "dropout_ratio": config["dropout_ratio"],
        "optimizer": config["optimizer"],
        "lr": config["lr"],
        "weight_decay": config["weight_decay"],
        "epochs": config["epochs"],
        "batch_size": config["batch_size"],
        "train_size": config["train_size"],
        "n_params": result["n_params"],
        "train_accuracy": result["train_accuracy"],
        "test_accuracy": result["test_accuracy"],
        "train_loss": result["train_loss"],
        "test_loss": result["test_loss"],
        "elapsed_sec": result["elapsed_sec"],
        "act_mean": activation["mean"],
        "act_std": activation["std"],
        "act_zero_frac": activation["zero_frac"],
        "act_dead_unit_frac": activation["dead_unit_frac"],
        "act_saturation_frac": activation["saturation_frac"],
        "act_unit_std_mean": activation["unit_std_mean"],
    }


def write_csv(results, path):
    rows = [flatten_result(result) for result in results]
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_epoch_csv(results, path):
    rows = []
    for result in results:
        for row in result.get("epoch_history", []):
            rows.append({
                "group": result["group"],
                "label": result["label"],
                **row,
            })
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_activation_units_csv(results, path, outdir):
    """활성화 함수별 best run의 은닉 unit 통계를 CSV로 저장합니다."""
    activation_results = [r for r in results if r["group"] == "activation"]
    if not activation_results:
        return

    best = {}
    for result in activation_results:
        activation = result["config"]["activation"]
        if activation not in best or result["test_accuracy"] > best[activation]["test_accuracy"]:
            best[activation] = result

    rows = []
    for activation, result in best.items():
        values = load_activation_values(outdir, result["label"])
        if values is None:
            continue
        for unit in range(values.shape[1]):
            column = values[:, unit]
            rows.append({
                "activation": activation,
                "init": result["config"]["init"],
                "unit": unit,
                "mean": float(column.mean()),
                "std": float(column.std()),
                "min": float(column.min()),
                "max": float(column.max()),
                "zero_frac": float(np.mean(column == 0.0)),
            })

    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def best_by(results, key):
    best = {}
    for result in results:
        value = result["config"][key]
        if value not in best or result["test_accuracy"] > best[value]["test_accuracy"]:
            best[value] = result
    return best


def write_markdown_summary(results, path, outdir):
    sections = [
        "# Experiment summary",
        "",
        "2층 MLP, MNIST 60,000 train / 10,000 test. 별도 표기가 없으면 "
        "batch 128, seed 0, SGD 0.1, 10 epochs입니다.",
        "",
    ]

    activation_results = [r for r in results if r["group"] == "activation"]
    if activation_results:
        activations = list(dict.fromkeys(r["config"]["activation"] for r in activation_results))
        inits = list(dict.fromkeys(r["config"]["init"] for r in activation_results))
        lookup = {
            (r["config"]["activation"], r["config"]["init"]): r
            for r in activation_results
        }
        rows = []
        for activation in activations:
            row = [activation]
            for init in inits:
                result = lookup.get((activation, init))
                row.append(f"{result['test_accuracy']:.2f}" if result else "-")
            best_result = max(
                (r for r in activation_results if r["config"]["activation"] == activation),
                key=lambda r: r["test_accuracy"],
            )
            row.append(f"{best_result['test_accuracy']:.2f} ({best_result['config']['init']})")
            rows.append(row)
        sections += [
            "## 1. Activation × initialization (test accuracy %)",
            "",
            markdown_table(["activation", *inits, "best"], rows),
            "",
        ]

        stats_rows = []
        for activation in activations:
            result = max(
                (r for r in activation_results if r["config"]["activation"] == activation),
                key=lambda r: r["test_accuracy"],
            )
            act = result["activation"]
            stats_rows.append([
                activation,
                result["config"]["init"],
                f"{result['test_accuracy']:.2f}",
                f"{result['train_accuracy']:.2f}",
                f"{act['mean']:.3f}",
                f"{act['std']:.3f}",
                f"{act['zero_frac']:.3f}",
                f"{act['dead_unit_frac']:.3f}",
                "-" if act["saturation_frac"] is None else f"{act['saturation_frac']:.3f}",
            ])
        sections += [
            "### Best initialization per activation: final activation statistics",
            "",
            markdown_table(
                ["activation", "init", "test acc", "train acc", "act mean",
                 "act std", "zero frac", "dead unit frac", "saturation frac"],
                stats_rows,
            ),
            "",
        ]

    optimizer_results = [r for r in results if r["group"] == "optimizer"]
    if optimizer_results:
        rows = []
        for result in sorted(
            optimizer_results,
            key=lambda r: (r["config"]["optimizer"], r["config"]["lr"]),
        ):
            rows.append([
                result["config"]["optimizer"],
                f"{result['config']['lr']:g}",
                f"{result['test_accuracy']:.2f}",
                f"{result['train_loss']:.4f}",
                f"{result['test_loss']:.4f}",
                f"{result['elapsed_sec']:.2f}",
            ])
        sections += [
            "## 2. Optimizer × learning rate",
            "",
            markdown_table(
                ["optimizer", "lr", "test acc", "train loss", "test loss", "time (s)"],
                rows,
            ),
            "",
        ]

    batchnorm_results = [r for r in results if r["group"] == "batchnorm"]
    if batchnorm_results:
        rows = []
        for result in sorted(
            batchnorm_results,
            key=lambda r: (r["config"]["activation"], r["config"]["use_batchnorm"]),
        ):
            rows.append([
                result["config"]["activation"],
                result["config"]["use_batchnorm"],
                f"{result['train_accuracy']:.2f}",
                f"{result['test_accuracy']:.2f}",
                f"{result['test_loss']:.4f}",
            ])
        sections += [
            "## 3. BatchNorm",
            "",
            markdown_table(
                ["activation", "batch norm", "train acc", "test acc", "test loss"],
                rows,
            ),
            "",
        ]

    regularization_results = [r for r in results if r["group"] == "regularization"]
    if regularization_results:
        rows = []
        for result in regularization_results:
            epoch_history = result.get("epoch_history", [])
            best_test = max(
                (row["test_acc"] for row in epoch_history if "test_acc" in row),
                default=result["test_accuracy"],
            )
            best_epoch = max(
                (
                    (row["test_acc"], row["epoch"])
                    for row in epoch_history if "test_acc" in row
                ),
                default=(result["test_accuracy"], result["config"]["epochs"]),
            )[1]
            rows.append([
                result["label"],
                f"{result['train_accuracy']:.2f}",
                f"{result['test_accuracy']:.2f}",
                f"{result['train_accuracy'] - result['test_accuracy']:.2f}",
                f"{best_test:.2f} @ {best_epoch}",
            ])
        first = regularization_results[0]["config"]
        sections += [
            f"## 4. Regularization ({first['train_size']:,} train samples, "
            f"{first['epochs']} epochs)",
            "",
            markdown_table(
                ["setting", "train acc", "test acc", "gap", "best test acc @ epoch"],
                rows,
            ),
            "",
        ]

    hidden_results = [r for r in results if r["group"] == "hidden"]
    if hidden_results:
        rows = []
        for result in sorted(hidden_results, key=lambda r: r["config"]["hidden_size"]):
            rows.append([
                result["config"]["hidden_size"],
                f"{result['n_params']:,}",
                f"{result['test_accuracy']:.2f}",
                f"{result['elapsed_sec']:.2f}",
            ])
        sections += [
            "## 5. Hidden size (Adam 0.001)",
            "",
            markdown_table(
                ["hidden size", "parameters", "test acc", "time (s)"],
                rows,
            ),
            "",
        ]

    lr_results = [r for r in results if r["group"] == "lr"]
    if lr_results:
        rows = []
        for result in sorted(
            lr_results,
            key=lambda r: (r["config"]["optimizer"], r["config"]["lr"]),
        ):
            rows.append([
                result["config"]["optimizer"],
                f"{result['config']['lr']:g}",
                f"{result['test_accuracy']:.2f}",
                f"{result['train_loss']:.4f}",
            ])
        sections += [
            "## 6. Learning rate",
            "",
            markdown_table(
                ["optimizer", "lr", "test acc", "train loss"],
                rows,
            ),
            "",
        ]

    batch_results = [r for r in results if r["group"] == "batch"]
    if batch_results:
        rows = []
        for result in sorted(batch_results, key=lambda r: r["config"]["batch_size"]):
            rows.append([
                result["config"]["batch_size"],
                f"{result['test_accuracy']:.2f}",
                f"{result['elapsed_sec']:.2f}",
            ])
        sections += [
            "## 7. Batch size (SGD 0.1)",
            "",
            markdown_table(
                ["batch size", "test acc", "time (s)"],
                rows,
            ),
            "",
        ]

    epoch_results = [r for r in results if r["group"] == "epochs"]
    if epoch_results:
        rows = []
        for result in sorted(epoch_results, key=lambda r: r["config"]["epochs"]):
            rows.append([
                result["config"]["epochs"],
                f"{result['test_accuracy']:.2f}",
                f"{result['history'][-1]:.4f}",
            ])
        sections += [
            "## 8. Epochs (SGD 0.1)",
            "",
            markdown_table(
                ["epochs", "test acc", "last train loss"],
                rows,
            ),
            "",
        ]

    plot_dir = "plots"
    sections += [
        "## Plots",
        "",
        f"![activation × init]({plot_dir}/01_activation_init_heatmap.png)",
        "",
        f"![activation curves]({plot_dir}/02_activation_curves.png)",
        "",
        f"![activation histograms]({plot_dir}/03_activation_histograms.png)",
        "",
        f"![activation heatmaps]({plot_dir}/04_activation_heatmaps.png)",
        "",
        f"![optimizer lr]({plot_dir}/05_optimizer_lr.png)",
        "",
        f"![optimizer curves]({plot_dir}/06_optimizer_curves.png)",
        "",
        f"![batchnorm]({plot_dir}/07_batchnorm.png)",
        "",
        f"![regularization]({plot_dir}/08_regularization.png)",
        "",
        f"![hidden size]({plot_dir}/09_hidden_size.png)",
        "",
        f"![learning rate]({plot_dir}/10_learning_rate.png)",
        "",
        f"![batch size]({plot_dir}/11_batch_size.png)",
        "",
        f"![epochs]({plot_dir}/12_epochs.png)",
        "",
        f"![activation evolution]({plot_dir}/13_activation_evolution.png)",
        "",
    ]

    path.write_text("\n".join(sections), encoding="utf-8")


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_activation_init_heatmap(results, path):
    results = [r for r in results if r["group"] == "activation"]
    if not results:
        return
    activations = list(dict.fromkeys(r["config"]["activation"] for r in results))
    inits = list(dict.fromkeys(r["config"]["init"] for r in results))
    matrix = np.full((len(activations), len(inits)), np.nan)
    for result in results:
        i = activations.index(result["config"]["activation"])
        j = inits.index(result["config"]["init"])
        matrix[i, j] = result["test_accuracy"]

    init_labels = {
        "he": "He\n(W1 std 0.051)",
        "xavier": "Xavier\n(W1 std 0.036)",
        "small": "small\n(0.01)",
        "large": "large\n(0.1)",
        "zeros": "zeros\n(0)",
    }
    xlabels = [init_labels.get(init, init) for init in inits]

    # 90% 미만(zeros 초기화)은 색 스케일에서 분리해 회색으로 표시합니다.
    display = np.ma.masked_where(matrix < 90, matrix)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#e0e0e0")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    image = ax.imshow(display, cmap=cmap, aspect="auto", vmin=90, vmax=98)
    ax.set_xticks(range(len(inits)), xlabels)
    ax.set_yticks(range(len(activations)), activations)
    ax.set_xlabel("Initialization (W1 std)")
    ax.set_ylabel("Activation")
    ax.set_title("Test accuracy (%) by activation and initialization")
    for i in range(len(activations)):
        for j in range(len(inits)):
            if np.isnan(matrix[i, j]):
                continue
            color = "white" if matrix[i, j] >= 95 else "black"
            ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center", color=color)

    # 셀 경계를 흰 선으로 넣어 표처럼 읽기 쉽게 만듭니다.
    ax.set_xticks(np.arange(-0.5, len(inits), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(activations), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)

    fig.colorbar(image, ax=ax, label="Test accuracy (%)")
    fig.text(
        0.99, 0.01, "gray = below 90% (zeros init)",
        ha="right", va="bottom", fontsize=8, color="#555555",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_activation_curves(results, path):
    results = [r for r in results if r["group"] == "activation"]
    if not results:
        return
    best = {}
    for result in results:
        activation = result["config"]["activation"]
        if activation not in best or result["test_accuracy"] > best[activation]["test_accuracy"]:
            best[activation] = result

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for activation, result in best.items():
        epoch_history = [row for row in result.get("epoch_history", []) if "test_acc" in row]
        if epoch_history:
            axes[0].plot(
                [row["epoch"] for row in epoch_history],
                [row["test_acc"] for row in epoch_history],
                marker="o", label=activation,
            )
        axes[1].plot(
            range(1, len(result["history"]) + 1),
            result["history"],
            marker="o", label=activation,
        )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("Test accuracy (best init per activation)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Train loss")
    axes[1].set_title("Training loss")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_activation_values(outdir, label):
    path = outdir / "activations" / f"{safe_name(label)}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        return data["activations"]


def plot_activation_histograms(results, path, outdir):
    results = [r for r in results if r["group"] == "activation"]
    if not results:
        return
    best = {}
    for result in results:
        activation = result["config"]["activation"]
        if activation not in best or result["test_accuracy"] > best[activation]["test_accuracy"]:
            best[activation] = result

    activations = list(best)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for axis, activation in zip(axes.flat, activations):
        result = best[activation]
        values = load_activation_values(outdir, result["label"])
        if values is None:
            axis.axis("off")
            continue
        summary = result["activation"]
        axis.hist(values.reshape(-1), bins=60, density=True, alpha=0.8)
        axis.set_title(
            f"{activation}: mean={summary['mean']:.3f}, std={summary['std']:.3f}\n"
            f"zero={summary['zero_frac']:.1%}, dead={summary['dead_unit_frac']:.1%}"
        )
        axis.set_xlabel("activation")
        axis.set_ylabel("density")
        axis.grid(alpha=0.25)
    for axis in axes.flat[len(activations):]:
        axis.axis("off")
    fig.suptitle("Hidden activation distributions (best init per activation)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_activation_heatmaps(results, path, outdir):
    results = [r for r in results if r["group"] == "activation"]
    if not results:
        return
    best = {}
    for result in results:
        activation = result["config"]["activation"]
        if activation not in best or result["test_accuracy"] > best[activation]["test_accuracy"]:
            best[activation] = result

    activations = list(best)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for axis, activation in zip(axes.flat, activations):
        result = best[activation]
        values = load_activation_values(outdir, result["label"])
        if values is None:
            axis.axis("off")
            continue
        order = np.argsort(values.mean(axis=0))
        units = min(64, values.shape[1])
        image_data = values[:100][:, order[-units:]].T
        if activation == "tanh":
            image = axis.imshow(image_data, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
        elif activation == "sigmoid":
            image = axis.imshow(image_data, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        else:
            image = axis.imshow(image_data, aspect="auto", cmap="viridis")
        axis.set_title(activation)
        axis.set_xlabel("sample")
        axis.set_ylabel("hidden unit")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
    for axis in axes.flat[len(activations):]:
        axis.axis("off")
    fig.suptitle("Hidden activations for 100 samples (units sorted by mean)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_optimizer_lr(results, path):
    results = [r for r in results if r["group"] == "optimizer"]
    if not results:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    optimizers = list(dict.fromkeys(r["config"]["optimizer"] for r in results))
    all_lrs = sorted({r["config"]["lr"] for r in results})
    best_by_optimizer = {}
    for optimizer in optimizers:
        subset = sorted(
            (r for r in results if r["config"]["optimizer"] == optimizer),
            key=lambda r: r["config"]["lr"],
        )
        line, = axes[0].plot(
            [r["config"]["lr"] for r in subset],
            [r["test_accuracy"] for r in subset],
            marker="o", label=optimizer,
        )
        axes[1].plot(
            [r["config"]["lr"] for r in subset],
            [r["train_loss"] for r in subset],
            marker="o", label=optimizer,
        )
        best = max(subset, key=lambda r: r["test_accuracy"])
        best_by_optimizer[optimizer] = best
        axes[0].scatter(
            [best["config"]["lr"]], [best["test_accuracy"]],
            marker="*", s=180, color=line.get_color(), zorder=5,
        )
    for axis in axes:
        axis.set_xscale("log")
        axis.set_xticks(all_lrs)
        axis.set_xticklabels([f"{lr:g}" for lr in all_lrs])
        axis.set_xlabel("Learning rate (log scale)")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    best_lines = ["★ = best lr"]
    for optimizer in optimizers:
        best = best_by_optimizer[optimizer]
        best_lines.append(f"{optimizer}: {best['config']['lr']:g}")
    axes[0].text(
        0.98, 0.02, "\n".join(best_lines),
        transform=axes[0].transAxes, ha="right", va="bottom", fontsize=7,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="0.8"),
    )
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("Test accuracy vs learning rate")
    axes[1].set_ylabel("Train loss")
    axes[1].set_title("Train loss vs learning rate")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_optimizer_curves(results, path):
    results = [r for r in results if r["group"] == "optimizer"]
    if not results:
        return
    best = {}
    for result in results:
        optimizer = result["config"]["optimizer"]
        if optimizer not in best or result["test_accuracy"] > best[optimizer]["test_accuracy"]:
            best[optimizer] = result

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for optimizer, result in best.items():
        epoch_history = [row for row in result.get("epoch_history", []) if "test_acc" in row]
        if epoch_history:
            axes[0].plot(
                [row["epoch"] for row in epoch_history],
                [row["test_acc"] for row in epoch_history],
                marker="o", label=f"{optimizer} (lr={result['config']['lr']:g})",
            )
        axes[1].plot(
            range(1, len(result["history"]) + 1),
            result["history"],
            marker="o", label=optimizer,
        )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("Test accuracy (best lr per optimizer)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Train loss")
    axes[1].set_title("Training loss")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_batchnorm(results, path, outdir=None):
    adam_results = [r for r in results if r["group"] == "batchnorm"]
    activations = list(dict.fromkeys(
        r["config"]["activation"] for r in adam_results
    ))
    if not activations:
        activations = ["relu", "tanh", "sigmoid"]

    adam_lookup = {
        (r["config"]["activation"], r["config"]["use_batchnorm"]): r["test_accuracy"]
        for r in adam_results
    }
    sgd_lookup = {}
    if outdir is not None:
        csv_path = Path(outdir) / "bn_sgd.csv"
        if csv_path.exists():
            with csv_path.open(encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    sgd_lookup[(row["activation"], row["use_batchnorm"] == "True")] = float(
                        row["test_accuracy"]
                    )

    if not adam_lookup and not sgd_lookup:
        return

    x = np.arange(len(activations))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    panels = [
        (axes[0], "SGD 0.1", sgd_lookup),
        (axes[1], "Adam 0.001", adam_lookup),
    ]
    for axis, title, lookup in panels:
        without = [lookup.get((activation, False), np.nan) for activation in activations]
        with_bn = [lookup.get((activation, True), np.nan) for activation in activations]
        bars_without = axis.bar(x - width / 2, without, width, label="without BN")
        bars_with = axis.bar(x + width / 2, with_bn, width, label="with BN")
        axis.set_xticks(x, activations)
        axis.set_title(title)
        axis.set_ylabel("Test accuracy (%)")
        axis.set_ylim(92, 99)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(fontsize=8)
        for bars in (bars_without, bars_with):
            for bar in bars:
                height = bar.get_height()
                if np.isfinite(height):
                    axis.text(
                        bar.get_x() + bar.get_width() / 2,
                        height + 0.05,
                        f"{height:.2f}",
                        ha="center", va="bottom", fontsize=7,
                    )

    fig.suptitle("BatchNorm: without BN vs with BN (test accuracy)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_regularization(results, path):
    results = [r for r in results if r["group"] == "regularization"]
    if not results:
        return
    labels = [r["label"] for r in results]
    x = np.arange(len(labels))
    width = 0.38

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    axes[0].bar(
        x - width / 2,
        [r["train_accuracy"] for r in results],
        width, label="train",
    )
    axes[0].bar(
        x + width / 2,
        [r["test_accuracy"] for r in results],
        width, label="test",
    )
    axes[0].set_xticks(x, labels, rotation=30, ha="right")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title(
        f"Overfitting: train vs test ({results[0]['config']['train_size']:,} samples)"
    )
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25, axis="y")

    for result in results:
        epoch_history = [row for row in result.get("epoch_history", []) if "test_acc" in row]
        if epoch_history:
            axes[1].plot(
                [row["epoch"] for row in epoch_history],
                [row["test_acc"] for row in epoch_history],
                marker="o", markersize=3, label=result["label"],
            )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Test accuracy (%)")
    axes[1].set_title("Test accuracy during training")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_hidden(results, path):
    results = [r for r in results if r["group"] == "hidden"]
    if not results:
        return
    results = sorted(results, key=lambda r: r["config"]["hidden_size"])
    sizes = [r["config"]["hidden_size"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(sizes, [r["test_accuracy"] for r in results], marker="o")
    axes[0].set_xlabel("Hidden size")
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("Test accuracy vs hidden size")
    axes[0].grid(alpha=0.3)

    axes[1].plot(sizes, [r["n_params"] for r in results], marker="o", color="tab:orange")
    axes[1].set_xlabel("Hidden size")
    axes[1].set_ylabel("Parameters")
    axes[1].set_title("Parameter count vs hidden size")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_lr(results, path):
    results = [r for r in results if r["group"] == "lr"]
    if not results:
        return
    fig, axis = plt.subplots(figsize=(7, 4.5))
    for optimizer in list(dict.fromkeys(r["config"]["optimizer"] for r in results)):
        subset = sorted(
            (r for r in results if r["config"]["optimizer"] == optimizer),
            key=lambda r: r["config"]["lr"],
        )
        axis.plot(
            [r["config"]["lr"] for r in subset],
            [r["test_accuracy"] for r in subset],
            marker="o", label=optimizer,
        )
    axis.set_xscale("log")
    axis.set_xlabel("Learning rate")
    axis.set_ylabel("Test accuracy (%)")
    axis.set_title("Learning-rate sensitivity")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_batch(results, path):
    results = [r for r in results if r["group"] == "batch"]
    if not results:
        return
    results = sorted(results, key=lambda r: r["config"]["batch_size"])
    sizes = [r["config"]["batch_size"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(sizes, [r["test_accuracy"] for r in results], marker="o")
    axes[0].set_xlabel("Batch size")
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("Test accuracy vs batch size")
    axes[0].grid(alpha=0.3)

    axes[1].plot(sizes, [r["elapsed_sec"] for r in results], marker="o", color="tab:orange")
    axes[1].set_xlabel("Batch size")
    axes[1].set_ylabel("Training time (s)")
    axes[1].set_title("Training time vs batch size")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_activation_evolution(results, path):
    results = [r for r in results if r["group"] == "activation"]
    if not results:
        return

    best = {}
    for result in results:
        activation = result["config"]["activation"]
        if activation not in best or result["test_accuracy"] > best[activation]["test_accuracy"]:
            best[activation] = result

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for activation in ("relu", "leaky_relu"):
        result = best.get(activation)
        if result is None:
            continue
        rows = [
            row for row in result.get("epoch_history", [])
            if row.get("act_zero_frac") is not None
        ]
        if rows:
            axes[0].plot(
                [row["epoch"] for row in rows],
                [row["act_zero_frac"] for row in rows],
                marker="o", label=activation,
            )

    for activation in ("sigmoid", "tanh"):
        result = best.get(activation)
        if result is None:
            continue
        rows = [
            row for row in result.get("epoch_history", [])
            if row.get("act_saturation_frac") is not None
        ]
        if rows:
            axes[1].plot(
                [row["epoch"] for row in rows],
                [row["act_saturation_frac"] for row in rows],
                marker="o", label=activation,
            )

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Fraction of exact zeros")
    axes[0].set_title("ReLU sparsity during training")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Fraction saturated")
    axes[1].set_title("Sigmoid/Tanh saturation during training")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_epochs(results, path):
    results = [r for r in results if r["group"] == "epochs"]
    if not results:
        return
    results = sorted(results, key=lambda r: r["config"]["epochs"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(
        [r["config"]["epochs"] for r in results],
        [r["test_accuracy"] for r in results],
        marker="o",
    )
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("Test accuracy vs epochs")
    axes[0].grid(alpha=0.3)

    for result in results:
        axes[1].plot(
            range(1, len(result["history"]) + 1),
            result["history"],
            marker="o", markersize=3, label=f"{result['config']['epochs']} epochs",
        )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Train loss")
    axes[1].set_title("Training loss curves")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_plots(results, outdir):
    plot_dir = outdir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    plots = [
        ("01_activation_init_heatmap.png", lambda path: plot_activation_init_heatmap(results, path)),
        ("02_activation_curves.png", lambda path: plot_activation_curves(results, path)),
        ("03_activation_histograms.png", lambda path: plot_activation_histograms(results, path, outdir)),
        ("04_activation_heatmaps.png", lambda path: plot_activation_heatmaps(results, path, outdir)),
        ("05_optimizer_lr.png", lambda path: plot_optimizer_lr(results, path)),
        ("06_optimizer_curves.png", lambda path: plot_optimizer_curves(results, path)),
        ("07_batchnorm.png", lambda path: plot_batchnorm(results, path, outdir)),
        ("08_regularization.png", lambda path: plot_regularization(results, path)),
        ("09_hidden_size.png", lambda path: plot_hidden(results, path)),
        ("10_learning_rate.png", lambda path: plot_lr(results, path)),
        ("11_batch_size.png", lambda path: plot_batch(results, path)),
        ("12_epochs.png", lambda path: plot_epochs(results, path)),
        ("13_activation_evolution.png", lambda path: plot_activation_evolution(results, path)),
    ]
    for filename, plotter in plots:
        try:
            plotter(plot_dir / filename)
        except Exception as error:  # 한 plot이 실패해도 나머지는 저장
            print(f"plot {filename} 실패: {type(error).__name__}: {error}", flush=True)


def print_top_results(results):
    print("\n=== Top results by group ===", flush=True)
    for group in GROUP_ORDER:
        subset = [r for r in results if r["group"] == group]
        if not subset:
            continue
        top = sorted(subset, key=lambda r: r["test_accuracy"], reverse=True)[:5]
        print(f"\n[{group}]", flush=True)
        for result in top:
            print(
                f"  {result['label']:38s} test {result['test_accuracy']:6.2f}% "
                f"train {result['train_accuracy']:6.2f}%",
                flush=True,
            )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="짧은 확인용 실행")
    parser.add_argument("--full", action="store_true", help="전체 실험 실행")
    parser.add_argument(
        "--only", default="all",
        help="실행할 group: all 또는 activation,optimizer,batchnorm,...",
    )
    parser.add_argument("--outdir", default="experiments")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--plots-only", action="store_true",
        help="results.json을 읽어 plot과 summary만 다시 생성",
    )
    args = parser.parse_args()

    quick = args.quick
    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    if args.plots_only:
        results_path = outdir / "results.json"
        if not results_path.exists():
            parser.error(f"{results_path}가 없습니다. 먼저 실험을 실행하세요.")
        with results_path.open(encoding="utf-8") as file:
            results = json.load(file)
        make_plots(results, outdir)
        write_activation_units_csv(results, outdir / "activation_units.csv", outdir)
        write_markdown_summary(results, outdir / "summary.md", outdir)
        print(f"plots/summary regenerated: {outdir}", flush=True)
        return

    selected = GROUP_ORDER if args.only == "all" else [
        group.strip() for group in args.only.split(",") if group.strip()
    ]
    unknown = set(selected) - set(GROUP_ORDER)
    if unknown:
        parser.error(f"unknown group: {sorted(unknown)}")

    print("loading MNIST...", flush=True)
    (x_train, y_train), (x_test, y_test) = load_mnist()
    data = (x_train, y_train, x_test, y_test)
    print(
        f"train {x_train.shape}, test {x_test.shape}, "
        f"mode={'quick' if quick else 'full'}, groups={selected}",
        flush=True,
    )

    epochs = 2 if quick else 10
    results = []
    start = time.perf_counter()

    runners = {
        "activation": lambda: run_activation_experiments(data, outdir, epochs, args.seed, quick),
        "optimizer": lambda: run_optimizer_experiments(data, outdir, epochs, args.seed, quick),
        "batchnorm": lambda: run_batchnorm_experiments(data, outdir, epochs, args.seed, quick),
        "regularization": lambda: run_regularization_experiments(data, outdir, args.seed, quick),
        "hidden": lambda: run_hidden_experiments(data, outdir, epochs, args.seed, quick),
        "lr": lambda: run_lr_experiments(data, outdir, epochs, args.seed, quick),
        "batch": lambda: run_batch_experiments(data, outdir, epochs, args.seed, quick),
        "epochs": lambda: run_epoch_experiments(data, outdir, args.seed, quick),
    }

    for group in selected:
        print(f"\n### {group} ###", flush=True)
        group_results = runners[group]()
        results.extend(group_results)
        write_json(results, outdir / "results.json")

    write_csv(results, outdir / "summary.csv")
    write_epoch_csv(results, outdir / "epoch_metrics.csv")
    write_activation_units_csv(results, outdir / "activation_units.csv", outdir)
    make_plots(results, outdir)
    write_markdown_summary(results, outdir / "summary.md", outdir)

    total_elapsed = time.perf_counter() - start
    print(f"\n전체 실행 시간: {total_elapsed:.1f}s", flush=True)
    print(f"결과: {outdir}", flush=True)
    print_top_results(results)


if __name__ == "__main__":
    main()
