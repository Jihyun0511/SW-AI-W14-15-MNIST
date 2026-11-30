# Experiment summary

2층 MLP, MNIST 60,000 train / 10,000 test. 별도 표기가 없으면 batch 128, seed 0, SGD 0.1, 10 epochs입니다.

## 1. Activation × initialization (test accuracy %)

| activation | he | xavier | small | large | zeros | best |
| --- | --- | --- | --- | --- | --- | --- |
| relu | 97.05 | 96.99 | 96.55 | 96.83 | 11.35 | 97.05 (he) |
| leaky_relu | 97.01 | 97.00 | 96.55 | 96.82 | 11.35 | 97.01 (he) |
| sigmoid | 93.17 | 93.13 | 92.68 | 93.11 | 34.29 | 93.17 (he) |
| tanh | 96.36 | 96.14 | 95.97 | 96.36 | 11.35 | 96.36 (he) |
| linear | 92.30 | 92.18 | 92.21 | 92.21 | 11.35 | 92.30 (he) |

### Best initialization per activation: final activation statistics

| activation | init | test acc | train acc | act mean | act std | zero frac | dead unit frac | saturation frac |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| relu | he | 97.05 | 97.72 | 0.582 | 0.779 | 0.417 | 0.000 | - |
| leaky_relu | he | 97.01 | 97.69 | 0.577 | 0.779 | 0.000 | 0.000 | - |
| sigmoid | he | 93.17 | 93.00 | 0.494 | 0.277 | 0.000 | 0.000 | 0.010 |
| tanh | he | 96.36 | 96.82 | 0.047 | 0.678 | 0.000 | 0.000 | 0.056 |
| linear | he | 92.30 | 92.80 | -0.012 | 0.711 | 0.000 | 0.000 | - |

## 2. Optimizer × learning rate

| optimizer | lr | test acc | train loss | test loss | time (s) |
| --- | --- | --- | --- | --- | --- |
| adagrad | 0.001 | 92.53 | 0.2867 | 0.2777 | 3.32 |
| adagrad | 0.01 | 96.97 | 0.0815 | 0.0996 | 3.43 |
| adagrad | 0.05 | 97.75 | 0.0355 | 0.0756 | 3.34 |
| adagrad | 0.1 | 97.31 | 0.0320 | 0.0879 | 3.24 |
| adam | 0.0001 | 95.17 | 0.1665 | 0.1692 | 4.05 |
| adam | 0.001 | 97.87 | 0.0244 | 0.0713 | 4.17 |
| adam | 0.01 | 96.76 | 0.0427 | 0.1631 | 3.96 |
| adam | 0.05 | 93.14 | 0.2561 | 0.3398 | 3.74 |
| momentum | 0.001 | 92.59 | 0.2736 | 0.2639 | 3.05 |
| momentum | 0.01 | 97.03 | 0.0848 | 0.0971 | 3.11 |
| momentum | 0.05 | 97.94 | 0.0220 | 0.0682 | 3.15 |
| momentum | 0.1 | 97.76 | 0.0108 | 0.0796 | 3.08 |
| sgd | 0.001 | 85.98 | 0.6594 | 0.6317 | 2.89 |
| sgd | 0.01 | 92.64 | 0.2734 | 0.2638 | 2.82 |
| sgd | 0.1 | 97.05 | 0.0840 | 0.0968 | 2.88 |
| sgd | 0.5 | 97.51 | 0.0256 | 0.0755 | 2.92 |

## 3. BatchNorm

| activation | batch norm | train acc | test acc | test loss |
| --- | --- | --- | --- | --- |
| relu | False | 99.41 | 97.87 | 0.0713 |
| relu | True | 99.74 | 97.67 | 0.0810 |
| sigmoid | False | 97.91 | 96.94 | 0.1016 |
| sigmoid | True | 97.86 | 96.30 | 0.1307 |
| tanh | False | 99.33 | 97.64 | 0.0756 |
| tanh | True | 99.53 | 96.97 | 0.0983 |

## 4. Regularization (1,000 train samples, 30 epochs)

| setting | train acc | test acc | gap | best test acc @ epoch |
| --- | --- | --- | --- | --- |
| none | 100.00 | 90.36 | 9.64 | 90.36 @ 30 |
| dropout=0.2 | 100.00 | 90.57 | 9.43 | 90.60 @ 29 |
| dropout=0.5 | 99.70 | 90.70 | 9.00 | 90.70 @ 30 |
| wd=1e-4 | 100.00 | 90.23 | 9.77 | 90.26 @ 28 |
| wd=1e-3 | 100.00 | 90.21 | 9.79 | 90.24 @ 28 |
| wd=1e-2 | 99.20 | 89.79 | 9.41 | 89.79 @ 30 |
| dropout=0.2+wd=1e-3 | 100.00 | 90.51 | 9.49 | 90.56 @ 28 |

## 5. Hidden size (Adam 0.001)

| hidden size | parameters | test acc | time (s) |
| --- | --- | --- | --- |
| 16 | 12,730 | 94.96 | 1.28 |
| 32 | 25,450 | 96.27 | 1.66 |
| 64 | 50,890 | 97.12 | 2.40 |
| 128 | 101,770 | 97.87 | 4.02 |
| 256 | 203,530 | 98.02 | 9.14 |
| 512 | 407,050 | 97.98 | 19.78 |

## 6. Learning rate

| optimizer | lr | test acc | train loss |
| --- | --- | --- | --- |
| adam | 0.0001 | 95.17 | 0.1665 |
| adam | 0.001 | 97.87 | 0.0244 |
| adam | 0.01 | 96.76 | 0.0427 |
| adam | 0.05 | 93.14 | 0.2561 |
| sgd | 0.001 | 85.98 | 0.6594 |
| sgd | 0.01 | 92.64 | 0.2734 |
| sgd | 0.05 | 96.01 | 0.1331 |
| sgd | 0.1 | 97.05 | 0.0840 |
| sgd | 0.5 | 97.51 | 0.0256 |
| sgd | 1 | 97.41 | 0.0250 |

## 7. Batch size (SGD 0.1)

| batch size | test acc | time (s) |
| --- | --- | --- |
| 16 | 97.74 | 5.72 |
| 32 | 97.59 | 4.01 |
| 64 | 97.65 | 3.14 |
| 128 | 97.05 | 2.75 |
| 256 | 95.95 | 2.86 |
| 512 | 94.53 | 2.11 |

## 8. Epochs (SGD 0.1)

| epochs | test acc | last train loss |
| --- | --- | --- |
| 1 | 92.53 | 0.4561 |
| 2 | 93.75 | 0.2478 |
| 5 | 96.15 | 0.1464 |
| 10 | 97.05 | 0.0903 |
| 20 | 97.60 | 0.0493 |

## Plots

![activation × init](plots/01_activation_init_heatmap.png)

![activation curves](plots/02_activation_curves.png)

![activation histograms](plots/03_activation_histograms.png)

![activation heatmaps](plots/04_activation_heatmaps.png)

![optimizer lr](plots/05_optimizer_lr.png)

![optimizer curves](plots/06_optimizer_curves.png)

![batchnorm](plots/07_batchnorm.png)

![regularization](plots/08_regularization.png)

![hidden size](plots/09_hidden_size.png)

![learning rate](plots/10_learning_rate.png)

![batch size](plots/11_batch_size.png)

![epochs](plots/12_epochs.png)

![activation evolution](plots/13_activation_evolution.png)
