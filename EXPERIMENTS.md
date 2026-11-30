# 추가 실험 - MNIST 2층 MLP 비교

## 0. 한눈에 보는 결론

- 활성화 함수는 **ReLU/LeakyReLU + He 초기화**가 가장 좋았습니다. Tanh는 약 0.7%p, Sigmoid는 약 4%p, Linear(항등)는 약 4.8%p 낮았습니다.
- 초기화는 **He/Xavier가 우세**했고, `std=0.01`은 조금 부족했으며, `zeros`는 학습이 거의 되지 않았습니다.
- Optimizer는 **Momentum/Adam/AdaGrad가 SGD보다 빠르게 수렴**했지만, learning rate를 SGD에 맞게 올리면 격차가 줄었습니다.
- BatchNorm은 **SGD에서는 도움**이 됐지만, **Adam에서는 test accuracy가 약간 낮아졌습니다**. 즉 optimizer와의 상호작용이 큽니다.
- 1,000개 데이터로 과대적합을 유도했을 때 **Dropout 0.5가 test accuracy를 가장 조금 올리고 gap을 줄였습니다**. Weight decay는 이 설정에서는 도움이 되지 않았고, 1e-2는 underfit이었습니다.
- 개별 최적 설정을 조합한 결과 **Momentum 0.05 + hidden 256 + batch 64 + 20 epochs**가 98.33%였고, 추가 joint search에서 **ReLU/He + SGD 0.5 + hidden 512 + batch 32 + 20 epochs**가 **98.58%**로 가장 높았습니다.

## 1. 실험 설정

| 항목 | 값 |
| --- | --- |
| 데이터 | MNIST 60,000 train / 10,000 test, 0~1 정규화 |
| 모델 | 784 -> Affine -> (BN) -> Activation -> (Dropout) -> Affine -> 10 |
| 기본 설정 | hidden 128, batch 128, SGD 0.1, 10 epochs, seed 0 |
| 지표 | train/test accuracy, cross entropy, epoch loss, 학습 시간 |
| 활성화 통계 | hidden activation의 mean/std/zero/dead unit/saturation |
| 실행 환경 | NumPy CPU, Python 3.14, seed 고정 1회 |

초기화 스케일은 다음과 같습니다. `fan_in`은 앞 층의 차원입니다.

| scheme | W1 (784->128) std | W2 (128->10) std | 설명 |
| --- | ---: | ---: | --- |
| He | 0.0505 | 0.1250 | `sqrt(2 / fan_in)` |
| Xavier | 0.0357 | 0.0884 | `sqrt(1 / fan_in)` |
| small | 0.01 | 0.01 | 고정 표준편차 |
| large | 0.1 | 0.1 | 고정 표준편차 |
| zeros | 0 | 0 | 모든 가중치 0 |

> `large=0.1`은 W1에서는 He보다 크지만, W2에서는 He(0.125)보다 작습니다. “무조건 큰 초기값”이 아니라 **fan-in 대비 스케일**이 중요하다는 점을 보여줍니다.

## 2. 활성화 함수 × 초기화

Test accuracy(%)입니다. 모든 run은 SGD 0.1, 10 epochs, batch 128입니다.

| activation | He (0.051) | Xavier (0.036) | small (0.01) | large (0.1) | zeros (0) | best |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| ReLU | **97.05** | 96.99 | 96.55 | 96.83 | 11.35 | 97.05 (He) |
| LeakyReLU | 97.01 | 97.00 | 96.55 | 96.82 | 11.35 | 97.01 (He) |
| Sigmoid | 93.17 | 93.13 | 92.68 | 93.11 | 34.29 | 93.17 (He) |
| Tanh | 96.36 | 96.14 | 95.97 | 96.36 | 11.35 | 96.36 (He) |
| Linear (항등) | 92.30 | 92.18 | 92.21 | 92.21 | 11.35 | 92.30 (He) |

![activation × init](experiments/plots/01_activation_init_heatmap.png)

### 해석

- **ReLU와 LeakyReLU는 사실상 동률**입니다. 이 정도 깊이에서는 LeakyReLU의 음수 gradient가 큰 이점을 주지 않았습니다.
- **Tanh는 ReLU보다 약 0.7%p 낮았습니다.** 중심이 0이라 학습은 안정적이지만, 포화가 조금씩 늘어납니다.
- **Sigmoid는 약 4%p 낮았습니다.** 미분 최댓값이 0.25라서 gradient가 작고, 포화되면 더 줄어듭니다.
- **Linear는 약 4.8%p 낮았습니다.** 비선형성이 없으면 2층이 사실상 하나의 선형 변환과 같아집니다.
- **He/Xavier가 가장 좋았습니다.** `small=0.01`은 W1 기준 He의 1/5 수준이라 underfit 경향이 보였습니다.
- **`large=0.1`은 ReLU/Tanh에서 큰 손해가 없었습니다.** W2에서는 오히려 He보다 작기 때문입니다. 다만 Sigmoid에서는 포화 가능성이 커집니다.
- **`zeros`는 사실상 실패**했습니다. ReLU/Tanh는 정확히 11.35%(우연 수준)에 머물렀습니다.

### zeros 초기화에서 Sigmoid만 34.29%가 나온 이유

정확히 0인 초기화에서는 모든 hidden unit이 같은 값을 내므로 symmetry가 깨지지 않습니다. ReLU/Tanh는 hidden이 0이라 W2 gradient가 정확히 0이 되어 11.35%에 머뭅니다. 반면 Sigmoid는 hidden이 0.5라서, 부동소수점 오차로 `dlogits`의 batch 합이 완전히 0이 되지 않으면 아주 작은 W2 update가 생깁니다. 이 미세한 비대칭이 10 epoch 동안 증폭되어 34.29%까지 갔습니다.

실제 학습 후 W1 norm은 0 -> 9.00, W2 norm은 0 -> 4.23이었고, W2의 1,280개 원소가 모두 0이 아니게 되었습니다. 이는 “zeros가 늦게라도 학습된다”기보다 **floating-point noise에 의존하는 불안정한 symmetry breaking**으로 보는 것이 맞습니다. 좋은 초기화는 이 비대칭을 처음부터 확실하게 만들어 줍니다.

## 3. 은닉층 활성화 데이터

Best initialization per activation 기준, test 1,000개 샘플의 hidden activation 통계입니다.

| activation | init | test acc | act mean | act std | zero frac | dead unit frac | saturation frac |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU | He | 97.05 | 0.582 | 0.779 | 41.7% | 0.0% | - |
| LeakyReLU | He | 97.01 | 0.577 | 0.779 | 0.0% | 0.0% | - |
| Sigmoid | He | 93.17 | 0.494 | 0.277 | 0.0% | 0.0% | 1.0% |
| Tanh | He | 96.36 | 0.047 | 0.678 | 0.0% | 0.0% | 5.6% |
| Linear | He | 92.30 | -0.012 | 0.711 | 0.0% | 0.0% | - |

- ReLU는 **41.7%가 정확히 0**이지만 dead unit은 0%입니다. 즉 “많이 꺼져 있지만 완전히 죽은 뉴런은 없다”는 뜻입니다.
- Tanh의 saturation은 epoch 1의 0.09%에서 epoch 10의 5.6%로 증가했습니다.
- Sigmoid의 saturation은 0.0016%에서 0.985%로 증가했습니다. 최종 saturation은 낮아 보이지만, Sigmoid 자체의 gradient 상한이 0.25라서 학습이 느립니다.
- Linear는 평균은 0 근처지만 std가 0.711로, 값의 범위가 제한되지 않습니다.

![activation histograms](experiments/plots/03_activation_histograms.png)

![activation heatmaps](experiments/plots/04_activation_heatmaps.png)

![activation evolution](experiments/plots/13_activation_evolution.png)

추가 데이터:

- `experiments/activation_units.csv`: activation별 hidden unit 128개의 mean/std/min/max/zero_frac
- `experiments/activations/*.npz`: 100개 샘플의 실제 hidden activation matrix
- `experiments/epoch_metrics.csv`: epoch별 activation 통계 (mean/std/zero/dead/saturation)

## 4. Optimizer × learning rate

각 optimizer에서 가장 좋았던 learning rate입니다. 모두 ReLU/He, 10 epochs, batch 128입니다.

| optimizer | best lr | test acc | train loss | test loss | time |
| --- | ---: | ---: | ---: | ---: | ---: |
| SGD | 0.5 | 97.51 | 0.0256 | 0.0755 | 2.92s |
| Momentum (0.9) | 0.05 | **97.94** | 0.0220 | 0.0682 | 3.15s |
| AdaGrad | 0.05 | 97.75 | 0.0355 | 0.0756 | 3.34s |
| Adam | 0.001 | 97.87 | 0.0244 | 0.0713 | 4.17s |

전체 learning rate별 결과입니다.

| optimizer | lr | test acc | train loss | test loss |
| --- | ---: | ---: | ---: | ---: |
| SGD | 0.001 | 85.98 | 0.6594 | 0.6317 |
| SGD | 0.01 | 92.64 | 0.2734 | 0.2638 |
| SGD | 0.1 | 97.05 | 0.0840 | 0.0968 |
| SGD | 0.5 | **97.51** | 0.0256 | 0.0755 |
| SGD | 1.0 | 97.41 | 0.0250 | 0.0748 |
| Momentum | 0.001 | 92.59 | 0.2736 | 0.2639 |
| Momentum | 0.01 | 97.03 | 0.0848 | 0.0971 |
| Momentum | 0.05 | **97.94** | 0.0220 | 0.0682 |
| Momentum | 0.1 | 97.76 | 0.0108 | 0.0796 |
| AdaGrad | 0.001 | 92.53 | 0.2867 | 0.2777 |
| AdaGrad | 0.01 | 96.97 | 0.0815 | 0.0996 |
| AdaGrad | 0.05 | **97.75** | 0.0355 | 0.0756 |
| AdaGrad | 0.1 | 97.31 | 0.0320 | 0.0879 |
| Adam | 0.0001 | 95.17 | 0.1665 | 0.1692 |
| Adam | 0.001 | **97.87** | 0.0244 | 0.0713 |
| Adam | 0.01 | 96.76 | 0.0427 | 0.1631 |
| Adam | 0.05 | 93.14 | 0.2561 | 0.3398 |

![optimizer lr](experiments/plots/05_optimizer_lr.png)

![optimizer curves](experiments/plots/06_optimizer_curves.png)

### 해석

- **Momentum/Adam/AdaGrad는 SGD 0.1보다 빨리 수렴**했습니다. 같은 10 epoch에서 train loss가 0.022~0.036 vs SGD 0.1의 0.084입니다.
- 하지만 **SGD도 learning rate를 0.5로 올리면 97.51%**까지 올라갑니다. “optimizer 차이”의 상당 부분은 learning rate tuning 차이입니다.
- Adam은 **lr=0.05에서 93.14%로 크게 나빠졌습니다.** Adam은 높은 learning rate에 민감합니다.
- SGD는 lr=1.0에서도 97.41%로 버텼습니다. 이 문제에서는 SGD가 상대적으로 둔감합니다.
- Adam은 SGD보다 약 1.4배 느렸습니다(4.17s vs 2.92s, 10 epochs).

## 5. BatchNorm

Adam 0.001과 SGD 0.1에서 BN on/off를 비교했습니다. 둘 다 10 epochs, full MNIST입니다.

| activation | Adam no BN | Adam BN | SGD no BN | SGD BN |
| --- | ---: | ---: | ---: | ---: |
| ReLU | 97.87 | 97.67 | 97.05 | **97.79** |
| Tanh | 97.64 | 96.97 | 96.14 | **96.58** |
| Sigmoid | 96.94 | 96.30 | 93.13 | **94.11** |

![batchnorm](experiments/plots/07_batchnorm.png)

### 해석

- **SGD에서는 BN이 일관되게 도움**이 됐습니다: ReLU +0.74%p, Tanh +0.44%p, Sigmoid +0.98%p.
- **Adam에서는 BN이 test accuracy를 조금 낮췄습니다**: ReLU -0.20%p, Tanh -0.67%p, Sigmoid -0.64%p.
- BN은 train accuracy를 크게 올렸습니다(예: ReLU 97.72% -> 99.25%). 즉 **더 빨리 학습되지만, 이 작은 2층 모델에서는 일반화까지 좋아지지는 않았습니다.**
- 결론: BN은 “항상 정확도를 올리는 마법”이 아니라 **optimizer, learning rate, 깊이에 따라 효과가 달라지는 도구**입니다. 특히 Adam처럼 이미 조건이 좋은 optimizer에서는 효과가 작거나 음수일 수 있습니다.

## 6. Regularization: Dropout과 Weight Decay

Full MNIST 대신 **1,000개 train 샘플**만 사용하고, hidden 256, Adam 0.001, 30 epochs로 과대적합을 유도했습니다. Test는 full 10,000개입니다.

| setting | train acc | test acc | gap | best test acc @ epoch |
| --- | ---: | ---: | ---: | --- |
| none | 100.00 | 90.36 | 9.64 | 90.36 @ 30 |
| dropout 0.2 | 100.00 | 90.57 | 9.43 | 90.60 @ 29 |
| dropout 0.5 | 99.70 | **90.70** | **9.00** | 90.70 @ 30 |
| wd 1e-4 | 100.00 | 90.23 | 9.77 | 90.26 @ 28 |
| wd 1e-3 | 100.00 | 90.21 | 9.79 | 90.24 @ 28 |
| wd 1e-2 | 99.20 | 89.79 | 9.41 | 89.79 @ 30 |
| dropout 0.2 + wd 1e-3 | 100.00 | 90.51 | 9.49 | 90.56 @ 28 |

![regularization](experiments/plots/08_regularization.png)

### 해석

- **Dropout 0.5가 가장 좋았습니다.** test accuracy +0.34%p, gap 9.64 -> 9.00입니다. 효과는 크지 않지만 방향은 일관됩니다.
- **Weight decay 단독은 도움이 되지 않았습니다.** 1e-4/1e-3은 거의 변화가 없고, 1e-2는 train accuracy까지 떨어뜨려 underfit입니다.
- Dropout 0.2 + wd 1e-3은 dropout 단독보다 낮았습니다. **regularization을 많이 겹친다고 항상 좋아지는 것은 아닙니다.**
- 30 epoch까지 test accuracy가 계속 조금씩 오르고 있습니다. 즉 이 설정은 “test가 떨어지는 전형적인 overfitting”보다는 **train-test gap이 큰 상태**입니다. Early stopping만으로는 큰 이득이 없을 수 있습니다.
- Weight decay는 Adam의 L2 방식으로 구현했습니다. AdamW(decoupled weight decay)와는 다르므로, weight decay의 결론은 구현 방식에도 의존합니다.

## 7. Hyperparameter

### Hidden size (Adam 0.001, 10 epochs)

| hidden | params | test acc | time |
| ---: | ---: | ---: | ---: |
| 16 | 12,730 | 94.96 | 1.28s |
| 32 | 25,450 | 96.27 | 1.66s |
| 64 | 50,890 | 97.12 | 2.40s |
| 128 | 101,770 | 97.87 | 4.02s |
| 256 | 203,530 | **98.02** | 9.14s |
| 512 | 407,050 | 97.98 | 19.78s |

![hidden size](experiments/plots/09_hidden_size.png)

- 128 -> 256에서 +0.15%p지만 parameter는 2배, 시간은 2.3배입니다.
- 256 -> 512는 오히려 -0.04%p입니다. **수익 체감**이 뚜렷합니다.

### Learning rate

| optimizer | lr | test acc |
| --- | ---: | ---: |
| SGD | 0.001 | 85.98 |
| SGD | 0.01 | 92.64 |
| SGD | 0.05 | 96.01 |
| SGD | 0.1 | 97.05 |
| SGD | 0.5 | **97.51** |
| SGD | 1.0 | 97.41 |
| Adam | 0.0001 | 95.17 |
| Adam | 0.001 | **97.87** |
| Adam | 0.01 | 96.76 |
| Adam | 0.05 | 93.14 |

![learning rate](experiments/plots/10_learning_rate.png)

### Batch size (SGD 0.1, 10 epochs)

| batch | test acc | time |
| ---: | ---: | ---: |
| 16 | 97.74 | 5.72s |
| 32 | 97.59 | 4.01s |
| 64 | 97.65 | 3.14s |
| 128 | 97.05 | 2.75s |
| 256 | 95.95 | 2.86s |
| 512 | 94.53 | 2.11s |

![batch size](experiments/plots/11_batch_size.png)

- 작은 batch가 정확도는 높지만 느립니다. epoch를 고정한 비교라서 **batch가 작을수록 update 횟수가 많다**는 점을 감안해야 합니다.
- Batch 512는 가장 빠르지만 정확도 손실이 큽니다.

### Epochs (SGD 0.1)

| epochs | test acc | last train loss |
| ---: | ---: | ---: |
| 1 | 92.53 | 0.4561 |
| 2 | 93.75 | 0.2478 |
| 5 | 96.15 | 0.1464 |
| 10 | 97.05 | 0.0903 |
| 20 | 97.60 | 0.0493 |

![epochs](experiments/plots/12_epochs.png)

- 10 epoch 이후로는 이득이 작습니다(+0.55%p for 2x epochs).

## 8. 개별 최적 조합

| config | train acc | test acc | test loss | time |
| --- | ---: | ---: | ---: | ---: |
| Adam 0.001, hidden 256, batch 128, 20 epochs | 99.89 | 97.93 | 0.0851 | 22.5s |
| **Momentum 0.05, hidden 256, batch 64, 20 epochs** | 100.00 | **98.33** | 0.0627 | 12.9s |
| SGD 0.5 + BN, hidden 256, batch 64, 20 epochs | 99.93 | 98.28 | 0.0703 | 13.6s |

- 개별 실험에서 좋았던 설정을 그대로 합치면 항상 좋아지는 것은 아닙니다. Adam + hidden 256 + 20 epochs는 97.93%로, 10 epoch의 98.02%보다 낮았습니다.
- 이 3개 중에서는 **Momentum 0.05 + hidden 256 + batch 64 + 20 epochs = 98.33%**가 가장 좋았습니다.
- SGD + BN 조합도 98.28%로 거의 동일했습니다. BN이 SGD의 불안정성을 보완한 예로 볼 수 있습니다.

### 8.1 Joint search (추가 탐색)

30개 조합을 단계적으로 탐색했습니다. activation/optimizer → hidden/batch → learning rate → BN/dropout → 30 epochs 순서입니다.

| config | test acc | test loss |
| --- | ---: | ---: |
| **ReLU, SGD 0.5, hidden 512, batch 32, 20 epochs** | **98.58%** | 0.0657 |
| ReLU, SGD 0.3, hidden 512, batch 32, 20 epochs | 98.56% | 0.0576 |
| ReLU, SGD 0.5, hidden 512, batch 64, 20 epochs | 98.47% | 0.0586 |
| ReLU, SGD 0.5, hidden 512, batch 32, 20 epochs + BN | 98.46% | 0.0678 |
| ReLU, SGD 0.5, hidden 256, batch 32, 20 epochs | 98.40% | 0.0725 |
| 이전 best: Momentum 0.05, hidden 256, batch 64, 20 epochs | 98.33% | 0.0627 |

- 새 best는 **ReLU/He + SGD 0.5 + hidden 512 + batch 32 + 20 epochs = 98.58%**입니다.
- hidden 256/batch 64에서는 Momentum이 앞섰지만, hidden 512/batch 32에서는 SGD가 앞섰습니다. **hyperparameter 상호작용**이 큽니다.
- BN/dropout/weight decay를 추가하면 오히려 낮아졌고, 30 epoch도 98.58%로 동일했습니다.
- test accuracy로 조합을 선택했고 seed 0 1회라서, **98.58 vs 98.33은 noise일 수 있습니다.**

## 9. 해석할 때 주의할 점

- **모든 결과는 seed 0, 1회 실행**입니다. 0.5%p 이하 차이는 seed noise일 수 있습니다. 결론을 강하게 만들려면 seed 3~5개로 반복하는 것이 좋습니다.
- MNIST는 쉬운 데이터이고, 모델은 2층 MLP입니다. 더 깊은 CNN/ResNet에서는 activation/BN/optimizer의 효과가 달라질 수 있습니다.
- BatchNorm 비교는 Adam 0.001과 SGD 0.1 두 setting만 확인했습니다. learning rate를 더 세밀하게 바꾸면 결론이 달라질 수 있습니다.
- Batch size 비교는 epoch 수를 고정했으므로 **계산량이 동일하지 않습니다**. “같은 시간” 비교가 필요하면 epoch이나 learning rate를 조정해야 합니다.
- Weight decay는 L2 방식이며 AdamW가 아닙니다.
- Activation 통계는 test 1,000개 샘플 기준입니다. Full test로 다시 계산해도 큰 차이는 없을 것으로 보지만, 절대값은 달라질 수 있습니다.
- Joint search도 **test accuracy로 조합을 선택**했습니다. test-set selection bias가 있으므로, 엄밀한 비교는 validation split + multi-seed로 다시 해야 합니다.

## 10. 파일과 재현 방법

| 파일 | 내용 |
| --- | --- |
| `tools/experiments.py` | 전체 실험 runner |
| `experiments/results.json` | run별 config/history/activation 통계 원본 |
| `experiments/summary.csv` | run별 요약 표 |
| `experiments/summary.md` | 자동 생성 표와 plot 링크 |
| `experiments/epoch_metrics.csv` | epoch별 test/activation 통계 |
| `experiments/activation_units.csv` | hidden unit별 활성화 통계 |
| `experiments/bn_sgd.csv` | BN × SGD 추가 비교 |
| `experiments/best_combo.csv` | 최적 조합 3개 |
| `experiments/joint_search.csv`, `experiments/joint_search.json` | 추가 joint search 30개 run |
| `experiments/plots/` | 비교 plot 원본 (17개) |
| `experiments/activations/*.npz` | 100개 샘플의 실제 hidden activation |
| `tools/joint_search.py`, `tools/plot_joint_search.py` | joint search와 plot 코드 |

```bash
# 18초 정도의 빠른 확인
python tools/experiments.py --quick

# 전체 실험 (약 274초)
python tools/experiments.py --full

# 결과 JSON에서 plot/summary만 다시 생성
python tools/experiments.py --plots-only

# 추가 joint search (약 8~10분)
python tools/joint_search.py
python tools/plot_joint_search.py
```

전체 실험은 `experiments/run_full.log`, joint search는 `experiments/joint_search.log`에 실행 로그를 남깁니다.
