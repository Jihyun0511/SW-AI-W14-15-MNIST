# REPORT - NumPy 신경망으로 손글씨 숫자 인식

## 0. 반·팀원

| 반 | 팀명 | 팀원 |
| --- | --- | --- |
| 302 | 01 | 유지현 김예훈 이도겸 |


## 1. 전체 학습 흐름

실제 실행한 batch의 shape입니다. (B=128, H=128)

```text
x_batch                       (B=128, 784)
-> Affine 1                   (B=128, H=128)
-> ReLU                       (B=128, H=128)
-> Affine 2 / logits          (B=128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (B=128, 10)
-> Affine 2 backward          dW2 (H=128, 10) / db2 (10,) / dA (B=128, H=128)
-> ReLU backward              dH (B=128, H=128)
-> Affine 1 backward          dW1 (784, H=128) / db1 (H=128,) / dX (B=128, 784)
-> optimizer update
```

`Forward -> Loss -> Backward -> Update` 순서여야 하는 이유:

- Forward가 logits를 만들어야 Loss를 계산할 수 있습니다.
- Loss와 정답을 비교해야 `dlogits`가 나오고, 그 gradient가 있어야 Backward가 각 층의 gradient를 계산할 수 있습니다.
- 모든 gradient가 준비된 뒤에 Update해야 같은 미니배치의 gradient를 일관되게 사용할 수 있습니다. 순서가 바뀌면 이전 batch의 gradient로 갱신하게 됩니다.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape: `X (B, D_in) @ W (D_in, D_out) + b (D_out,) -> Y (B, D_out)`
- `dW = x.T @ dout`이 되는 이유: `Y[b, j] = sum_i X[b, i] W[i, j] + b[j]`이므로 `∂L/∂W[i, j] = sum_b X[b, i] dout[b, j]`입니다. batch 방향으로 gradient를 합산하는 것이 `X.T @ dout`입니다.
- `db`를 batch 방향으로 합산하는 이유: bias는 모든 샘플에 같은 값으로 더해지므로 `∂L/∂b[j] = sum_b dout[b, j]`입니다.
- forward 입력을 저장해야 하는 이유: `dW` 계산에 `X`가 필요하고, backward 시점에는 입력이 이미 다음 층으로 넘어가 있기 때문입니다.

### 2.2 ReLU

- forward에서 저장한 mask: `x <= 0`인 위치를 `True`로 저장합니다.
- backward에서 gradient가 0이 되는 위치와 이유: forward에서 `x <= 0`이었던 위치입니다. ReLU의 미분은 `x > 0`일 때 1, `x <= 0`일 때 0이므로 그 위치의 gradient를 0으로 막습니다. `x = 0`은 미분 불가능하지만 구현에서는 0으로 선택합니다.

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이: logits는 정규화되지 않은 점수이고, softmax를 통과한 값이 클래스별 확률입니다.
- max-shift를 적용한 이유: `exp`는 큰 값에서 overflow가 나므로 행별 최댓값 `c`를 빼서 계산합니다. `softmax(x - c) = softmax(x)`이므로 결과는 같습니다.
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유: softmax 결과가 모든 클래스에서 `1/10`이고, 정답 클래스 확률도 `1/10`이므로 `-log(1/10) = ln(10) ≈ 2.3026`입니다.
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미: Softmax와 Cross Entropy를 합성하면 각 logit에 대한 gradient가 예측 확률과 정답 분포의 차이로 단순해집니다. batch 평균 손실을 사용했으므로 `batch_size`로 나눕니다.
- `log(0)` 방지: `np.clip(prob, 1e-7, 1.0)`으로 확률에 하한을 둡니다. `log(prob + 1e-7)`은 backward 식과 미세하게 달라져 gradient check 오차가 커질 수 있습니다.

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유: gradient는 손실이 가장 크게 증가하는 방향이므로, 그 반대 방향으로 이동하면 손실이 감소합니다.
- 파라미터를 제자리에서 갱신해야 하는 이유: `TwoLayerNet`의 layer들이 `params` dict와 같은 배열 객체를 공유합니다. `params[key] = ...`로 새 배열을 대입하면 layer는 예전 배열을 계속 보게 되어 학습이 반영되지 않습니다. `params[key] -= ...`로 내용을 직접 바꿉니다.
- 한 미니배치에서 실행한 네 단계:
  1. `logits = model.forward(x_batch, train=True)`
  2. `loss = criterion.forward(logits, y_batch)`
  3. `model.backward(criterion.backward())`
  4. `optimizer.update(model.params, model.grads)`

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | `pytest tests/test_affine.py tests/test_relu.py tests/test_softmax_with_loss.py tests/test_gradient_check.py -q` | 26 passed | 값과 shape |
| 초기 loss | logits 0, 8x10 | 2.302585 | `ln(10)`과 출력층 forward |
| gradient check | hidden 16, 8 samples, num_checks 6 | 통과, 최대 상대 오차 0.00e+00 | 해석적 gradient와 수치 미분 일치 |
| 학습 Smoke | synthetic 1000, Adam 0.001, 5 epochs, batch 128 | loss 1.6504 -> 0.0071, 정확도 100% | 네 단계 연결과 loss 감소 |
| parameter 변화 | 같은 Smoke | W1 0.034848, b1 0.024800, W2 0.032451, b2 0.022025 (max abs delta) | 모든 파라미터 갱신 |
| 전체 테스트 | `pytest tests/ -q` | 36 passed | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 |
| 첫 epoch train loss | 0.4561 |
| 마지막 epoch train loss | 0.0903 |
| 관찰한 test accuracy | 97.05% |
| 실행 시간 | 약 2.8초 (10 epochs) |

epoch별 train loss와 test accuracy:

| epoch | train loss | test accuracy |
| ---: | ---: | ---: |
| 1 | 0.4561 | 92.53% |
| 2 | 0.2478 | 93.75% |
| 3 | 0.1990 | 95.07% |
| 4 | 0.1681 | 95.60% |
| 5 | 0.1464 | 96.15% |
| 6 | 0.1300 | 96.37% |
| 7 | 0.1169 | 96.58% |
| 8 | 0.1067 | 96.84% |
| 9 | 0.0979 | 96.98% |
| 10 | 0.0903 | 97.05% |

train loss는 epoch 동안의 batch loss 평균이고, test accuracy는 epoch 종료 후 test 10,000개로 평가한 값입니다. 학습 전 test accuracy는 9.87%였고, 10 epoch 후 97.05%로 올랐습니다. 전체 10,000개 중 295개는 여전히 틀렸습니다.

## 5. 참고와 AI 사용

| 출처 | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| AI | `Affine`, `ReLU`, `SoftmaxWithLoss`, `SGD`, `train()` 구현 | README의 AI 활용 방침과 테스트 조건을 확인한 뒤 AI에 구현을 요청 | `pytest tests/ -q` 36 passed, gradient check 최대 상대 오차 0.00e+00 |
| AI | 수식과 shape 설명 | 작은 배열과 shape trace로 중간값 확인 | `python tools/selfcheck.py --all` |
| AI | 비교 실험 설계와 결과 분석 | 고정 baseline을 먼저 재현 | 150+ run, 18개 plot, `experiments/` |
| 교재 | 『밑바닥부터 시작하는 딥러닝』 1~6장의 Affine/ReLU/Softmax/역전파 | 해당 절의 수식과 shape을 정리 | 코드, 단위 테스트, gradient check로 대조 |

> Affine/ReLU와 optimizer 수식은 『밑바닥부터 시작하는 딥러닝』의 레이어 구현을 참고했고, `TwoLayerNet` 조립, 학습 루프, 초기화, gradient check는 과제 템플릿 구조에 맞게 재구성했습니다.

## 6. 추가 실험

> 공통 조건: full MNIST 60,000 train / 10,000 test, 2층 MLP, seed 0, test accuracy 기준. 별도 표기가 없으면 10 epochs, batch 128, SGD 0.1입니다.

### 1. 실험 환경 검증

- ReLU/He, SGD 0.1, 10 epochs로 baseline을 다시 실행했습니다.
- 결과: **97.05%** — 과제 고정 baseline과 동일합니다.
- 실험 runner가 baseline을 재현했으므로, 아래 비교도 같은 조건에서 읽을 수 있습니다.

### 2. 활성화 함수 × 초기화

![activation × init](experiments/plots/01_activation_init_heatmap.png)

| activation | He (0.051) | Xavier (0.036) | small (0.01) | large (0.1) | zeros (0) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ReLU | **97.05** | 96.99 | 96.55 | 96.83 | 11.35 |
| LeakyReLU | **97.01** | 97.00 | 96.55 | 96.82 | 11.35 |
| Sigmoid | **93.17** | 93.13 | 92.68 | 93.11 | 34.29 |
| Tanh | **96.36** | 96.14 | 95.97 | 96.36 | 11.35 |
| Linear | **92.30** | 92.18 | 92.21 | 92.21 | 11.35 |

> 괄호는 W1(784→128) std입니다. W2(128→10)는 He 0.125, Xavier 0.088입니다. 회색 셀은 90% 미만입니다.

- ReLU/LeakyReLU + He가 가장 좋았습니다.
- Sigmoid는 gradient 상한 0.25와 포화 때문에 약 4%p 낮습니다.
- Linear는 비선형성이 없어 2층이 사실상 1층 선형 모델이 됩니다.
- `zeros` 초기화는 ReLU/Tanh가 11.35%에 머물렀고, Sigmoid만 floating-point 비대칭으로 34.29%까지 느리게 올라갔습니다.

![activation histograms](experiments/plots/03_activation_histograms.png)

- ReLU: 41.7%가 0이지만 dead unit은 0%
- Tanh: saturation 5.6%
- Sigmoid: saturation 1.0%
- Linear: std 0.711, 값의 범위가 제한되지 않음

### 3. Optimizer × learning rate

![optimizer lr](experiments/plots/05_optimizer_lr.png)

| optimizer | best lr | test accuracy |
| --- | ---: | ---: |
| Momentum | 0.05 | 97.94% |
| Adam | 0.001 | 97.87% |
| AdaGrad | 0.05 | 97.75% |
| SGD | 0.5 | 97.51% |

- 각 optimizer에서 가장 좋았던 learning rate 기준입니다.
- SGD 0.1 baseline은 97.05%, SGD도 0.5로 올리면 97.51%입니다.
- Momentum/Adam/AdaGrad는 10 epoch 안에 더 빨리 수렴합니다.
- Adam은 lr=0.05에서 93.14%로 크게 떨어져 high learning rate에 민감합니다.
- 그래프의 x축은 log scale이고, ★가 각 optimizer의 best lr입니다. **Momentum(주황)은 0.05, Adam(빨강)은 0.001**입니다.

![optimizer curves](experiments/plots/06_optimizer_curves.png)

### 4. BatchNorm

![batchnorm](experiments/plots/07_batchnorm.png)

- **SGD에서는 BN이 도움** (+0.44~0.98%p).
- **Adam에서는 test accuracy가 조금 하락** (-0.2~-0.67%p).
- BN은 train accuracy를 올리지만, 항상 test accuracy까지 올리지는 않습니다.

### 5. Regularization

full 데이터에서는 과대적합이 작아 regularization 효과가 잘 보이지 않습니다. 그래서 train 1,000개만 사용해 train accuracy는 약 100%, test accuracy는 약 90%가 되도록 일부러 gap을 만들었습니다.

![regularization](experiments/plots/08_regularization_simple.png)

- `none`, `dropout 0.5`, `weight decay 1e-2`만 대표로 비교했습니다.
- dropout 0.5를 켜도 test accuracy는 약 90%로 거의 같았습니다.
- weight decay 1e-2는 train accuracy까지 떨어뜨려 underfit 경향을 보였습니다.
- 작은 데이터에서도 dropout 효과는 크지 않습니다. MNIST가 쉬운 편이기 때문입니다.
- 자세한 설정별 수치는 `EXPERIMENTS.md`와 `experiments/`에 있습니다.

### 6. Epoch를 늘리면

![epoch vs train loss / test accuracy](experiments/plots/15_train_loss_accuracy.png)

- train loss는 전체적으로 감소하지만 test accuracy는 30~50 epoch에서 97.8~98.1%로 정체됩니다.
- Adam은 epoch 34, 43, 56, 72, 89에서 train loss spike가 보이고, 같은 epoch의 test accuracy도 잠깐 떨어집니다.
- 원인은 고정 lr=1e-3에서 Adam의 adaptive step이 좁은 최소점을 일시적으로 벗어나는 최적화 불안정성으로 보입니다. lr=1e-4에서는 spike가 사라집니다.
- 10 → 20 epoch: 97.05% → 97.60%, 오답 295 → 240, test loss 0.0968 → 0.0753.
- 100 epoch: train loss는 더 내려가지만 test loss는 증가합니다 (SGD 0.0674→0.0751, Adam 0.0713→0.1262). **낮은 train loss가 좋은 일반화를 보장하지 않습니다.**

### 7. 결과

![epoch sweep best](experiments/plots/18_epoch_sweep_best.png)

여러 hyperparameter 조합을 20 epoch까지 돌려본 결과, 가장 좋았던 조합은:

**LeakyReLU + Momentum 0.05 + hidden 512 + batch 32 + 20 epochs = 98.67%** (test loss 0.0677)

- baseline 97.05% 대비 +1.62%p입니다.
- 36개 config × 20 epoch 중 best-epoch 기준입니다.
- 다만 이 값은 test set에서 가장 좋았던 결과라, **이 test case에만 맞는 값일 수 있습니다.** validation split과 multi-seed로 확인이 필요합니다.

### 요약

| 실험 | 결론 |
| --- | --- |
| Baseline 재현 | 97.05% |
| Activation | ReLU/LeakyReLU > Tanh > Sigmoid > Linear |
| Optimizer | Momentum 0.05 97.94% > Adam 0.001 97.87% > AdaGrad 0.05 97.75% > SGD 0.5 97.51% |
| BatchNorm | SGD +0.44~0.98%p, Adam -0.2~-0.67%p |
| Regularization | 작은 데이터에서도 dropout 효과는 크지 않음 (test ~90%) |
| Best result | **LeakyReLU + Momentum 0.05 + hidden 512 + batch 32 + 20 epochs = 98.67%** |

### 참고 파일

- `EXPERIMENTS.md`: 전체 실험 설명
- `experiments/summary.csv`, `experiments/results.json`: 전체 run 데이터
- `experiments/epoch_sweep.csv`: 36개 config × 20 epoch sweep
- `experiments/plots/`: 이 문서에 넣은 그래프 원본
- `experiments/long_epochs.csv`: long-epoch/spike 진단 데이터

## 7. 회고

### 이해한 개념

- Affine의 `dW = X.T @ dout`, `db = sum(dout, axis=0)`, `dX = dout @ W.T`
- ReLU의 mask와 gradient 차단
- Softmax+Cross Entropy의 `(확률 - one-hot) / B`
- SGD의 제자리 갱신과 Forward → Loss → Backward → Update 순서

### 남은 질문

- BatchNorm/Dropout의 내부 계산
- 정확도가 가장 높은 조합을 찾는 과정 자체가 test set에 과대적합되는 것은 아닌가?

### 다시 구현한다면

- train / validation / test를 나누고, validation으로 hyperparameter와 epoch를 고른 뒤 test는 마지막에 한 번만 평가하기
- 상위 3개 config는 seed 3~5개로 반복해 평균 ± 표준편차로 비교하기
- early stopping은 validation loss 기준으로 하기
