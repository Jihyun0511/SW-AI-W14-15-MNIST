# -*- coding: utf-8 -*-
"""
활성화 함수 모음.

[학생 구현 대상]
- ReLU.forward
- ReLU.backward
"""

import numpy as np


class ReLU:
    """
    ReLU(Rectified Linear Unit) 활성화 함수.

    양수는 그대로 통과시키고 음수와 0은 0으로 막습니다.
    이 비선형성이 없으면 Affine을 여러 층 쌓아도 결국 하나의 선형 변환과 같아집니다.

    forward에서 만든 mask는 backward에서 "gradient를 어느 위치로 흘릴지" 결정합니다.
    """

    def __init__(self):
        self.mask = None

    def forward(self, x):
        """
        Args:
            x: 임의 shape의 입력 배열

        Returns:
            x와 같은 shape. x > 0인 위치만 원래 값을 유지하고 나머지는 0입니다.

        주의: 입력 배열 x를 직접 수정하지 마세요. 복사한 배열을 수정해 반환합니다.
        """
        # TODO 1: x <= 0 인 위치를 self.mask에 저장하세요. (backward에서 사용합니다)
        # TODO 2: x를 복사한 뒤 mask 위치를 0으로 만들어 반환하세요.

        self.mask = x <= 0

        out = x.copy()
        out[self.mask] = 0
        return out

    def backward(self, dout):
        """
        Args:
            dout: 다음 층에서 넘어온 gradient. forward 출력과 같은 shape입니다.

        Returns:
            ReLU 입력에 대한 gradient. forward 때 x <= 0이었던 위치는 0입니다.

        생각해 볼 점: 왜 forward의 mask를 그대로 재사용할 수 있을까요?
        """
        # TODO: forward에서 저장한 self.mask를 이용해 gradient가 흐를 위치만 남기세요.

        dx = dout.copy()
        dx[self.mask] = 0
        return dx


class LeakyReLU:
    """Leaky ReLU. (실험용 추가 구현 - 필수 과제 범위 아님)

    x > 0이면 x, x <= 0이면 alpha * x를 반환합니다.
    ReLU와 달리 음수 영역에서도 작은 gradient가 흐릅니다.
    """

    def __init__(self, alpha=0.01):
        self.alpha = alpha
        self.mask = None

    def forward(self, x):
        self.mask = x > 0
        return np.where(self.mask, x, self.alpha * x)

    def backward(self, dout):
        return dout * np.where(self.mask, 1.0, self.alpha)


class Sigmoid:
    """Sigmoid. (실험용 추가 구현 - 필수 과제 범위 아님)

    출력이 0~1로 제한되지만, 포화되면 gradient가 거의 0이 됩니다.
    """

    def __init__(self):
        self.out = None

    def forward(self, x):
        out = np.empty_like(x, dtype=float)
        positive = x >= 0
        out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
        exp_x = np.exp(x[~positive])
        out[~positive] = exp_x / (1.0 + exp_x)
        self.out = out
        return out

    def backward(self, dout):
        return dout * self.out * (1.0 - self.out)


class Tanh:
    """Tanh. (실험용 추가 구현 - 필수 과제 범위 아님)

    출력이 -1~1이고 중심이 0이라 Sigmoid보다 학습이 안정적인 편입니다.
    """

    def __init__(self):
        self.out = None

    def forward(self, x):
        self.out = np.tanh(x)
        return self.out

    def backward(self, dout):
        return dout * (1.0 - self.out ** 2)


class Identity:
    """선형 항등 활성화. (비선형성 효과를 확인하기 위한 대조군)"""

    def forward(self, x):
        return x

    def backward(self, dout):
        return dout
