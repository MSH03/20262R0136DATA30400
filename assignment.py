import numpy as np


def availability(items, strength, odds, steps=25):
    # 다른 질문이 이 상품을 고를 가능성이 높을수록 내 후보에서는 점수를 낮춤
    available = odds[items] / (1 + odds[items])
    for _ in range(steps):
        values = strength * available
        other = values.sum(axis=1, keepdims=True) - values
        request = strength / np.maximum(other, 1e-12)
        demand = np.bincount(items.ravel(), weights=request.ravel(), minlength=len(odds))
        # 내 질문이 보낸 요청은 경쟁 상대에서 뺌
        others = np.maximum(demand[items] - request, 0)
        estimate = 1 / (1 / odds[items] + others)
        available = (available + estimate) / 2
    return available
