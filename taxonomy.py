import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.preprocessing import normalize

import utils


def groups(root):
    rows = json.loads((root / "calibration/groups.json").read_text())
    labels = np.empty(sum(map(len, rows)), dtype=int)
    for k, group in enumerate(rows):
        labels[group] = k
    return labels


def examples(x, y, order, starts):
    # 분류별로 평균적인 유사도와 가장 비슷한 상품의 유사도를 따로 계산
    n = len(y)
    centers = np.add.reduceat(x[order], starts, axis=0)
    sizes = np.bincount(y)
    norms = np.linalg.norm(centers, axis=1)
    sim = x @ centers.T
    center = sim / norms
    idx = np.arange(n)
    square = norms[y] ** 2 - 2 * sim[idx, y] + 1
    center[idx, y] = (sim[idx, y] - 1) / np.sqrt(square.clip(min=.01))
    near = np.empty_like(center)
    mass = np.empty_like(center)
    density = []
    train = x[order].T.copy()
    position = np.argsort(order)
    for first in range(0, len(x), 512):
        part = slice(first, first + 512)
        scores = x[part] @ train
        rows = np.arange(first, min(n, first + 512))
        scores[rows - first, position[rows]] = -10
        near[part] = np.maximum.reduceat(scores, starts, axis=1)
        density.append(np.partition(scores, [-10, -2], axis=1)[:, [-10, -2]])
        exp = np.exp(15 * scores)
        mass[part] = np.log(np.add.reduceat(exp, starts, axis=1) / sizes)
    mass[idx, y] += np.log(sizes[y] / (sizes[y] - 1))
    return center, near, mass, np.vstack(density)


def ridge(x, y):
    n = len(y)
    # 자기 자신을 뺀 선형 회귀 예측값을 대각 원소로 보정
    z = x[:n]
    gram = z.T @ z
    gram.flat[::len(gram) + 1] += 4
    fit = np.linalg.solve(gram, z.T)
    out = x @ (fit @ np.eye(y.max() + 1, dtype=np.float32)[y])
    h = (fit.T * z).sum(1)
    out[np.arange(n), y] -= h
    out[:n] /= 1 - h[:, None]
    return out


def classify(x, y):
    order = np.argsort(y)
    size = np.bincount(y)
    starts = size.cumsum() - size
    center, near, mass, density = examples(x, y, order, starts)
    linear = ridge(x, y)
    # 분류마다 같은 비중으로 학습. 자주 보인 분류에 유리한 정도도 보정
    n = len(y)
    w = 1 / size[y]
    w /= w.sum()
    raw = [center, near, mass / 15, linear]
    features = np.stack([s[:n] for s in raw], axis=2).astype(np.float64)
    bias = np.log(size / size.mean())

    def objective(param):
        logits = features @ param[:-1] + bias * param[-1]
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -w @ logp[np.arange(n), y]
        error = np.exp(logp)
        error[np.arange(n), y] -= 1
        error *= w[:, None]
        grad = np.einsum("ij,ijk->k", error, features)
        return loss, np.r_[grad, error.sum(0) @ bias]

    init = [8., 4., 10., 12., 0.]
    sol = minimize(objective, init, method="L-BFGS-B", jac=True, options={"maxiter": 32})
    coef = sol.x.astype(np.float32)
    logits = sum(a * b for a, b in zip(raw, coef)) + (bias * coef[-1]).astype(np.float32)
    acc = w @ (logits[:n].argmax(1) == y)
    print("Fitted category", round(acc, 4), round(sol.fun, 4), coef.round(2), flush=True)
    return logits, density


def align(logits, target, strength):
    # 분류별 개수가 예상과 다를 수 있으니 개별 확률을 일부만 조정
    prob = softmax(logits, axis=1)
    aim = len(prob) * target / target.sum()
    for _ in range(16):
        prob *= (aim / prob.sum(0)).astype(np.float32)
        prob /= prob.sum(1, keepdims=True)
    return (1 - strength) * softmax(logits, axis=1) + strength * prob


def agreement(queries, docs, items):
    blocks = []
    for start in range(0, len(items), 96):
        part = slice(start, start + 96)
        q = queries[part]
        p = docs[items[part]]
        match = np.einsum("ik,ijk->ij", q, p)
        norm = np.linalg.norm(q, axis=1)[:, None] * np.linalg.norm(p, axis=2)
        contrast = np.minimum(q[:, None], p).sum(axis=2)
        blocks.append(np.stack([match, match / norm, contrast], 2))
    return np.concatenate(blocks)


def run(root, split):
    folder = root / "taxonomy"
    folder.mkdir(exist_ok=True)
    info = np.load(root / "kernel/features.npz")
    y = groups(root)
    n = len(y)
    size = np.bincount(y)
    gold = info["gold"]
    other = np.setdiff1d(np.arange(50000), gold)
    order = np.r_[gold, other]
    axes = np.load(root / "distribution/axes.npy")
    views = []
    for field in ("doc", "title"):
        raw = info[field].astype(np.float32)
        views.append(normalize((raw - raw.mean(0)) @ axes))
    doc = normalize(np.column_stack(views))[order]
    review = [np.load(root / f"subsets/{k}.npy").astype(np.float32)
              for k in ("train", "test", "validation")]
    query = normalize(np.vstack(review).mean(1))
    if split == "fit":
        for name, matrix in [("item", doc), ("review", query)]:
            logits, density = classify(matrix, y)
            np.savez(folder / f"{name}.npz", logits=logits, density=density)
        return

    d = np.load(folder / "item.npz")["logits"]
    z = np.load(folder / "review.npz")["logits"]
    target = np.select([size < 26, size < 50], [20, 35], 190)
    p = softmax(d, axis=1)
    p[n:] = align(d[n:], 60 + target - size, .75)
    p = p[np.argsort(order)]
    q = z[n:n + 19858] if split == "test" else z[n + 19858:]
    q = align(q, np.ones_like(size), .75) if split == "test" else softmax(q, axis=1)
    np.save(folder / f"{split}_class.npy", q.astype(np.float16))
    np.save(folder / "item_class.npy", p.astype(np.float16))
    items = np.load(root / f"retrieval_100/stream/balance/{split}_input.npz")["items"]
    # 1차는 모든 상품을 똑같이 처리하고, 2차는 이미 아는 분류를 추가
    score = agreement(q, p, items)
    p[gold] *= .2
    p[gold, y] += .8
    known = agreement(q, p, items)
    np.savez(folder / f"{split}.npz", score=score, known=known)
    print("Scored categories", split, score.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=["fit", "validation", "test"], required=True)
    args = parser.parse_args()
    utils.set_seed()
    run(args.output_dir, args.stage)
