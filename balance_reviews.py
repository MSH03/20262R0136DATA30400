import argparse
import json
from pathlib import Path

import numpy as np

import assignment
import utils


def difference(a, b, smooth, vector=False):
    # 같은 상품의 리뷰를 무작위로 두 묶음으로 나눴을 때 평균 차이의 제곱 기댓값
    n, m = a.shape[1], b.shape[1]
    pooled = np.concatenate([a, b], axis=1)
    variance = pooled.var(1, ddof=1)
    gap = (a.mean(1) - b.mean(1)) ** 2
    if vector:
        gap, variance = gap.sum(1), variance.sum(1)
    expected = variance * (1 / n + 1 / m)
    return (gap - expected) / (expected + smooth)


def contrasts(x, y, left, right):
    # 날짜, 평점, 추천 수, 구매 인증, 길이, 리뷰 벡터 순서
    stats = difference(x, y, np.array([50 ** 2, .02, .05, .03, .01]))
    meaning = difference(left, right, .01, vector=True)
    return np.column_stack([stats, 10 * meaning])


def features(stats, vectors, rows, refs):
    x, y = stats
    left, right = vectors
    result = np.empty((len(rows), 6), dtype=np.float32)
    for start in range(0, len(rows), 4096):
        batch = slice(start, start + 4096)
        i, j = rows[batch], refs[batch]
        result[batch] = contrasts(x[i], y[j], left[i], right[j])
    return result


def posterior(items, scores, odds):
    strength = np.exp(scores - scores.max(1, keepdims=True))
    available = assignment.availability(items, strength, odds, steps=16)
    mass = strength * available
    return mass / mass.sum(1, keepdims=True)


def adjust(items, scores, odds, known, values, groups, steps=12):
    # 기존 리뷰가 있는 후보만 조정하고 전체 선택 확률이 크게 변하지 않게 함
    x = np.column_stack([values, groups]).astype(np.float64)
    w = np.zeros(x.shape[1])
    p = posterior(items, scores, odds)[known]
    target = np.r_[np.zeros(values.shape[1]), groups.T @ p]
    penalty = .025 * p.sum()
    history = []
    for k in range(steps + 1):
        history.append([*list((values.T @ p) / p.sum()), *list(groups.T @ p)])
        if k == steps:
            break
        # 실제 차이가 무작위 분할보다 큰 항목은 더 강하게 감점
        residual = x.T @ p - target + penalty * w
        scale = p * (1 - p)
        curvature = x.T @ (x * scale[:, None]) + penalty * np.eye(len(w))
        step = np.linalg.solve(curvature, residual)
        w -= .6 * np.clip(step, -.5, .5)
        new = scores.copy()
        new[known] += x @ w
        p = posterior(items, new, odds)[known]
    return w, np.array(history)


def prepare(root, folder, baseline, source):
    products = np.load(baseline / "wide/pairs.npy")[:, 0]
    owner = np.full(50000, -1, dtype=int)
    owner[products] = np.arange(len(products))
    groups = json.loads((root / "calibration/groups.json").read_bytes())
    sizes = np.zeros(len(products), dtype=int)
    for group in groups:
        sizes[group] = 20 if len(group) < 26 else 35 if len(group) < 50 else 190
    prob = np.full(50000, 1 / 3)
    prob[products] = np.minimum(.96, 20 / sizes)
    for name in ("test", "validation"):
        data = np.load(root / source / f"{name}.npz")
        items, base, links = data["items"], data["base"], data["links"]
        valid = (owner[items] >= 0) & np.isfinite(base)
        rows = np.where(valid)[0]
        refs = owner[items[valid]]
        np.savez_compressed(folder / f"{name}_input.npz", items=items, known=valid,
                            scores=(1.4 * base + links).astype(np.float32), odds=prob / (1 - prob),
                            rows=rows.astype(np.int32), refs=refs.astype(np.int32), sizes=sizes[refs])
        print("Prepared", name, len(refs), flush=True)


def fit(root, folder):
    train, test, validation = np.split(np.load(root / "pairs/stats.npy").astype(float), [18000, 37858])
    vectors = np.load(root / "subsets/train.npy").astype(np.float32)
    for name, query in [("test", test), ("validation", validation)]:
        data = np.load(folder / f"{name}_input.npz")
        other = np.load(root / f"subsets/{name}.npy").astype(np.float32)
        values = features((query, train), (other, vectors), data["rows"], data["refs"])
        groups = data["sizes"][:, None] == np.array([20, 35, 190])
        known = data["known"]
        if name == "test":
            weights, history = adjust(data["items"], data["scores"], data["odds"], known, values, groups)
            np.savez(folder / "calibration.npz", weights=weights, history=history)
            print("Fitted", len(values), weights.round(4).tolist(), flush=True)
        change = np.column_stack([values, groups]) @ weights
        extra = np.zeros(known.shape, dtype=np.float32)
        extra[known] = change
        np.save(folder / f"{name}_change.npy", extra)
        print("Scored", name, len(change), flush=True)


def export(args, folder, source):
    import joint_fusion
    for split in ("validation", "test"):
        args.split = split
        data = np.load(source / f"{split}.npz")
        extra = np.load(folder / f"{split}_change.npy")
        for tag, fraction in (("half", .5), ("whole", 1)):
            link = data["links"] + fraction * extra
            joint_fusion.export(args, folder / tag, data["items"], data["base"], link)


def main():
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--source", default="fusion_100/margin")
    parser.add_argument("--stage", choices=["prepare", "fit", "export"], required=True)
    args = parser.parse_args()
    utils.set_seed()
    root = args.output_dir
    folder = root / args.source / "balance"
    folder.mkdir(exist_ok=True, parents=True)
    if args.stage == "prepare":
        prepare(root, folder, args.baseline, args.source)
    elif args.stage == "fit":
        fit(root, folder)
    else:
        export(args, folder, root / args.source)


if __name__ == "__main__":
    main()
