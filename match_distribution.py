import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

import balance_reviews
import utils
from profile_features import review_stats


def prepare(root, folder, baseline):
    # 리뷰와 상품을 같은 축에 투영하려고 subsets.py에서 쓴 주성분을 다시 구함
    reviews = np.load(root / "pairs/train.npy", mmap_mode="r")
    x = reviews.reshape(-1, reviews.shape[-1])
    _, axes = np.linalg.eigh(x.T @ x)
    axes = axes[:, -256:].copy()
    check = normalize(x[:5000] @ axes)
    saved = np.load(root / "subsets/train.npy", mmap_mode="r").reshape(-1, 256)
    assert (check * saved[:5000]).sum(1).mean() > .999
    np.save(folder / "axes.npy", axes)
    groups = json.loads((root / "calibration/groups.json").read_bytes())
    weight = np.zeros(len(reviews))
    for group in groups:
        weight[group] = 1 / (len(groups) * len(group))
    np.save(folder / "weight.npy", weight)
    wrong = np.load(baseline / "wide/negatives.npy")[:, :10]
    counts = np.bincount(wrong.ravel(), np.repeat(weight, 10), minlength=50000)
    np.save(folder / "common.npy", np.log1p(len(weight) * counts))


def summarize(x):
    return [x.mean(1), x.min(1), x.max(1), x.std(1)]


def text_scores(vectorizer, docs, titles, query, rows, cols):
    texts = [r["text"] or "" for row in query for r in row["reviews"]]
    reviews = vectorizer.transform(texts)
    result = np.empty((len(rows), 8), dtype=np.float32)
    for start in range(0, len(rows), 12000):
        batch = slice(start, start + 12000)
        idx = (5 * rows[batch, None] + np.arange(5)).ravel()
        x = reviews[idx]
        pieces = []
        for field in (docs, titles):
            y = field[np.repeat(cols[batch], 5)]
            sim = np.asarray(x.multiply(y).sum(1)).reshape(-1, 5)
            pieces.extend(summarize(sim))
        result[batch] = np.column_stack(pieces)
    return result


def dense_scores(vectors, products, rows, cols):
    result = np.empty((len(rows), 8), dtype=np.float32)
    for start in range(0, len(rows), 4096):
        batch = slice(start, start + 4096)
        q = vectors[rows[batch]]
        parts = []
        for field in products:
            sim = np.einsum("ijk,ik->ij", q, field[cols[batch]])
            parts.extend(summarize(sim))
        result[batch] = np.column_stack(parts)
    return result


def features(args, root, folder):
    catalog, labeled, test = utils.load_data(args.data_dir)
    train, validation = utils.training_split(labeled, folder / "split.csv")
    data = np.load(root / "kernel/features.npz")
    prediction = np.load(root / "kernel/pred_3.npy")
    gold = data["gold"]
    error = data["target"] - prediction[gold]
    scale = error.std(0)
    axes = np.load(folder / "axes.npy")
    products = []
    for field in ("doc", "title"):
        emb = data[field].astype(np.float32)
        products.append(normalize((emb - emb.mean(0)) @ axes))
    docs = [utils.product_text(p) for p in catalog]
    titles = [p["title"] or "" for p in catalog]
    vectorizer = TfidfVectorizer(analyzer=utils.tokenize, min_df=2, sublinear_tf=True, dtype=np.float32)
    matrix = vectorizer.fit_transform(docs)
    names = vectorizer.transform(titles)
    common = np.load(folder / "common.npy")
    count = np.bincount(data["seller"])[data["seller"]]
    style = np.column_stack([np.log1p(list(map(len, docs))), np.log1p(list(map(len, titles))),
                             np.log1p(count), common])
    source = root / args.source / "balance"
    for name, queries in [("train", train), ("validation", validation), ("test", test)]:
        if name == "train":
            rows, indices = np.arange(len(train)), gold
        else:
            input_data = np.load(source / f"{name}_input.npz")
            mask = np.isfinite(input_data["scores"])
            rows = np.where(mask)[0]
            indices = input_data["items"][mask]
        reviews = np.load(root / f"subsets/{name}.npy").astype(np.float32)
        dense = dense_scores(reviews, products, rows, indices)
        lexical = text_scores(vectorizer, matrix, names, queries, rows, indices)
        actual = review_stats(queries)
        # 학습 상품도 자기 리뷰를 제외하고 예측한 통계를 사용
        mismatch = np.log1p(np.abs(actual[rows] - prediction[indices]) / scale)
        signals = np.column_stack([dense, np.sqrt(lexical), mismatch, style[indices]])
        np.save(folder / f"{name}_features.npy", signals.astype(np.float32))
        print("Computed", name, signals.shape, flush=True)


def estimate(x, scores, items, odds, target):
    # 각 질문의 후보 확률로 평균 낸 특성을 학습 정답에서 관측한 평균에 맞춤
    keep = np.isfinite(scores)
    first = np.r_[0, np.cumsum(keep.sum(1))[:-1]]
    weights = np.zeros(x.shape[1])
    penalty = .05
    history = []
    raw = scores.astype(np.float64)
    for step in range(9):
        updated = raw.copy()
        updated[keep] += x @ weights.astype(np.float32)
        prob = balance_reviews.posterior(items, updated, odds)[keep]
        weighted = x * prob.astype(np.float32)[:, None]
        expected = np.add.reduceat(weighted, first, axis=0).astype(float)
        gap = expected.mean(0) - target
        history.append(gap)
        print("Step", step, round(float(np.linalg.norm(gap)), 4), flush=True)
        if step < 8:
            cov = (x.T @ weighted - expected.T @ expected) / len(scores)
            direction = np.linalg.solve(cov + penalty * np.eye(len(weights)), gap + penalty * weights)
            weights -= .65 * np.clip(direction, -.3, .3)
    return weights, np.array(history)


def fit(root, folder, source):
    weight = np.load(folder / "weight.npy")
    train = np.load(folder / "train_features.npy")
    mean = weight @ train
    std = np.sqrt(weight @ (train - mean) ** 2)

    def standard(x):
        return np.clip((x - mean.astype(np.float32)) / std.astype(np.float32), -4, 4)

    target = weight @ standard(train)
    for name in ("test", "validation"):
        x = standard(np.load(folder / f"{name}_features.npy"))
        data = np.load(source / f"{name}_input.npz")
        scores = data["scores"] + .5 * np.load(source / f"{name}_change.npy")
        keep = np.isfinite(scores)
        if name == "test":
            weights, history = estimate(x, scores, data["items"], data["odds"], target)
            np.savez(folder / "fit.npz", weights=weights, history=history, target=target)
        extra = np.zeros_like(scores)
        extra[keep] = x @ weights.astype(np.float32)
        np.save(folder / f"{name}_extra.npy", extra)
        print("Scored", name, len(x), flush=True)


def main():
    parser = utils.make_parser()
    parser.add_argument("--stage", choices=["prepare", "features", "fit"], required=True)
    parser.add_argument("--source", default="retrieval_100/stream")
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    utils.set_seed()
    root = args.output_dir
    folder = root / "distribution"
    folder.mkdir(exist_ok=True)
    if args.stage == "prepare":
        prepare(root, folder, args.baseline)
    elif args.stage == "features":
        features(args, root, folder)
    else:
        fit(root, folder, root / args.source / "balance")


if __name__ == "__main__":
    main()
