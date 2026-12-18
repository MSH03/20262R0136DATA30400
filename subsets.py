import argparse
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np

import utils


def project(root):
    # 리뷰끼리 비교할 때 필요한 메모리를 줄이기 위해 학습 리뷰로 주성분을 구함
    source = root / "pairs"
    target = root / "subsets"
    target.mkdir(exist_ok=True)
    train = np.load(source / "train.npy", mmap_mode="r")
    x = train.reshape(-1, train.shape[2])
    _, axes = np.linalg.eigh(x.T @ x)
    for name in ("train", "validation", "test"):
        vectors = np.load(source / f"{name}.npy", mmap_mode="r")
        z = vectors @ axes[:, -256:].copy()
        z /= np.linalg.norm(z, axis=2, keepdims=True)
        np.save(target / f"{name}.npy", z.astype(np.float16))


def split_features(a, b, similarity):
    # 앞쪽에서 고른 리뷰 세 개와 뒤쪽에서 고른 두 개의 통계를 비교
    gap = np.abs(a.mean(1) - b.mean(1))
    span = np.ptp(a, axis=1) + np.ptp(b, axis=1)
    scale = span + np.array([30, 1, 0.4, 0.5, 0.3])
    overlap = np.minimum(a.max(1), b.max(1)) - np.maximum(a.min(1), b.min(1))
    dist = np.abs(a[:, :, None] - b[:, None])
    near = dist[:, :, :, 0] / scale[:, None, None, 0]
    near += dist[:, :, :, 2] / scale[:, None, None, 2]
    return np.column_stack([a.mean(1), b.mean(1), span, gap, gap / scale, overlap,
                            dist.min((1, 2)), dist.mean((1, 2)), near.min((1, 2)),
                            near.min(1).mean(1), near.min(2).mean(1),
                            np.sort(similarity.reshape(len(a), -1)),
                            similarity.max(1).min(1), similarity.max(2).min(1),
                            similarity.mean((1, 2))]).astype(np.float32)


def fit(folder, vectors, stats):
    rng = np.random.default_rng(utils.SEED)
    neighbors = np.load(folder / "train_train_neighbors.npy")
    rows = np.arange(len(vectors))
    data, target = [], []
    for _ in range(6):
        order = np.argsort(rng.random((len(rows), 5)), axis=1)
        left = order[:, :3]
        right = order[:, 3:]
        a = stats[rows[:, None], left]
        x = vectors[rows[:, None], left]
        # 같은 상품에서 나눈 3개와 2개가 정답, 비슷한 다른 상품에서 가져온 2개는 오답
        for j in range(4):
            other = rows if j == 0 else neighbors[rows, rng.integers(neighbors.shape[1], size=len(rows))]
            b = stats[other[:, None], right]
            y = vectors[other[:, None], right]
            data.append(split_features(a, b, x @ y.transpose(0, 2, 1)))
            target.append((rows == other).astype(int))
    dataset = lgb.Dataset(np.concatenate(data), label=np.concatenate(target))
    params = dict(objective="binary", learning_rate=0.065, num_leaves=16, min_data_in_leaf=150,
                  deterministic=True, force_col_wise=True, num_threads=4, seed=42, verbosity=-1)
    return lgb.train(params, dataset, num_boost_round=140)


def compare(model, left, right, scores, within=False):
    # 5개 중 3개를 고르는 열 가지 방법을 모두 평균내 순서가 바뀌어도 차이가 작게 함
    result = []
    for i, chosen in enumerate(combinations(range(5), 3)):
        a = list(chosen)
        b = [j for j in range(5) if j not in a]
        if not within:
            b = [(v + i) % 5 for v in b]
        sides = [(left, right, scores)]
        if not within:
            sides.append((right, left, scores.transpose(0, 2, 1)))
        for x, y, sim in sides:
            features = split_features(x[:, a], y[:, b], sim[:, a][:, :, b])
            values = model.predict(features, raw_score=True, num_threads=4)
            result.append(values + np.log(3))
    return np.mean(result, axis=0)


def run(root):
    folder = root / "pairs"
    path = root / "subsets"
    a, b, c = np.split(np.load(folder / "stats.npy"), [18000, 37858])
    train = np.load(path / "train.npy").astype(np.float32)
    model = fit(folder, train, a)
    model.save_model(str(path / "classifier.txt"))
    print("Trained", len(train), flush=True)
    original = compare(model, a, a, train @ train.transpose(0, 2, 1), within=True)
    for name, stats in [("validation", c), ("test", b)]:
        vectors = np.load(path / f"{name}.npy").astype(np.float32)
        within = compare(model, stats, stats, vectors @ vectors.transpose(0, 2, 1), within=True)
        pairs = np.load(folder / f"{name}_candidates_100.npz")
        rows, refs = pairs["rows"], pairs["references"]
        result = np.empty((len(rows), 2), dtype=np.float32)
        for start in range(0, len(rows), 20000):
            batch = slice(start, start + 20000)
            i, j = rows[batch], refs[batch]
            sim = vectors[i] @ train[j].transpose(0, 2, 1)
            cross = compare(model, stats[i], a[j], sim)
            result[batch, 0] = cross
            result[batch, 1] = (within[i] + original[j]) / 2
            if start % 100000 == 0:
                print("Compared", name, start, flush=True)
        np.save(path / f"{name}_scores.npy", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=["prepare", "score"], required=True)
    args = parser.parse_args()
    utils.set_seed()
    if args.stage == "prepare":
        project(args.output_dir)
    else:
        run(args.output_dir)
