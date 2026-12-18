import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import KFold

import utils


def summary(x):
    day, rating, vote, verified, length = x.transpose(2, 0, 1)
    first = day.min(1)
    last = day.max(1)
    floor = vote.min(1)
    tied = vote == floor[:, None]
    # 추천 수가 가장 적은 리뷰는 언제 올라왔고 얼마나 긴지 확인
    earliest = np.where(tied, day, np.inf).min(1)
    shortest = np.where(tied, length, np.inf).min(1)
    by_date = np.argsort(day, axis=1)
    values = [x.mean(1), x.std(1), np.sort(day), np.sort(vote), np.sort(length),
              np.log1p(last - first), tied.mean(1), earliest, shortest,
              (rating == 5).mean(1), (rating <= 2).mean(1), (vote == 0).mean(1),
              vote.max(1) - floor, np.take_along_axis(vote, by_date, 1)[:, :2],
              np.take_along_axis(verified, by_date, 1)[:, :2]]
    return np.column_stack(values)


def order_features(a, b):
    # 두 묶음을 시간순으로 섞었을 때 한쪽 리뷰만 앞에 몰리는지 확인
    values = np.column_stack([a, b])
    size = a.shape[1]
    order = np.argsort(values, axis=1, kind="stable")
    sorted_values = np.take_along_axis(values, order, 1)
    side = order < size
    changes = side[:, 1:] != side[:, :-1]
    jumps = np.diff(sorted_values, axis=1)
    between = np.where(changes, jumps, 0)
    within = np.where(~changes, jumps, 0)
    span = np.ptp(values, axis=1) + 1
    gap = np.abs(np.sort(a) - np.sort(b))
    diff = np.abs(a[:, :, None] - b[:, None, :])
    neighbors = np.column_stack([diff.min(1), diff.min(2)])
    return np.column_stack([changes.sum(1), between.max(1), within.max(1), between.sum(1) / span,
                            gap.mean(1) / span, gap.max(1) / span, neighbors.mean(1) / span,
                            neighbors.max(1) / span, diff.min((1, 2)), np.median(neighbors, 1),
                            between.max(1) / span, np.abs(side[:, :size].sum(1) - size / 2)])


def features(x, y):
    a, b = summary(x), summary(y)
    date = order_features(x[:, :, 0], y[:, :, 0])
    d = np.abs(x[:, :, None, :] - y[:, None, :, :])
    overlap = np.minimum(x.max(1), y.max(1)) - np.maximum(x.min(1), y.min(1))
    scale = x.std(1) + y.std(1) + np.array([30, 0.5, 0.3, 0.2, 0.2])
    relative = np.abs(x.mean(1) - y.mean(1)) / scale
    # 날짜가 가까운 두 리뷰의 추천 수와 인증 여부도 비슷한지 확인
    dist = d / scale[:, None, None]
    mixed = dist[..., 0] + 0.65 * dist[..., 2] + 0.25 * dist[..., 3]
    close = np.column_stack([mixed.min(1), mixed.min(2)])
    first_day = np.abs(x[:, :, 0].min(1) - y[:, :, 0].min(1))
    gap = np.abs(np.ptp(x[:, :, 0], axis=1) - np.ptp(y[:, :, 0], axis=1))
    scores = [np.minimum(a, b), np.maximum(a, b), np.abs(a - b), relative, overlap,
              d.min((1, 2)), d.min(1).mean(1) + d.min(2).mean(1), date,
              close.mean(1), close.max(1), close.min(1), first_day / scale[:, 0], gap / scale[:, 0]]
    return np.column_stack(scores).astype(np.float32)


def compare(left, right, rows, refs):
    for start in range(0, len(rows), 4096):
        part = slice(start, start + 4096)
        x = features(left[rows[part]], right[refs[part]])
        if start == 0:
            result = np.empty((len(rows), x.shape[1]), dtype=np.float32)
        result[part] = x
    return result


def shuffle_pairs(x, y, rng):
    # 한 상품에서 고른 리뷰 10개라면 다섯 개씩 다시 나눠도 같은 상품의 리뷰
    rows = np.concatenate([x, y], axis=1)
    order = np.argsort(rng.random(rows.shape[:2]), axis=1)
    mixed = np.take_along_axis(rows, order[:, :, None], axis=1)
    return features(mixed[:, :5], mixed[:, 5:])


def learn(pos, neg):
    data = np.vstack([pos, neg])
    label = (np.arange(len(data)) < len(pos)).astype(int)
    model = lgb.train(dict(objective="binary", num_leaves=12, min_data_in_leaf=80,
                           learning_rate=0.055, seed=42, deterministic=True,
                           force_col_wise=True, verbosity=-1, num_threads=4),
                      lgb.Dataset(data, label=label), num_boost_round=165)
    return model, np.log(len(pos) / len(neg))


def training_pairs(folder, baseline):
    rows, cols, _ = np.load(folder / "test_candidates_100.npz").values()
    scores = np.load(baseline / "wide/test.npz")["scores"]
    gap = scores[:, 0] - scores[:, 1]
    strong = gap > np.percentile(gap, 70)
    folds = KFold(n_splits=5, shuffle=True, random_state=utils.SEED)
    for fit, held in folds.split(scores):
        eligible = strong[rows] & np.isin(rows, fit)
        keep = eligible & (cols == 0)
        other = eligible & (cols > 0) & (cols < 16)
        yield held, keep, other


def run(root, baseline):
    folder = root / "pairs"
    output = root / "stream"
    output.mkdir(exist_ok=True)
    stats = np.load(folder / "stats.npy")
    train, test, validation = np.split(stats, [18000, 18000 + 19858])
    rows, _, refs = np.load(folder / "test_candidates_100.npz").values()
    val_rows, _, val_refs = np.load(folder / "validation_candidates_100.npz").values()
    neighbors = np.load(folder / "train_train_neighbors.npy")
    rng = np.random.default_rng(utils.SEED)
    # 학습 질문은 정답 상품이 전부 달라서 비슷한 두 질문을 오답으로 사용 가능
    left = np.repeat(np.arange(len(train)), 3)
    right = neighbors[left, rng.integers(0, neighbors.shape[1], len(left))]
    wrong = compare(train, train, left, right)
    print("Controls", wrong.shape, flush=True)
    x = compare(test, train, rows, refs)
    val = compare(validation, train, val_rows, val_refs)
    print("Pairs", len(x), len(val), flush=True)
    valid_score = np.zeros(len(val), dtype=np.float32)
    test_score = np.empty(len(x), dtype=np.float32)
    for i, (held, keep, other) in enumerate(training_pairs(folder, baseline)):
        a, b = test[rows[keep]], train[refs[keep]]
        pos = np.vstack([x[keep], *[shuffle_pairs(a, b, rng) for _ in range(4)]])
        model, bias = learn(pos, np.vstack([wrong, x[other]]))
        model.save_model(str(output / f"fold_{i}.txt"))
        idx = np.isin(rows, held)
        test_score[idx] = model.predict(x[idx], raw_score=True, num_threads=4) - bias
        valid_score += (model.predict(val, raw_score=True, num_threads=4) - bias) / 5
        print("Fold", i + 1, len(a), len(pos), int(idx.sum()), flush=True)
    np.save(output / "validation.npy", valid_score)
    np.save(output / "test.npy", test_score)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    utils.set_seed()
    run(args.output_dir, args.baseline)
