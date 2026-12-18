import argparse
import json
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np

import assignment
from subsets import split_features
import utils


def prepare(root, data_dir):
    folder = root / "calibration"
    folder.mkdir(exist_ok=True)
    labeled = json.loads((data_dir / "train_gold.json").read_bytes())
    train, _ = utils.training_split(labeled, folder / "split.csv")
    groups = defaultdict(list)
    for i, row in enumerate(train):
        groups[row["category_path"]].append(i)
    (folder / "groups.json").write_text(json.dumps(list(groups.values())))
    reviews = np.load(root / "pairs/train.npy", mmap_mode="r")
    query = reviews[:, :3].mean(1)
    query /= np.linalg.norm(query, axis=1, keepdims=True)
    np.save(folder / "queries.npy", query.astype(np.float16))


def pair_model(x, y):
    params = dict(objective="binary", learning_rate=0.06, num_leaves=15, min_data_in_leaf=120,
                  num_threads=4, seed=42, deterministic=True, force_col_wise=True, verbosity=-1)
    booster = lgb.train(params, lgb.Dataset(x, y.astype(int)), num_boost_round=150)
    bias = np.log(y.sum() / (~y).sum())
    return booster, bias


def compare(model, features):
    booster, bias = model
    return booster.predict(features, raw_score=True, num_threads=4) - bias


def example_pairs(groups):
    left, right = [], []
    for group in groups:
        left.extend(np.repeat(group, len(group)))
        right.extend(np.tile(group, len(group)))
    return np.asarray(left), np.asarray(right)


def evidence(stats, vectors, i, j):
    x = stats[i, :3]
    y = stats[j, 3:]
    sim = vectors[i, :3] @ vectors[j, 3:].transpose(0, 2, 1)
    return split_features(x, y, sim)


def predict(stats, vectors, model, i, j):
    scores = np.empty(len(i))
    for start in range(0, len(i), 12000):
        rows = slice(start, start + 12000)
        scores[rows] = compare(model, evidence(stats, vectors, i[rows], j[rows]))
    return scores


def pairwise(stats, vectors, first, second):
    a = stats[:, first]
    b = stats[:, second]
    diff = np.abs(a - b)
    sim = (vectors[:, first] * vectors[:, second]).sum(1)
    return np.column_stack([a, b, diff, sim])


def single_model(stats, vectors, i, j):
    # 리뷰 한 쌍이 같은 상품인지도 따로 학습
    a, b = stats[i, 0], stats[j, 3]
    sim = (vectors[i, 0] * vectors[j, 3]).sum(1)
    x = np.column_stack([a, b, np.abs(a - b), sim])
    return pair_model(x, i == j)


def coherence(stats, vectors, model, i, j):
    # 양쪽 리뷰 사이의 유사도에서 원래 각 묶음 안의 유사도를 뺌
    left = [compare(model, pairwise(stats, vectors, a, b)) for a, b in [(0, 1), (1, 2), (2, 0)]]
    right = compare(model, pairwise(stats, vectors, 3, 4))
    score = np.empty(len(i))
    for start in range(0, len(i), 12000):
        rows = slice(start, start + 12000)
        u, v = i[rows], j[rows]
        parts = []
        cosine = vectors[u, :3] @ vectors[v, 3:].transpose(0, 2, 1)
        for a in range(3):
            for b in range(2):
                x, y = stats[u, a], stats[v, b + 3]
                parts.append(np.column_stack([x, y, np.abs(x - y), cosine[:, a, b]]))
        score[rows] = compare(model, np.vstack(parts)).reshape(6, -1).mean(0)
    within = (np.mean(left, 0)[i] + right[j]) / 2
    return score, score - within


def fit(root, folder, groups):
    stats = np.load(root / "pairs/stats.npy")[:18000]
    vectors = np.load(root / "subsets/train.npy").astype(np.float32)
    train = [g for g in groups if len(g) < 100]
    held = [g for g in groups if len(g) >= 100]
    i, j = example_pairs(train)
    x = np.vstack([evidence(stats, vectors, i[s:s + 12000], j[s:s + 12000])
                   for s in range(0, len(i), 12000)])
    model = pair_model(x, i == j)
    single = single_model(stats, vectors, i, j)
    print("Training pairs", len(i), int((i == j).sum()), flush=True)
    data = np.load(root / "kernel/features.npz")
    docs = data["doc"].astype(np.float32) + data["title"].astype(np.float32)
    docs -= docs.mean(0)
    docs = docs[data["gold"]]
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    query = np.load(folder / "queries.npy").astype(np.float32)
    i, j = example_pairs(held)
    base = np.concatenate([(query[g] @ docs[g].T).ravel() for g in held])
    link = predict(stats, vectors, model, i, j)
    cross, delta = coherence(stats, vectors, single, i, j)
    np.savez(folder / "held.npz", base=35 * base, link=link, cross=cross, delta=delta)
    print("Evaluation pairs", len(i), flush=True)


def sample(data, sizes, seen, rng):
    rows, cols, offset = [], [], 0
    for n in sizes:
        p = rng.permutation(n)
        # 각 카테고리에서 질문 40개 중 절반만 기존 리뷰가 있는 경우
        query = np.r_[p[:20], p[seen:seen + 20]]
        indices = offset + query[:, None] * n + p[:seen + 60]
        rows.append(indices)
        cols.extend(np.r_[0:20, seen:seen + 20])
        offset += n * n
    idx = np.vstack(rows)
    return [a[idx] for a in data], np.array(cols)


def experiments(folder, groups):
    data = list(np.load(folder / "held.npz").values())
    sizes = [len(g) for g in groups if len(g) >= 100]
    results = {}
    for seen in (20, 35, 90):
        rng = np.random.default_rng(utils.SEED)
        n, k = len(sizes) * 40, seen + 60
        items = np.arange(len(sizes) * k).reshape(-1, k).repeat(40, axis=0)
        mask = items % k < seen
        odds = np.where(np.arange(len(sizes) * k) % k < seen, 20 / max(seen - 20, 0.5), 0.5)
        prior = np.log(odds / (1 + odds))[items]
        runs = defaultdict(list)
        for trial in range(5):
            (base, link, cross, delta), correct = sample(data, sizes, seen, rng)
            warm = correct < seen
            for name, weight, bonus in [
                ("baseline", 1, 0), ("lower", 0.7, 0), ("higher", 1.4, 0), ("strong", 2, 0),
                ("cross", 1, 0.5 * cross), ("difference", 1, 0.5 * delta),
                ("adjusted", 1, 0.5 * (delta + 1)), ("conservative", 1, 0.25 * (delta + 1))
            ]:
                scores = base + mask * (weight * link + bonus)
                strength = np.exp(scores - scores.max(1, keepdims=True))
                pressure = np.log(assignment.availability(items, strength, odds))
                for tag, change in [("prior", prior), ("soft", 0.9 * (0.25 * prior + 0.75 * pressure)),
                                    ("full", pressure)]:
                    z = scores + change
                    rank = (z > z[np.arange(n), correct, None]).sum(1)
                    hit = rank < 10
                    runs[name + "_" + tag].append([int(hit[warm].sum()), int(hit[~warm].sum())])
        results[seen] = dict(runs)
        print("Evaluated", seen, len(runs), flush=True)
    (folder / "mixture.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prepare", "score"], required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    utils.set_seed()
    root = args.output_dir
    if args.stage == "prepare":
        prepare(root, args.data_dir)
    else:
        folder = root / "calibration"
        groups = json.loads((folder / "groups.json").read_bytes())
        fit(root, folder, groups)
        experiments(folder, groups)
