import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np

import balance_reviews
import utils


def candidates(root, source, name):
    data = np.load(source / f"{name}_input.npz")
    scores = data["scores"] + .5 * np.load(source / f"{name}_change.npy")
    valid = np.isfinite(scores)
    ids = data["items"][valid]
    x = np.load(root / f"distribution/{name}_features.npy")
    return x, ids, valid, scores


def run(root, source):
    directory = root / "ratio"
    directory.mkdir(exist_ok=True)
    gold = np.load(root / "kernel/features.npz")["gold"]
    train = np.load(root / "distribution/train_features.npy")
    weight = np.load(root / "distribution/weight.npy")
    test, items, keep, scores = candidates(root, source, "test")
    val, other, valid, _ = candidates(root, source, "validation")
    data = np.load(source / "test_input.npz")
    prob = balance_reviews.posterior(data["items"], scores, data["odds"])[keep]
    uniform = np.repeat(1 / keep.sum(1), keep.sum(1))
    # 한 상품의 정답 쌍과 후보 쌍은 같은 분할에 넣음
    folds = np.random.default_rng(utils.SEED).permutation(50000) % 4
    result = np.empty((len(items), 2), dtype=np.float32)
    evaluation = np.empty((len(other), 2), dtype=np.float32)
    for k in range(4):
        fit = folds[gold] != k
        held = folds[items] == k
        mask = folds[other] == k
        # 기존 점수에 따른 분포와 후보를 하나씩 똑같이 센 분포를 따로 비교
        for j, chance in enumerate([prob, uniform]):
            selected = ~held & (chance > 1e-5)
            features = np.vstack([train[fit], test[selected]])
            labels = np.arange(len(features)) < fit.sum()
            pos, neg = weight[fit], chance[selected]
            weights = np.r_[pos / pos.sum(), neg / neg.sum()] * fit.sum()
            batch = lgb.Dataset(features, label=labels.astype(int), weight=weights)
            params = dict(objective="binary", learning_rate=.05, num_leaves=12, min_data_in_leaf=125,
                          min_sum_hessian_in_leaf=12, seed=42, deterministic=True, num_threads=3,
                          force_col_wise=True, verbosity=-1)
            model = lgb.train(params, batch, num_boost_round=125)
            model.save_model(str(directory / f"fold_{k}_{j}.txt"))
            result[held, j] = model.predict(test[held], num_threads=3, raw_score=True)
            evaluation[mask, j] = model.predict(val[mask], num_threads=3, raw_score=True)
            print("Fitted", k, j, int(fit.sum()), int(selected.sum()), flush=True)
    for split, mask, values in [("test", keep, result), ("validation", valid, evaluation)]:
        delta = np.zeros((*mask.shape, 2), dtype=np.float32)
        delta[mask] = values
        np.save(directory / f"{split}.npy", delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source", default="retrieval_100/stream")
    args = parser.parse_args()
    utils.set_seed()
    run(args.output_dir, args.output_dir / args.source / "balance")
