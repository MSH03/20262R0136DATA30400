from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import KFold

import utils


def read_pairs(folder, split, k):
    name = f"{split}_candidates_{k}"
    data = np.load(folder / f"{name}.npz")
    x = np.load(folder / f"{name}.npy", mmap_mode="r")
    return data["rows"], data["cols"], data["references"], x


def train_model(positive, negative):
    # 같은 상품일 가능성이 높은 리뷰 쌍과 다른 상품에서 쓴 리뷰 쌍을 비교
    data = np.concatenate([positive, negative])
    label = np.arange(len(data)) < len(positive)
    model = lgb.train(dict(objective="binary", learning_rate=0.07, num_leaves=10,
                           min_data_in_leaf=50, num_threads=4, seed=42,
                           deterministic=True, force_col_wise=True, verbosity=-1),
                      lgb.Dataset(data, label=label.astype(int)), num_boost_round=110)
    # 양성과 음성을 몇 개씩 골랐는지에 따라 달라지는 기본 점수는 제외
    return model, np.log(len(positive) / len(negative))


def predict(model, bias, x, columns, indices):
    values = np.empty(len(indices), dtype=np.float32)
    for start in range(0, len(indices), 20000):
        batch = slice(start, start + 20000)
        data = x[indices[batch]][:, columns]
        values[batch] = model.predict(data, num_threads=4, raw_score=True) - bias
    return values


def run(args):
    root = args.output_dir / "pairs"
    output = root / f"models_{args.limit}"
    output.mkdir(exist_ok=True)
    rows, cols, anchors, x = read_pairs(root, "test", args.limit)
    _, _, _, val = read_pairs(root, "validation", args.limit)
    wide = np.load(args.baseline / "wide/test.npz")
    items, scores = wide["items"], wide["scores"]
    gap = scores[:, 0] - scores[:, 1]
    # 첫 두 상품의 점수 차가 큰 질문만 임시 학습 자료로 씀
    strong = gap > np.percentile(gap, 70)
    similar = np.load(root / "train_train.npy", mmap_mode="r")
    pairs = similar.reshape(-1, similar.shape[-1])
    rng = np.random.default_rng(utils.SEED)
    sample = rng.choice(len(pairs), 45000, replace=False)
    # 학습 집합은 각 상품에 질문 하나라서 서로 다른 질문끼리는 오답
    negatives = pairs[sample]
    folds = KFold(n_splits=5, shuffle=True, random_state=utils.SEED)
    biases = []
    for name, columns in [("joint", np.arange(x.shape[1])), ("metadata", np.r_[:50, 60:x.shape[1]])]:
        test_scores = np.empty(len(x), dtype=np.float32)
        val_scores = np.zeros(len(val), dtype=np.float32)
        for fold, (train, held) in enumerate(folds.split(items)):
            # 자기 자신에게 붙인 임시 정답은 해당 질문의 점수 계산에 쓰지 않음
            fit = strong[rows] & np.isin(rows, train)
            positive = x[fit & (cols == 0)]
            other = x[fit & (cols > 0) & (cols < 12)]
            negative = np.concatenate([negatives, other])
            model, bias = train_model(positive[:, columns], negative[:, columns])
            if name == "joint":
                biases.append(bias)
            model.save_model(str(output / f"{name}_{fold}.txt"))
            idx = np.flatnonzero(np.isin(rows, held))
            test_scores[idx] = predict(model, bias, x, columns, idx)
            val_scores += predict(model, bias, val, columns, np.arange(len(val))) / 5
            print(name, fold + 1, len(positive), len(negative), flush=True)
        np.save(output / f"test_{name}.npy", test_scores)
        np.save(output / f"validation_{name}.npy", val_scores)
    np.save(output / "bias.npy", biases)


if __name__ == "__main__":
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    utils.set_seed()
    run(parser.parse_args())
