import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

import bge_fusion
import bipartite
import combine
import utils


def compatibility(profile, split, gold, columns):
    # 실제 리뷰 통계와 예상치가 얼마나 다른지 학습 상품에서 먼저 계산
    actual = np.load(profile / "train.npy")[:, columns]
    predicted = np.load(profile / "predicted.npy")[:, columns]
    model = LinearRegression().fit(predicted[gold], actual)
    expected = model.predict(predicted)
    residual = actual - expected[gold]
    precision = np.linalg.inv(np.cov(residual.T))
    observed = np.load(profile / f"{split}.npy")[:, columns]
    return observed, expected, precision


def rank(rows, original, new, indices, stats, weight):
    observed, expected, precision = stats
    for i, (row, second) in enumerate(new):
        scores = {}
        for items in [original[i], second]:
            for rank, item in enumerate(items, 1):
                scores[item] = scores.get(item, 0) + 1 / (1 + rank)
        items = list(scores)
        values = np.array(list(scores.values()))
        # 작성 시기와 구매 인증 비율처럼 서로 단위가 다른 값의 차이를 한 점수로 합침
        diff = expected[[indices[item] for item in items]] - observed[i]
        distance = ((diff @ precision) * diff).sum(1)
        adjusted = values * np.exp(-0.5 * weight * distance)
        order = np.argsort(-adjusted, kind="stable")
        yield row, [items[j] for j in order[:50]]


def run(args):
    root = args.baseline
    folder = args.output_dir
    profile = folder / "profile"
    ids = json.loads((root / "wide/ids.json").read_text(encoding="utf-8"))
    indices = {item: i for i, item in enumerate(ids["items"])}
    gold = np.load(root / "wide/pairs.npy")[:, 0]
    k = args.limit
    test = np.load(root / "wide/test.npz")
    degree = bipartite.product_degrees(test["items"][:, :k], combine.scale(test["scores"][:, :k]), len(indices))
    split = args.split
    rows = ids[split]
    data = np.load(root / "wide" / f"{split}.npz")
    items = data["items"][:, :k]
    retrieval = combine.scale(data["scores"][:, :k])
    weights = degree[items]
    if split == "validation":
        weights += bipartite.edge_weights(retrieval)
        logits = np.load(root / "bge15" / f"validation_{k}.npy")
    else:
        logits = np.load(folder / "bank" / f"test_{k}.npy")
    blend = (retrieval + combine.scale(logits)) / 2
    scores = bipartite.rerank(blend, weights)
    previous = bge_fusion.old_ranking(root, rows, ids["items"], split)
    new = list(utils.rank_candidates(rows, items, scores, ids["items"], k))

    for name, columns, weight in [("original", [0, 3], 0), ("dates", [0, 3], 0.35),
                                  ("all", list(range(10)), 0.5)]:
        stats = compatibility(profile, split, gold, columns)
        ranked = rank(rows, previous, new, indices, stats, weight)
        output = folder / f"profile_{k}_{name}"
        output.mkdir(exist_ok=True)
        if split == "validation":
            utils.save_validation(ranked, output, k=k, weight=weight)
        else:
            predictions = ((row, top[:10]) for row, top in ranked)
            utils.write_submission(predictions, output / f"{args.student_id}_final.csv")


if __name__ == "__main__":
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--limit", type=int, choices=[50, 100, 150, 300], default=100)
    utils.set_seed()
    run(parser.parse_args())
