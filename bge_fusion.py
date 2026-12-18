import argparse
import csv
import json
from pathlib import Path

import numpy as np

import bipartite
import combine
import evidence
import utils


def old_ranking(root, rows, item_ids, split="validation"):
    # 이전 방법에서 상위 20개를 다시 정렬한 뒤 100위까지 가져옴
    products = np.load(root / "ltr/dense/products.npy")
    rankings, _ = evidence.shortlist(root, products)
    old = np.load(root / "cross" / f"{split}_logits.npy")
    new = np.load(root / "evidence" / f"{split}_passages.npy")
    fields = np.load(root / "evidence" / f"{split}_fields.npy")
    ranked = evidence.rank(rows, item_ids, rankings[split], old, new, fields, 100)
    return [items for row, items in ranked]


def fuse(old, new, c):
    # 두 목록에 모두 있는 상품은 양쪽에서 받은 순위 점수를 더함
    for first, (row, second) in zip(old, new):
        scores = {}
        for items in [first, second]:
            for rank, item in enumerate(items, 1):
                scores[item] = scores.get(item, 0) + 1 / (c + rank)
        yield row, sorted(scores, key=scores.get, reverse=True)[:50]


def compare(root, models, top_k):
    wide = root / "wide"
    output = root / ("fusion_" + "_".join(models))
    output.mkdir(exist_ok=True)
    ids = json.loads((wide / "ids.json").read_text(encoding="utf-8"))
    rows, item_ids = ids["validation"], ids["items"]
    previous = old_ranking(root, rows, item_ids)
    validation = np.load(wide / "validation.npz")
    test = np.load(wide / "test.npz")
    results = []

    for k in [50, 100, 150, 300]:
        if k > top_k:
            break
        items = validation["items"][:, :k]
        retrieval = combine.scale(validation["scores"][:, :k])
        # 후보 수가 달라지면 상품별로 연결된 질문과 점수 범위도 달라짐
        test_scores = combine.scale(test["scores"][:, :k])
        degree = bipartite.product_degrees(test["items"][:, :k], test_scores, len(item_ids))
        weights = degree[items] + bipartite.edge_weights(retrieval)

        scores = []
        for name in models:
            logits = np.load(root / f"bge{name}" / f"validation_{k}.npy")
            scores.append(combine.scale(logits))
        bge = np.mean(scores, axis=0)
        mean = (retrieval + bge) / 2
        before = (bipartite.rerank(retrieval, weights) + bge) / 2
        after = bipartite.rerank(mean, weights)

        for method, total in [("none", mean), ("before", before), ("after", after)]:
            ranked = list(utils.rank_candidates(rows, items, total, item_ids, k))
            # c가 작으면 한 목록에만 있는 상품도 높은 순위로 들어올 수 있음
            for c in [1, 10, 60]:
                predictions = fuse(previous, ranked, c)
                path = output / f"top{k}_{method}_rrf{c}.csv"
                metrics = utils.evaluate(predictions, path)
                results.append([k, method, c, metrics["hits_at_10"], metrics["hits_at_50"]])

    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["k", "graph", "rrf_constant", "hits_at_10", "hits_at_50"])
        writer.writerows(results)
    print("Best validation result", max(results, key=lambda row: row[3]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--models", nargs="+", choices=["7", "15"], default=["7"])
    parser.add_argument("--top-k", type=int, choices=[50, 100, 150, 300], default=300)
    args = parser.parse_args()
    utils.set_seed()
    compare(args.output_dir, args.models, args.top_k)


if __name__ == "__main__":
    main()
