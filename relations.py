import csv
from collections import defaultdict

import numpy as np

import combine
import late
import utils


def normalize(vectors):
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-12)


def neighbors(products, stores, weighted):
    # 상점 정보가 없거나 혼자 있는 상품은 원래 벡터를 사용
    result = products.copy()
    for items in stores.values():
        if len(items) < 2:
            continue
        group = products[items]
        if not weighted:
            # 상품 → 상점 → 상품으로 두 번 이동했을 때의 평균
            result[items] = group.mean(axis=0)
            continue

        # 같은 상점의 다른 상품 중 나와 더 비슷한 상품에 가중치를 줌
        scores = group @ group.T
        np.fill_diagonal(scores, -np.inf)
        # 가장 큰 값을 먼저 빼서 지수 계산이 너무 커지지 않게 함
        scores -= scores.max(axis=1, keepdims=True)
        weights = np.exp(scores / 0.05)
        weights /= weights.sum(axis=1, keepdims=True)
        result[items] = weights @ group
    return result


def similarity(queries, products, candidates):
    scores = np.empty(candidates.shape, dtype=np.float32)
    for i, items in enumerate(candidates):
        scores[i] = products[items] @ queries[i]
    return combine.scale(scores)


def main():
    args = utils.parse_args()
    utils.set_seed()
    root = args.output_dir
    output = root / "relations"
    output.mkdir(parents=True, exist_ok=True)
    catalog, labeled, _ = utils.load_data(args.data_dir)
    validation = utils.split_by_product(labeled, output / "split.csv")
    stores = defaultdict(list)
    for i, item in enumerate(catalog):
        store = (item["store"] or "").strip().casefold()
        if store:
            stores[store].append(i)

    index = {item["item_id"]: i for i, item in enumerate(catalog)}
    gold = [index[row["item_id"]] for row in validation]
    products = np.load(root / "ltr" / "dense" / "products.npy")
    original_queries = np.load(root / "ltr" / "dense" / "validation.npy")
    category_queries = np.load(root / "aspect" / "validation.npy")
    queries = normalize(0.25 * original_queries + 0.75 * category_queries)
    candidates, base = late.blend(root, "validation", products, "aspect", 0.75)
    original = similarity(queries, products, candidates)
    dense_weight = (1 - late.WEIGHT) * combine.DENSE_WEIGHT

    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "weight", "hits_at_10", "hits_at_50"])
        for method in ["mean", "weighted"]:
            nearby = neighbors(products, stores, method == "weighted")
            for weight in [0, 0.1, 0.25, 0.5, 1]:
                mixed = normalize((1 - weight) * products + weight * nearby)
                changed = similarity(queries, mixed, candidates)
                # 상점 정보를 섞기 전후의 차이만 기존 점수에 반영
                scores = base + dense_weight * (changed - original)
                hits10 = hits50 = 0
                for items, values, target in zip(candidates, scores, gold):
                    order = np.argsort(-values, kind="stable")
                    hits10 += int(target in items[order[:10]])
                    hits50 += int(target in items[order[:50]])
                writer.writerow([method, weight, hits10, hits50])
                print(method, weight, hits10, hits50)


if __name__ == "__main__":
    main()
