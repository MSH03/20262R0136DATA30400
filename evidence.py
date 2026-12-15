import numpy as np

import bipartite
import combine
import fields
import late
import passages
import utils


TOP_K = 20
FIELD_WEIGHT = 0.10
PASSAGE_WEIGHT = 0.50


def shortlist(root, products):
    # 이분 그래프로 정한 상위 20개 안에서만 순서를 바꿈
    rankings = {}
    top = {}
    for name in ["test", "validation"]:
        items, base = late.blend(root, name, products, "aspect", 0.75)
        if name == "test":
            degree = bipartite.product_degrees(items, base, len(products))
            weights = degree[items]
        else:
            weights = degree[items] + bipartite.edge_weights(base)

        scores = bipartite.rerank(base, weights)
        order = np.argsort(-scores, axis=1, kind="stable")
        rankings[name] = items, base, scores, order
        top[name] = np.take_along_axis(items, order[:, :TOP_K], axis=1)
    return rankings, top


def rank(rows, item_ids, ranking, old, new, field_scores, limit):
    items, base, scores, order = ranking
    cross_weight = (1 - late.WEIGHT) * combine.CROSS_WEIGHT
    for i, row in enumerate(rows):
        indices = order[i].copy()
        top = indices[:TOP_K]

        # 기존 점수에서 상품 항목별 점수로 바뀐 만큼만 반영
        field_change = field_scores[i, top] - base[i, top]
        updated = scores[i, top] + FIELD_WEIGHT * field_change

        # MiniLM은 후보 100개에서 구한 기존 점수 범위를 그대로 사용
        score_range = max(np.ptp(old[i]), 1e-12)
        passage_change = (new[i] - old[i, top]) / score_range
        updated += cross_weight * PASSAGE_WEIGHT * passage_change

        indices[:TOP_K] = top[np.argsort(-updated, kind="stable")]
        yield row, [item_ids[j] for j in items[i, indices[:limit]]]


def submit(args, validation, test, item_ids, rankings, output):
    for name, rows in [("validation", validation), ("test", test)]:
        old = np.load(args.output_dir / "cross" / f"{name}_logits.npy")
        new = np.load(output / f"{name}_passages.npy")
        field_scores = np.load(output / f"{name}_fields.npy")
        limit = 50 if name == "validation" else 10
        predictions = rank(rows, item_ids, rankings[name], old, new, field_scores, limit)

        if name == "validation":
            utils.save_validation(predictions, output, top_k=TOP_K,
                                  field_weight=FIELD_WEIGHT, passage_weight=PASSAGE_WEIGHT)
        else:
            utils.write_submission(predictions, output / f"{args.student_id}_final.csv")


def main():
    args = utils.parse_args()
    utils.set_seed()
    root = args.output_dir
    output = root / "evidence"
    output.mkdir(parents=True, exist_ok=True)
    catalog, labeled, test = utils.load_data(args.data_dir)
    training, validation = utils.training_split(labeled, output / "split.csv")
    item_ids = [item["item_id"] for item in catalog]
    products = np.load(root / "ltr" / "dense" / "products.npy")
    rankings, top = shortlist(root, products)
    fields.encode(catalog, validation, test, root, output)
    passages.run(catalog, training, validation, test, top, root, output)
    submit(args, validation, test, item_ids, rankings, output)


if __name__ == "__main__":
    main()
