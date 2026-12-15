import json

import numpy as np

import utils


TFIDF_WEIGHT = 0.30
DENSE_WEIGHT = 0.45
CROSS_WEIGHT = 0.25


def scale(scores):
    # 질문마다 후보 100개의 최저점을 0, 최고점을 1로 맞춤
    low = scores.min(axis=1, keepdims=True)
    high = scores.max(axis=1, keepdims=True)
    return (scores - low) / np.maximum(high - low, 1e-12)


def rank(rows, item_ids, data, cross, name, limit):
    candidates = data[name]
    word = data[name + "_tfidf"]
    dense = data[name + "_dense"]

    # 같은 상품의 세 점수를 합친 뒤 100개 안에서 다시 순위를 매김
    scores = TFIDF_WEIGHT * scale(word) + DENSE_WEIGHT * scale(dense)
    scores += CROSS_WEIGHT * scale(cross)
    for row, items, values in zip(rows, candidates, scores):
        order = np.argsort(-values, kind="stable")
        top = items[order[:limit]]
        yield row, [item_ids[i] for i in top]


def main():
    args = utils.parse_args()
    utils.set_seed()
    output = args.output_dir / "cross"
    catalog, train, test = utils.load_data(args.data_dir)
    validation = utils.split_by_product(train, output / "split.csv")
    item_ids = [item["item_id"] for item in catalog]
    data = np.load(output / "candidates.npz")

    cross = np.load(output / "validation_logits.npy")
    val = rank(validation, item_ids, data, cross, "validation", 50)
    metrics = utils.evaluate(val, output / "validation_predictions.csv")
    metrics.update(tfidf_weight=TFIDF_WEIGHT, dense_weight=DENSE_WEIGHT, cross_weight=CROSS_WEIGHT)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(metrics, flush=True)

    cross = np.load(output / "test_logits.npy")
    predictions = rank(test, item_ids, data, cross, "test", 10)
    submission = output / f"{args.student_id}_final.csv"
    utils.write_submission(predictions, submission)
    print(f"Saved {len(test)} predictions to {submission}", flush=True)


if __name__ == "__main__":
    main()
