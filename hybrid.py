import json

import numpy as np

import tfidf
import utils


DENSE_WEIGHT = 0.5


def normalize(scores):
    # 검색 방식마다 점수 범위가 달라서 질문별 평균은 0, 최고점은 1로 맞춤
    centered = scores - scores.mean(axis=1, keepdims=True)
    best = centered.max(axis=1, keepdims=True)
    return centered / np.maximum(best, 1e-12)


def search(rows, index, queries, products, item_ids, limit):
    for start, sparse_scores in tfidf.score_batches(rows, index):
        end = start + len(sparse_scores)
        dense_scores = queries[start:end] @ products.T

        # 같은 상품에 대해 단어가 겹치는 정도와 의미가 비슷한 정도를 반씩 반영
        scores = (1 - DENSE_WEIGHT) * normalize(sparse_scores)
        scores += DENSE_WEIGHT * normalize(dense_scores)
        for row, row_scores in zip(rows[start:end], scores):
            yield row, utils.top_items(row_scores, item_ids, limit)


def main():
    args = utils.parse_args()
    utils.set_seed()
    dense = args.output_dir / "dense"
    output = args.output_dir / "hybrid"
    output.mkdir(parents=True, exist_ok=True)

    catalog, train, test = utils.load_data(args.data_dir)
    item_ids = [item["item_id"] for item in catalog]
    validation = utils.split_by_product(train, output / "split.csv")
    index = tfidf.build_index(catalog)

    # dense.py에서 상품 ID 순서와 질문 순서에 맞춰 저장한 벡터를 그대로 사용
    products = np.load(dense / "products.npy")
    queries = np.load(dense / "validation.npy")
    predictions = search(validation, index, queries, products, item_ids, 50)
    metrics = utils.evaluate(predictions, output / "validation_predictions.csv")
    metrics["dense_weight"] = DENSE_WEIGHT
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(metrics, flush=True)

    queries = np.load(dense / "test.npy")
    submission = output / f"{args.student_id}_final.csv"
    predictions = search(test, index, queries, products, item_ids, 10)
    utils.write_submission(predictions, submission)
    print(f"Saved {len(test)} predictions to {submission}")


if __name__ == "__main__":
    main()
