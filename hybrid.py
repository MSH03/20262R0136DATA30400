import json

import numpy as np

import tfidf
import utils


def normalize(scores):
    # 검색 방식마다 점수 범위가 달라서 질문별 평균은 0, 최고점은 1로 맞춤
    centered = scores - scores.mean(axis=1, keepdims=True)
    best = centered.max(axis=1, keepdims=True)
    return centered / np.maximum(best, 1e-12)


def score_batches(rows, index, queries, products):
    for start, sparse_scores in tfidf.score_batches(rows, index):
        end = start + len(sparse_scores)
        dense_scores = queries[start:end] @ products.T
        yield start, normalize(sparse_scores), normalize(dense_scores)


def search(rows, index, queries, products, item_ids, limit, dense_weight):
    for start, word, dense in score_batches(rows, index, queries, products):
        # 기본은 반씩, 미세조정한 E5는 검증에서 가장 좋았던 75%로 설정
        scores = (1 - dense_weight) * word + dense_weight * dense
        for i, row_scores in enumerate(scores):
            yield rows[start + i], utils.top_items(row_scores, item_ids, limit)


def main():
    parser = utils.make_parser()
    parser.add_argument("--dense-weight", type=float, default=0.5)
    args = parser.parse_args()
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
    predictions = search(validation, index, queries, products, item_ids, 50, args.dense_weight)
    metrics = utils.evaluate(predictions, output / "validation_predictions.csv")
    metrics["dense_weight"] = args.dense_weight
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(metrics, flush=True)

    queries = np.load(dense / "test.npy")
    submission = output / f"{args.student_id}_final.csv"
    predictions = search(test, index, queries, products, item_ids, 10, args.dense_weight)
    utils.write_submission(predictions, submission)
    print(f"Saved {len(test)} predictions to {submission}")


if __name__ == "__main__":
    main()
