import json

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

import utils


TITLE_WEIGHT = 0.6
QUERY_IDF_POWER = 1.5
BATCH_SIZE = 32


def tfidf(counts, idf):
    # 같은 단어가 반복돼도 점수가 너무 커지지 않게 로그 적용
    counts.data = 1 + np.log(counts.data)
    weighted_counts = counts.multiply(idf)
    return normalize(weighted_counts)


def build_index(catalog):
    documents = [utils.product_text(item) for item in catalog]
    titles = [item["title"] + " " + (item["store"] or "") for item in catalog]

    vectorizer = CountVectorizer(analyzer=utils.tokenize, dtype=np.float64)
    full_counts = vectorizer.fit_transform(documents)
    title_counts = vectorizer.transform(titles)

    # 단어별로 몇 개의 상품에 등장했는지 세서 IDF 계산
    df = full_counts.count_nonzero(axis=0)
    idf = np.log((len(catalog) + 1) / (df + 0.5))

    # 전체 상품 정보와 상품명·상점을 따로 정규화한 뒤 합침
    full_vectors = tfidf(full_counts, idf)
    title_vectors = tfidf(title_counts, idf)
    product_vectors = full_vectors + TITLE_WEIGHT * title_vectors
    return vectorizer, idf, product_vectors.T.tocsr()


def score_batches(rows, index):
    vectorizer, idf, products = index

    # 리뷰에 나온 희귀 단어에 가중치를 더 줌
    query_idf = idf ** QUERY_IDF_POWER
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        texts = [utils.review_text(row["reviews"]) for row in batch]
        counts = vectorizer.transform(texts)
        queries = tfidf(counts, query_idf)

        # 리뷰와 상품에 공통으로 나온 단어의 가중치를 곱해서 합산
        yield start, (queries @ products).toarray()


def search(rows, index, item_ids, limit):
    for start, scores in score_batches(rows, index):
        batch = rows[start:start + BATCH_SIZE]
        for row, row_scores in zip(batch, scores):
            yield row, utils.top_items(row_scores, item_ids, limit)


def main():
    args = utils.parse_args()
    utils.set_seed()
    output = args.output_dir / "tfidf"
    output.mkdir(parents=True, exist_ok=True)

    catalog, train, test = utils.load_data(args.data_dir)
    item_ids = [item["item_id"] for item in catalog]
    validation = utils.split_by_product(train, output / "split.csv")
    index = build_index(catalog)

    val_predictions = search(validation, index, item_ids, 50)
    metrics = {
        "title_weight": TITLE_WEIGHT,
        "query_idf_power": QUERY_IDF_POWER,
    }
    metrics.update(utils.evaluate(val_predictions, output / "validation_predictions.csv"))
    print(metrics)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    submission = output / f"{args.student_id}_final.csv"
    test_predictions = search(test, index, item_ids, 10)
    utils.write_submission(test_predictions, submission)
    print(f"Saved {len(test)} predictions to {submission}")


if __name__ == "__main__":
    main()
