import hashlib
import json
from collections import Counter, defaultdict

import numpy as np

import utils


K1 = 1.2
B = 0.75


def build_index(catalog):
    # 단어별로 그 단어가 등장한 상품 번호, 등장 횟수를 모음
    postings = defaultdict(list)
    lengths = []
    for i, item in enumerate(catalog):
        words = utils.tokenize(utils.product_text(item))
        lengths.append(len(words))
        for word, count in Counter(words).items():
            postings[word].append((i, count))

    # 단어 횟수가 같으면 긴 상품 설명에 더 낮은 점수를 줌
    lengths = np.array(lengths)
    avg_length = lengths.mean()
    length_penalty = K1 * (1 - B + B * lengths / avg_length)

    # 상품별 단어 점수는 어떤 리뷰가 들어와도 같으니 한 번만 계산
    index = {}
    for word, entries in postings.items():
        # tf는 상품별 등장 횟수, df는 이 단어가 나온 상품 수
        positions, tf = np.array(entries).T
        df = len(positions)
        idf = np.log1p((len(catalog) - df + 0.5) / (df + 0.5))
        tf_weight = (K1 + 1) * tf / (tf + length_penalty[positions])
        index[word] = (positions, idf * tf_weight)
    return index


def search(reviews, index, item_ids, limit):
    # 리뷰 5개에서 같은 단어가 여러 번 나와도 한 번만 반영
    text = utils.review_text(reviews)
    words = set(utils.tokenize(text))
    scores = np.zeros(len(item_ids))
    for word in sorted(words):
        if word in index:
            positions, points = index[word]
            scores[positions] += points
    return utils.top_items(scores, item_ids, limit)


def predict(rows, index, item_ids, limit):
    for row in rows:
        ranked = search(row["reviews"], index, item_ids, limit)
        yield row, ranked


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    args = utils.parse_args()
    utils.set_seed()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    catalog, train, test = utils.load_data(args.data_dir)
    item_ids = [item["item_id"] for item in catalog]
    validation = utils.split_by_product(train, output / "split.csv")
    index = build_index(catalog)

    val_predictions = predict(validation, index, item_ids, 50)
    metrics = utils.evaluate(val_predictions, output / "validation_predictions.csv")
    print(f"Recall@10 = {metrics['recall_at_10']:.2%}, Recall@50 = {metrics['recall_at_50']:.2%}")

    submission = output / f"{args.student_id}_final.csv"
    test_predictions = predict(test, index, item_ids, 10)
    utils.write_submission(test_predictions, submission)
    print(f"Saved {len(test)} predictions to {submission}")

    inputs = ["catalog.json", "train_gold.json", "test_queries.json"]
    metrics.update({
        "seed": utils.SEED,
        "k1": K1,
        "b": B,
        "catalog_items": len(catalog),
        "train_queries": len(train) - len(validation),
        "test_queries": len(test),
        "input_sha256": {name: file_hash(args.data_dir / name) for name in inputs},
        "split_sha256": file_hash(output / "split.csv"),
        "submission_sha256": file_hash(submission),
    })
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
