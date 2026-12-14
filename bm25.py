import argparse
import csv
import hashlib
import html
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch


SEED = 42
K1 = 1.2
B = 0.75
FIELDS = ("title", "store", "features", "description")
RANK_COLUMNS = [f"item_id_{i}" for i in range(1, 11)]


def tokenize(text):
    text = re.sub(r"</?[A-Za-z][^<>]{0,250}>", " ", html.unescape(text))
    return re.findall(r"[^\W_]+", text.casefold())


def split_by_product(train, path):
    products = sorted({row["item_id"] for row in train})
    val_ids = set(random.sample(products, len(products) // 10))
    validation = []

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["query_id", "item_id", "split"])
        for row in train:
            split = "train"
            if row["item_id"] in val_ids:
                split = "validation"
                validation.append(row)
            writer.writerow([row["query_id"], row["item_id"], split])
    return validation


def build_index(catalog):
    # 단어별로 그 단어가 등장한 상품 번호, 등장 횟수를 모음
    postings = defaultdict(list)
    lengths = []
    for i, item in enumerate(catalog):
        text = " ".join(item[field] or "" for field in FIELDS)
        words = tokenize(text)
        lengths.append(len(words))
        for word, count in Counter(words).items():
            postings[word].append((i, count))

    n = len(catalog)
    lengths = np.array(lengths)
    avg_length = lengths.mean()

    # 상품별 단어 점수는 어떤 리뷰가 들어와도 같으니 한 번만 계산
    index = {}
    for word, entries in postings.items():
        docs, tf = np.array(entries).T
        df = len(docs)
        idf = np.log1p((n - df + 0.5) / (df + 0.5))
        length_penalty = K1 * (1 - B + B * lengths[docs] / avg_length)
        tf_weight = (K1 + 1) * tf / (tf + length_penalty)
        index[word] = (docs, idf * tf_weight)
    return index


def search(reviews, index, item_ids, limit):
    # 리뷰 5개에서 같은 단어가 여러 번 나와도 한 번만 반영
    text = " ".join(review["text"] or "" for review in reviews)
    words = set(tokenize(text))
    scores = np.zeros(len(item_ids))
    for word in sorted(words):
        if word in index:
            docs, points = index[word]
            scores[docs] += points

    # 동점이면 기존 상품 ID 순서 유지
    ranking = np.argsort(-scores, kind="stable")
    return [item_ids[i] for i in ranking[:limit]]


def evaluate(validation, index, item_ids, path):
    hits10 = 0
    hits50 = 0
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["query_id", "true_item_id", "rank_in_top50", *RANK_COLUMNS])
        for row in validation:
            ranked = search(row["reviews"], index, item_ids, 50)
            gold = row["item_id"]
            rank = None
            if gold in ranked:
                rank = ranked.index(gold) + 1
                hits50 += 1
                if rank <= 10:
                    hits10 += 1
            writer.writerow([row["query_id"], gold, rank, *ranked[:10]])

    return {
        "validation_queries": len(validation),
        "hits_at_10": hits10,
        "recall_at_10": hits10 / len(validation),
        "hits_at_50": hits50,
        "recall_at_50": hits50 / len(validation),
    }


def write_submission(test, index, item_ids, path):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["query_id", *RANK_COLUMNS])
        for row in test:
            ranked = search(row["reviews"], index, item_ids, 10)
            writer.writerow([row["query_id"], *ranked])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--student-id", required=True)
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    data = args.data_dir
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((data / "catalog.json").read_bytes())
    train = json.loads((data / "train_gold.json").read_bytes())
    test = json.loads((data / "test_queries.json").read_bytes())
    catalog.sort(key=lambda item: item["item_id"])
    item_ids = [item["item_id"] for item in catalog]

    validation = split_by_product(train, output / "split.csv")
    index = build_index(catalog)
    metrics = evaluate(validation, index, item_ids, output / "validation_predictions.csv")
    print(f"Recall@10 = {metrics['recall_at_10']:.2%}, Recall@50 = {metrics['recall_at_50']:.2%}")

    submission = output / f"{args.student_id}_final.csv"
    write_submission(test, index, item_ids, submission)
    print(f"Saved {len(test)} predictions to {submission}")

    metrics.update({
        "seed": SEED, "k1": K1, "b": B,
        "catalog_items": len(catalog),
        "train_queries": len(train) - len(validation),
        "test_queries": len(test),
        "input_sha256": {name: file_hash(data / name) for name in
                         ("catalog.json", "train_gold.json", "test_queries.json")},
        "split_sha256": file_hash(output / "split.csv"),
        "submission_sha256": file_hash(submission),
    })
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


if __name__ == "__main__":
    main()
