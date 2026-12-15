import argparse
import csv
import html
import json
import random
import re
from pathlib import Path

import numpy as np
import torch


SEED = 42
FIELDS = ("title", "store", "features", "description")
RANK_COLUMNS = [f"item_id_{i}" for i in range(1, 11)]


def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--student-id", required=True)
    return parser


def parse_args():
    return make_parser().parse_args()


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def load_data(data_dir):
    catalog = json.loads((data_dir / "catalog.json").read_bytes())
    train = json.loads((data_dir / "train_gold.json").read_bytes())
    test = json.loads((data_dir / "test_queries.json").read_bytes())
    catalog.sort(key=lambda item: item["item_id"])
    return catalog, train, test


def split_by_product(train, path):
    # 같은 상품이 학습과 검증에 섞이지 않도록 상품 ID 기준으로 10% 추출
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


def training_split(rows, path):
    validation = split_by_product(rows, path)
    # 검증용 상품의 리뷰는 학습에서 뺌
    val_ids = {row["item_id"] for row in validation}
    training = [row for row in rows if row["item_id"] not in val_ids]
    return training, validation


def product_text(item):
    return " ".join(item[field] or "" for field in FIELDS)


def review_text(reviews):
    return " ".join(review["text"] or "" for review in reviews)


def tokenize(text):
    text = html.unescape(text)
    text = re.sub(r"</?[A-Za-z][^<>]{0,250}>", " ", text)
    return re.findall(r"[^\W_]+", text.casefold())


def top_items(scores, item_ids, limit):
    # 점수가 같으면 처음에 정렬한 상품 ID 순서 유지
    ranking = np.argsort(-scores, kind="stable")
    return [item_ids[i] for i in ranking[:limit]]


def rank_candidates(rows, candidates, total, item_ids, limit):
    for row, items, values in zip(rows, candidates, total):
        order = np.argsort(-values, kind="stable")
        top = items[order[:limit]]
        yield row, [item_ids[i] for i in top]


def evaluate(predictions, path):
    total = 0
    hits10 = 0
    hits50 = 0
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["query_id", "true_item_id", "rank_in_top50", *RANK_COLUMNS])
        for row, ranked in predictions:
            total += 1
            gold = row["item_id"]
            rank = None
            if gold in ranked:
                rank = ranked.index(gold) + 1
                hits50 += 1
                if rank <= 10:
                    hits10 += 1
            writer.writerow([row["query_id"], gold, rank, *ranked[:10]])

    return {
        "validation_queries": total,
        "hits_at_10": hits10,
        "recall_at_10": hits10 / total,
        "hits_at_50": hits50,
        "recall_at_50": hits50 / total,
    }


def write_submission(predictions, path):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["query_id", *RANK_COLUMNS])
        for row, ranked in predictions:
            writer.writerow([row["query_id"], *ranked])


def save_validation(predictions, output, **settings):
    metrics = evaluate(predictions, output / "validation_predictions.csv")
    metrics.update(settings)
    text = json.dumps(metrics, indent=2)
    (output / "metrics.json").write_text(text, encoding="utf-8")
    print(metrics, flush=True)
