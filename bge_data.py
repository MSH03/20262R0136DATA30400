import csv
import json
import random
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

import utils
from bge import MODEL, REVISION
from rerank import tokenize


def save_tokens(path, rows):
    # 저장할 때만 길이를 맞추고 모델에 넣을 때는 실제 길이만큼 읽음
    lengths = [len(row) for row in rows]
    ids = np.zeros((len(rows), max(lengths)), dtype=np.int32)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = row
    np.savez_compressed(path, ids=ids, lengths=lengths)


def review_tokens(rows, tokenizer):
    texts = [r["text"] or "" for row in rows for r in row["reviews"]]
    reviews = tokenize(texts, tokenizer, 48)
    queries = []
    # 리뷰 5개 사이에는 구분자 하나, 상품 앞에는 두 개가 들어감
    for i in range(0, len(reviews), 5):
        ids = [tokenizer.cls_token_id]
        for review in reviews[i:i + 5]:
            ids.extend(review)
            ids.append(tokenizer.sep_token_id)
        queries.append(ids + [tokenizer.sep_token_id])
    return queries


def sample_pairs(gold, negatives):
    pairs = []
    for correct, wrong in zip(gold, negatives):
        # 1위 오답은 항상 넣고 나머지는 순위 구간별로 뽑음
        near = random.sample(range(1, 20), 7)
        middle = random.sample(range(20, 100), 4)
        far = random.sample(range(100, 300), 3)
        first = [0] + near[:3] + middle[:2] + far[:1]
        extra = near[3:] + middle[2:] + far[1:]
        # 앞의 8개만 쓰면 정답 1개와 오답 7개, 전부 쓰면 오답 15개
        pairs.append([correct] + wrong[first + extra].tolist())
    return np.array(pairs, dtype=np.int32)


def prepare(data_dir, output, tokenizer):
    catalog, labeled, test = utils.load_data(data_dir)
    with (output / "split.csv").open(encoding="utf-8") as file:
        split = {row["query_id"]: row["split"] for row in csv.DictReader(file)}
    training = [row for row in labeled if split[str(row["query_id"])] == "train"]
    validation = [row for row in labeled if split[str(row["query_id"])] == "validation"]
    item_ids = [item["item_id"] for item in catalog]
    positions = {item: i for i, item in enumerate(item_ids)}
    gold = [positions[row["item_id"]] for row in training]
    pairs = sample_pairs(gold, np.load(output / "negatives.npy"))
    np.save(output / "pairs.npy", pairs)

    texts = [utils.product_text(item) for item in catalog]
    products = tokenize(texts, tokenizer, 136)
    save_tokens(output / "products.npz", [p + [tokenizer.sep_token_id] for p in products])
    print("products", len(products), flush=True)
    for name, rows in [("train", training), ("validation", validation), ("test", test)]:
        save_tokens(output / f"{name}_tokens.npz", review_tokens(rows, tokenizer))
        print(name, len(rows), flush=True)

    ids = {
        "items": item_ids,
        "validation": [{"query_id": r["query_id"], "item_id": r["item_id"]} for r in validation],
        "test": [{"query_id": r["query_id"]} for r in test],
    }
    (output / "ids.json").write_text(json.dumps(ids), encoding="utf-8")


def main():
    parser = utils.make_parser()
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir or MODEL, revision=REVISION)
    utils.set_seed()
    prepare(args.data_dir, args.output_dir / "wide", tokenizer)


if __name__ == "__main__":
    main()
