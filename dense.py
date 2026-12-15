import json

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

import utils


MODEL = "intfloat/e5-base"
REVISION = "b533fe4636f4a2507c08ddab40644d20b0006d6a"
BATCH_SIZE = 64
MAX_LENGTH = 512


def embed_batch(texts, tokenizer, model, max_length):
    inputs = tokenizer(texts, padding=True, truncation=True,
                       max_length=max_length, return_tensors="pt").to(model.device)
    use_bf16 = model.device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        tokens = model(**inputs).last_hidden_state

    # 길이를 맞추려고 넣은 패딩은 평균에서 뺌
    mask = inputs["attention_mask"].unsqueeze(-1)
    mean = (tokens.float() * mask).sum(dim=1) / mask.sum(dim=1)
    return F.normalize(mean, dim=1)


def encode(texts, tokenizer, model):
    # 길이가 비슷한 문장끼리 묶어서 빈칸으로 채우는 부분을 줄임
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vectors = torch.empty(len(texts), model.config.hidden_size, device=model.device)
    for start in range(0, len(texts), BATCH_SIZE):
        indices = order[start:start + BATCH_SIZE]
        batch = [texts[i] for i in indices]
        vectors[indices] = embed_batch(batch, tokenizer, model, MAX_LENGTH)
        if start % 6400 == 0:
            print(f"{start + len(batch)} / {len(texts)}", flush=True)
    return vectors


def encode_queries(rows, tokenizer, model):
    # 긴 입력은 뒤가 잘리니까 리뷰 5개가 한 번씩 맨 앞에 오도록 순서를 바꿈
    total = 0
    for i in range(5):
        texts = []
        for row in rows:
            reviews = row["reviews"]
            ordered = reviews[i:] + reviews[:i]
            texts.append("query: " + utils.review_text(ordered))

        print(f"Review order {i + 1} / 5", flush=True)
        total = total + encode(texts, tokenizer, model)

    # 다섯 순서에서 얻은 벡터의 평균을 구하고 길이를 1로 맞춤
    return F.normalize(total / 5, dim=1)


def search(rows, queries, products, item_ids, limit):
    for start in range(0, len(rows), BATCH_SIZE):
        batch = queries[start:start + BATCH_SIZE]

        # 길이를 1로 맞춘 벡터끼리 내적하면 코사인 유사도가 됨
        scores = batch @ products.T
        ranking = torch.argsort(scores, dim=1, descending=True, stable=True)
        for row, indices in zip(rows[start:start + BATCH_SIZE], ranking[:, :limit].tolist()):
            yield row, [item_ids[i] for i in indices]


def load_encoder():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=True)
    return tokenizer, model.to(device)


@torch.inference_mode()
def predict(catalog, validation, test, tokenizer, model, output, student_id, settings):
    model.eval()
    item_ids = [item["item_id"] for item in catalog]
    print("Catalog", flush=True)
    texts = ["passage: " + utils.product_text(item) for item in catalog]
    products = encode(texts, tokenizer, model)
    np.save(output / "products.npy", products.cpu().numpy())

    print("Validation", flush=True)
    queries = encode_queries(validation, tokenizer, model)
    np.save(output / "validation.npy", queries.cpu().numpy())
    predictions = search(validation, queries, products, item_ids, 50)
    metrics = utils.evaluate(predictions, output / "validation_predictions.csv")
    metrics.update(settings)
    metrics.update(model=MODEL, revision=REVISION, max_length=MAX_LENGTH, seed=utils.SEED)
    metrics["review_orders"] = 5
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(metrics, flush=True)

    print("Test", flush=True)
    queries = encode_queries(test, tokenizer, model)
    np.save(output / "test.npy", queries.cpu().numpy())
    submission = output / f"{student_id}_final.csv"
    predictions = search(test, queries, products, item_ids, 10)
    utils.write_submission(predictions, submission)
    print(f"Saved {len(test)} predictions to {submission}")


def main():
    args = utils.parse_args()
    utils.set_seed()
    output = args.output_dir / "dense"
    output.mkdir(parents=True, exist_ok=True)

    catalog, train, test = utils.load_data(args.data_dir)
    validation = utils.split_by_product(train, output / "split.csv")
    tokenizer, model = load_encoder()
    predict(catalog, validation, test, tokenizer, model, output, args.student_id, {})


if __name__ == "__main__":
    main()
