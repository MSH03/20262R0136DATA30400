import json
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import get_linear_schedule_with_warmup

import utils


MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
EPOCHS = 2
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
REVIEW_LENGTH = 48
PRODUCT_LENGTH = 141


def tokenize(texts, tokenizer, limit):
    result = []
    for start in range(0, len(texts), 1024):
        batch = tokenizer(texts[start:start + 1024], add_special_tokens=False,
                          truncation=True, max_length=limit)
        result.extend(batch["input_ids"])
    return result


def review_tokens(rows, tokenizer):
    # 앞의 리뷰가 길어도 나머지 리뷰가 들어가도록 한 개당 48토큰씩 사용
    texts = [r["text"] or "" for row in rows for r in row["reviews"]]
    reviews = tokenize(texts, tokenizer, REVIEW_LENGTH)
    queries = []
    for i in range(0, len(reviews), 5):
        ids = [tokenizer.cls_token_id]
        for review in reviews[i:i + 5]:
            ids.extend(review)
        queries.append(torch.tensor(ids + [tokenizer.sep_token_id]))
    return queries


def score_pairs(model, queries, products, candidates):
    # 리뷰 5개에 후보 상품을 하나씩 붙여서 점수를 구함
    pairs = []
    lengths = []
    for query, items in zip(queries, candidates):
        for item in items:
            pairs.append(torch.cat([query, products[item]]))
            lengths.append(len(query))

    ids = pad_sequence(pairs, batch_first=True).to(model.device)
    # [CLS] 리뷰 [SEP]까지는 0, 그 뒤 상품 정보는 1로 구분
    positions = torch.arange(ids.size(1), device=model.device)
    review_end = torch.tensor(lengths, device=model.device).unsqueeze(1)
    product_part = positions >= review_end
    use_bf16 = model.device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        output = model(input_ids=ids, attention_mask=ids != 0, token_type_ids=product_part.long())
    # 한 줄에 질문 하나의 후보 점수를 모음
    return output.logits.float().reshape(len(queries), -1)


def train(model, queries, products, gold, negatives):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    steps = math.ceil(len(queries) / BATCH_SIZE) * EPOCHS
    warmup = math.ceil(steps * 0.06)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, steps)
    order = list(range(len(queries)))
    losses = []
    model.train()
    for epoch in range(EPOCHS):
        random.shuffle(order)
        total_loss = 0
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            questions = [queries[i] for i in batch]
            candidates = []
            for i in batch:
                # 오답 20개 중 1위는 항상 넣고 나머지 19개에서 2개를 뽑음
                wrong = negatives[i]
                candidates.append([gold[i], wrong[0]] + random.sample(wrong[1:], 2))

            optimizer.zero_grad(set_to_none=True)
            scores = score_pairs(model, questions, products, candidates)
            # 정답 상품을 맨 앞에 넣었으니 정답 위치는 전부 0
            labels = torch.zeros(len(batch), dtype=torch.long, device=model.device)
            loss = F.cross_entropy(scores, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(batch)
            count = start + len(batch)
            if count % 1600 == 0 or count == len(order):
                print(f"Epoch {epoch + 1}  {count}/{len(order)}  loss {total_loss / count:.4f}", flush=True)
        losses.append(total_loss / len(order))
    return losses


@torch.inference_mode()
def predict(model, queries, products, candidates):
    model.eval()
    # 질문 하나당 후보가 100개라 두 질문씩 나눠서 계산
    scores = np.empty(candidates.shape, dtype=np.float32)
    for start in range(0, len(queries), 2):
        end = min(start + 2, len(queries))
        batch = score_pairs(model, queries[start:end], products, candidates[start:end])
        scores[start:end] = batch.cpu().numpy()
        if start % 400 == 0:
            print(f"Scored {end}/{len(queries)}", flush=True)
    return scores


def main():
    args = utils.parse_args()
    utils.set_seed()
    output = args.output_dir / "cross"
    data = np.load(output / "candidates.npz")
    catalog, labeled, test = utils.load_data(args.data_dir)
    training, validation = utils.training_split(labeled, output / "split.csv")
    item_index = {item["item_id"]: i for i, item in enumerate(catalog)}
    gold = [item_index[row["item_id"]] for row in training]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, use_safetensors=True).to(device)
    print("Tokenizing products and training reviews", flush=True)
    texts = [utils.product_text(item) for item in catalog]
    tokens = tokenize(texts, tokenizer, PRODUCT_LENGTH)
    products = [torch.tensor(ids + [tokenizer.sep_token_id]) for ids in tokens]
    queries = review_tokens(training, tokenizer)
    losses = train(model, queries, products, gold, data["negatives"].tolist())
    model.save_pretrained(output / "checkpoint")

    info = {
        "model": MODEL, "revision": REVISION, "seed": utils.SEED,
        "epochs": EPOCHS, "training_loss": losses,
    }
    (output / "training.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    # 상위 100개 상품만 다시 읽고 점수는 기존 순서에 맞춰 저장
    for name, rows in [("validation", validation), ("test", test)]:
        print(name, flush=True)
        queries = review_tokens(rows, tokenizer)
        scores = predict(model, queries, products, data[name])
        np.save(output / f"{name}_logits.npy", scores)


if __name__ == "__main__":
    main()
