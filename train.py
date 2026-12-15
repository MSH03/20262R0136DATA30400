import math
import random

import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

import dense
import utils


BATCH_SIZE = 64
EPOCHS = 3
LEARNING_RATE = 1e-5
WARMUP_RATIO = 0.06
TRAIN_LENGTH = 192
TEMPERATURE = 0.02


def train_epoch(rows, products, tokenizer, model, optimizer, scheduler):
    model.train()
    random.shuffle(rows)
    total_loss = 0

    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        queries = []
        passages = []
        for row in batch:
            # 192토큰 뒤는 잘리니까 매번 리뷰 순서를 섞음
            reviews = row["reviews"].copy()
            random.shuffle(reviews)
            queries.append("query: " + utils.review_text(reviews))
            passages.append(products[row["item_id"]])

        optimizer.zero_grad(set_to_none=True)
        query_vectors = dense.embed_batch(queries, tokenizer, model, TRAIN_LENGTH)
        product_vectors = dense.embed_batch(passages, tokenizer, model, TRAIN_LENGTH)

        # 리뷰와 정답 상품을 같은 순서로 담아서 점수표의 대각선이 정답
        scores = (query_vectors @ product_vectors.T) / TEMPERATURE
        labels = torch.arange(len(batch), device=model.device)
        loss = F.cross_entropy(scores, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * len(batch)
        if (start // BATCH_SIZE + 1) % 50 == 0:
            print(f"{start + len(batch)} / {len(rows)}  loss {loss.item():.4f}", flush=True)

    return total_loss / len(rows)


def main():
    args = utils.parse_args()
    utils.set_seed()
    output = args.output_dir / "ltr" / "dense"
    output.mkdir(parents=True, exist_ok=True)

    catalog, labeled, test = utils.load_data(args.data_dir)
    rows, validation = utils.training_split(labeled, output / "split.csv")
    products = {item["item_id"]: "passage: " + utils.product_text(item) for item in catalog}

    tokenizer, model = dense.load_encoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    steps = math.ceil(len(rows) / BATCH_SIZE) * EPOCHS
    warmup = math.ceil(steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, steps)

    losses = []
    for epoch in range(EPOCHS):
        print(f"Epoch {epoch + 1} / {EPOCHS}", flush=True)
        loss = train_epoch(rows, products, tokenizer, model, optimizer, scheduler)
        print(f"Average loss {loss:.4f}", flush=True)
        losses.append(loss)
        model.save_pretrained(output.parent / "checkpoint")

    settings = {
        "training_queries": len(rows),
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "warmup_ratio": WARMUP_RATIO,
        "train_length": TRAIN_LENGTH,
        "temperature": TEMPERATURE,
        "training_loss": losses,
    }
    dense.predict(catalog, validation, test, tokenizer, model, output, args.student_id, settings)


if __name__ == "__main__":
    main()
