import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import combine
import dense
import utils


BATCH_SIZE = 32
LEARNING_RATE = 5e-6
TEMPERATURE = 0.02


def category_targets(rows, gold, products):
    names = sorted({row["category_path"] for row in rows})
    index = {name: i for i, name in enumerate(names)}
    labels = torch.tensor([index[row["category_path"]] for row in rows])
    centers = torch.zeros(len(names), products.size(1))
    # 같은 카테고리의 상품 벡터를 더한 뒤 길이를 1로 맞춤
    centers.index_add_(0, labels, products[gold].cpu())
    centers = F.normalize(centers, dim=1)
    return labels.to(products.device), centers.to(products.device)


def train(rows, gold, negatives, products, tokenizer, model, categories=None):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    steps = math.ceil(len(rows) / BATCH_SIZE)
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(steps * 0.06), steps)
    order = list(range(len(rows)))
    random.shuffle(order)
    total_loss = 0

    for start in range(0, len(rows), BATCH_SIZE):
        batch = order[start:start + BATCH_SIZE]
        texts = []
        for i in batch:
            reviews = rows[i]["reviews"].copy()
            random.shuffle(reviews)
            texts.append("query: " + utils.review_text(reviews))

        optimizer.zero_grad(set_to_none=True)
        queries = dense.embed_batch(texts, tokenizer, model, 256)

        # 앞쪽은 배치 안의 정답 상품들, 뒤쪽은 질문마다 따로 고른 오답 20개
        batch_scores = queries @ products[gold[batch]].T
        wrong_products = products[negatives[batch]]
        hard_scores = (queries.unsqueeze(1) * wrong_products).sum(dim=2)
        scores = torch.cat([batch_scores, hard_scores], dim=1)

        # 뒤에 오답만 추가했으니 정답 위치는 여전히 대각선
        labels = torch.arange(len(batch), device=model.device)
        loss = F.cross_entropy(scores / TEMPERATURE, labels)
        if categories is not None:
            # 같은 리뷰 벡터로 상품 순위와 카테고리를 같이 학습
            targets, centers = categories
            category_scores = queries @ centers.T
            category_loss = F.cross_entropy(category_scores / TEMPERATURE, targets[batch])
            loss += 0.5 * category_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * len(batch)
        if start % 1600 == 0:
            print(start + len(batch), total_loss / (start + len(batch)), flush=True)
    return total_loss / len(rows)


def candidate_scores(name, queries, products, results, new_weight=0.25):
    # 기존 후보 100개를 그대로 두고 새 E5로 한 번 더 점수를 매김
    data = np.load(results / "cross" / "candidates.npz")
    candidates = data[name]
    scores = np.empty(candidates.shape, dtype=np.float32)
    for start in range(0, len(queries), BATCH_SIZE):
        end = start + BATCH_SIZE
        batch = queries[start:end] @ products.T
        for i, values in enumerate(batch):
            row = start + i
            scores[row] = values[candidates[row]]

    word = combine.scale(data[name + "_tfidf"])
    original = combine.scale(data[name + "_dense"])
    cross = combine.scale(np.load(results / "cross" / f"{name}_logits.npy"))

    # 전체에서 E5 비중은 45%로 두고 그 안에서 두 모델의 비율만 바꿈
    semantic = (1 - new_weight) * original + new_weight * combine.scale(scores)
    total = combine.TFIDF_WEIGHT * word + combine.DENSE_WEIGHT * semantic
    total += combine.CROSS_WEIGHT * cross
    return candidates, total


def submit(args, validation, test, item_ids, products, output):
    queries = np.load(output / "validation.npy")
    candidates, total = candidate_scores("validation", queries, products, args.output_dir)
    val = utils.rank_candidates(validation, candidates, total, item_ids, 50)
    utils.save_validation(val, output, new_e5_weight=0.25)

    queries = np.load(output / "test.npy")
    candidates, total = candidate_scores("test", queries, products, args.output_dir)
    predictions = utils.rank_candidates(test, candidates, total, item_ids, 10)
    utils.write_submission(predictions, output / f"{args.student_id}_final.csv")


def main():
    parser = utils.make_parser()
    parser.add_argument("--category", action="store_true")
    args = parser.parse_args()
    utils.set_seed()
    output = args.output_dir / ("aspect" if args.category else "hard")
    output.mkdir(parents=True, exist_ok=True)
    ltr = args.output_dir / "ltr"
    catalog, labeled, test = utils.load_data(args.data_dir)
    rows, validation = utils.training_split(labeled, output / "split.csv")
    item_ids = [item["item_id"] for item in catalog]
    index = {item: i for i, item in enumerate(item_ids)}

    # 상품 벡터는 그대로 두고 리뷰를 읽는 E5만 한 번 더 학습
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(dense.MODEL, revision=dense.REVISION)
    model = AutoModel.from_pretrained(ltr / "checkpoint").to(device)
    products = torch.tensor(np.load(ltr / "dense" / "products.npy"), device=device)
    gold = torch.tensor([index[row["item_id"]] for row in rows], device=device)
    negatives = np.load(args.output_dir / "cross" / "candidates.npz")["negatives"]
    negatives = torch.tensor(negatives, device=device, dtype=torch.long)
    categories = category_targets(rows, gold, products) if args.category else None
    loss = train(rows, gold, negatives, products, tokenizer, model, categories)
    model.save_pretrained(output / "checkpoint")

    print(f"Training loss {loss:.4f}", flush=True)
    model.eval()
    with torch.inference_mode():
        for name, group in [("validation", validation), ("test", test)]:
            queries = dense.encode_queries(group, tokenizer, model)
            np.save(output / f"{name}.npy", queries.cpu().numpy())

    submit(args, validation, test, item_ids, products.cpu().numpy(), output)


if __name__ == "__main__":
    main()
