from collections import Counter
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import rerank
import utils


BATCH_SIZE = 16
LEARNING_RATE = 1e-5
TITLE_LENGTH = 48


def tokenize(texts, tokenizer):
    tokens = []
    for start in range(0, len(texts), 512):
        batch = texts[start:start + 512]
        encoded = tokenizer(batch, add_special_tokens=False, verbose=False)
        tokens.extend(encoded["input_ids"])
    return tokens


def product_index(catalog, tokenizer):
    texts = [utils.product_text(item) for item in catalog]
    products = tokenize(texts, tokenizer)
    frequency = Counter()
    for ids in products:
        frequency.update(set(ids))
    # 각 토큰이 몇 개의 상품에 들어 있는지 세서 IDF 계산
    idf = {}
    for token, count in frequency.items():
        idf[token] = math.log((len(catalog) + 1) / (count + 0.5))
    return products, idf


def select_window(ids, limit, weights):
    if len(ids) <= limit:
        return ids

    # 한 칸씩 옮기면서 빠진 단어 점수는 빼고 새로 들어온 단어 점수는 더함
    values = [weights.get(token, 0) for token in ids]
    score = best = sum(values[:limit])
    start = 0
    for end in range(limit, len(ids)):
        score += values[end] - values[end - limit]
        if score > best:
            best = score
            start = end - limit + 1
    return ids[start:start + limit]


def pair_tokens(reviews, product, weights, tokenizer):
    # 리뷰와 상품에 공통으로 나온 단어 중 드문 단어에 점수를 더 줌
    common = {token: weights[token] for token in set(product) if token in weights}
    query = [tokenizer.cls_token_id]
    for review in reviews:
        query.extend(select_window(review, rerank.REVIEW_LENGTH, common))
    query.append(tokenizer.sep_token_id)

    # 상품명이 주로 나오는 앞부분을 남기고 나머지에서 관련 구간을 고름
    head = product[:TITLE_LENGTH]
    body = product[TITLE_LENGTH:]
    selected = select_window(body, rerank.PRODUCT_LENGTH - TITLE_LENGTH, common)
    return torch.tensor(query), torch.tensor(head + selected + [tokenizer.sep_token_id])


def review_groups(rows, tokenizer, idf):
    texts = [r["text"] or "" for row in rows for r in row["reviews"]]
    tokens = tokenize(texts, tokenizer)
    groups = []
    for i in range(0, len(tokens), 5):
        reviews = tokens[i:i + 5]
        # 흔한 단어보다 드문 단어가 있는 구간을 고르려고 IDF를 제곱
        weights = {}
        for review in reviews:
            for token in review:
                weights[token] = idf.get(token, 0) ** 2
        groups.append((reviews, weights))
    return groups


def score_batch(model, tokenizer, groups, products, candidates):
    queries = []
    passages = []
    for (reviews, weights), items in zip(groups, candidates):
        for item in items:
            query, passage = pair_tokens(reviews, products[item], weights, tokenizer)
            queries.append(query)
            passages.append(passage)

    # 상품마다 고른 구간이 달라서 질문과 상품을 한 쌍씩 묶어서 계산
    pairs = [[i] for i in range(len(queries))]
    logits = rerank.score_pairs(model, queries, passages, pairs)
    return logits.reshape(len(groups), -1)


def train(model, tokenizer, groups, products, gold, negatives):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    steps = math.ceil(len(groups) / BATCH_SIZE)
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(steps * 0.06), steps)
    order = list(range(len(groups)))
    random.shuffle(order)
    total_loss = 0
    for start in range(0, len(groups), BATCH_SIZE):
        batch = order[start:start + BATCH_SIZE]
        questions = [groups[i] for i in batch]
        # 정답 하나에 기존 검색에서 헷갈린 오답 20개 중 세 개를 붙임
        items = [[gold[i]] + random.sample(negatives[i], 3) for i in batch]
        optimizer.zero_grad()
        scores = score_batch(model, tokenizer, questions, products, items)
        labels = torch.zeros(len(batch), dtype=torch.long, device=model.device)
        loss = F.cross_entropy(scores, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * len(batch)
        if start % 3200 == 0:
            count = start + len(batch)
            print("Training", count, total_loss / count, flush=True)
    return total_loss / len(groups)


@torch.inference_mode()
def predict(model, tokenizer, groups, products, candidates):
    model.eval()
    scores = np.empty(candidates.shape, dtype=np.float32)
    for start in range(0, len(groups), 8):
        end = start + 8
        logits = score_batch(model, tokenizer, groups[start:end], products, candidates[start:end])
        scores[start:end] = logits.cpu().numpy()
        if start % 800 == 0:
            print("Scored", min(end, len(groups)), "/", len(groups), flush=True)
    return scores


def run(catalog, training, validation, test, top, root, output):
    utils.set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(rerank.MODEL, revision=rerank.REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(root / "cross" / "checkpoint")
    model.to(device)
    products, idf = product_index(catalog, tokenizer)
    val_groups = review_groups(validation, tokenizer, idf)

    # 입력 구간만 바꾼 결과와 추가 학습까지 한 결과를 따로 비교
    before = predict(model, tokenizer, val_groups, products, top["validation"])
    np.save(output / "before.npy", before)

    index = {item["item_id"]: i for i, item in enumerate(catalog)}
    gold = [index[row["item_id"]] for row in training]
    negatives = np.load(root / "cross" / "candidates.npz")["negatives"].tolist()
    train_groups = review_groups(training, tokenizer, idf)
    loss = train(model, tokenizer, train_groups, products, gold, negatives)
    print(f"Training loss {loss:.4f}", flush=True)
    model.save_pretrained(output / "checkpoint")

    test_groups = review_groups(test, tokenizer, idf)
    for name, groups in [("validation", val_groups), ("test", test_groups)]:
        scores = predict(model, tokenizer, groups, products, top[name])
        np.save(output / f"{name}_passages.npy", scores)
