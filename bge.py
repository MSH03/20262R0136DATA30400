import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

import utils
from combine import scale


MODEL = "BAAI/bge-reranker-large"
REVISION = "55611d7bca2a7133960a6d3b71e083071bbfc312"
LEARNING_RATE = 1e-5
BATCH_SIZE = 8


def read_tokens(path):
    with np.load(path) as data:
        ids = torch.from_numpy(data["ids"]).long()
        return [row[:n] for row, n in zip(ids, data["lengths"])]


def score(model, query, products, items):
    # 같은 질문 뒤에 후보 상품을 하나씩 붙임
    pairs = [torch.cat([query, products[i]]) for i in items]
    pad = model.config.pad_token_id
    ids = pad_sequence(pairs, batch_first=True, padding_value=pad).to(model.device)
    use_bf16 = model.device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        output = model(input_ids=ids, attention_mask=ids != pad)
    return output.logits.float().flatten()


@torch.inference_mode()
def check(model, queries, products, pairs):
    model.eval()
    i = max(range(len(queries)), key=lambda j: len(queries[j]))
    for count in [8, 16]:
        logits = score(model, queries[i], products, pairs[i, :count])
        assert logits.shape == (count,) and torch.isfinite(logits).all()
        print(f"Forward pass OK on {model.device}, {count} products", flush=True)


def train(model, queries, products, pairs, output):
    output.mkdir(parents=True)
    # 단어 임베딩은 고정하고 나머지 층만 한 번 학습
    model.base_model.embeddings.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE)
    steps = math.ceil(len(queries) / BATCH_SIZE)
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(steps * 0.06), steps)
    order = list(range(len(queries)))
    random.shuffle(order)
    target = torch.zeros(1, dtype=torch.long, device=model.device)
    total = 0
    for start in range(0, len(order), BATCH_SIZE):
        batch = order[start:start + BATCH_SIZE]
        optimizer.zero_grad(set_to_none=True)
        # 정답은 항상 0번. 질문 8개의 기울기를 모아서 한 번에 반영
        for i in batch:
            scores = score(model, queries[i], products, pairs[i])
            loss = F.cross_entropy(scores.unsqueeze(0), target)
            (loss / len(batch)).backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        count = start + len(batch)
        if count % 800 == 0 or count == len(order):
            print(f"{count}/{len(order)}  loss {total / count:.4f}", flush=True)

    model.save_pretrained(output / "checkpoint")
    settings = dict(model=MODEL, revision=REVISION, negatives=pairs.shape[1] - 1,
                    epochs=1, batch_size=BATCH_SIZE, lr=LEARNING_RATE, loss=total / len(order))
    (output / "training.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")


@torch.inference_mode()
def validate(model, products, data, output, top_k):
    model.eval()
    queries = read_tokens(data / "validation_tokens.npz")
    ids = json.loads((data / "ids.json").read_text(encoding="utf-8"))
    candidates = np.load(data / "validation.npz")
    items = candidates["items"]
    scores = candidates["scores"]
    logits = np.empty((len(queries), top_k), dtype=np.float32)
    start = 0
    for k in [50, 100, 150, 300]:
        if k > top_k:
            break
        # 후보를 늘릴 때는 앞에서 계산한 점수를 그대로 쓰고 새로 들어온 상품만 채점
        path = output / f"validation_{k}.npy"
        if path.exists():
            logits[:, :k] = np.load(path)
        else:
            for i, query in enumerate(queries):
                for left in range(start, k, 16):
                    right = min(left + 16, k)
                    batch = items[i, left:right]
                    logits[i, left:right] = score(model, query, products, batch).cpu().numpy()
                if (i + 1) % 200 == 0:
                    print(f"Top {k}  {i + 1}/{len(queries)}", flush=True)
            np.save(path, logits[:, :k])
        start = k

        # 후보가 달라지면 최저점과 최고점도 달라져서 범위를 다시 맞춤
        retrieval = scale(scores[:, :k])
        bge = scale(logits[:, :k])
        for weight in [0.5, 1.0]:
            total = (1 - weight) * retrieval + weight * bge
            ranked = utils.rank_candidates(ids["validation"], items[:, :k], total, ids["items"], 50)
            folder = output / f"top{k}_weight{weight}"
            folder.mkdir(exist_ok=True)
            utils.save_validation(ranked, folder, top_k=k, bge_weight=weight)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["check", "train", "validate"], default="check")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--negatives", type=int, choices=[7, 15], default=7)
    parser.add_argument("--top-k", type=int, choices=[50, 100, 150, 300], default=150)
    args = parser.parse_args()
    utils.set_seed()
    data = args.output_dir / "wide"
    output = args.output_dir / f"bge{args.negatives}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = args.model_dir or MODEL
    if args.stage == "validate":
        source = output / "checkpoint"
    model = AutoModelForSequenceClassification.from_pretrained(
        source, revision=REVISION, use_safetensors=True
    ).to(device)
    products = read_tokens(data / "products.npz")
    if args.stage == "validate":
        validate(model, products, data, output, args.top_k)
    else:
        queries = read_tokens(data / "train_tokens.npz")
        pairs = np.load(data / "pairs.npy")
        if args.stage == "train":
            train(model, queries, products, pairs[:, :args.negatives + 1], output)
        else:
            check(model, queries, products, pairs)


if __name__ == "__main__":
    main()
