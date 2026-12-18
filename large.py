import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import joint
import utils


MODEL = "intfloat/e5-large"
REVISION = "4dc6d853a804b9c8886ede6dda8a073b7dc08a81"
BATCH = 48
EPOCHS = 4


def prepare(args, folder):
    catalog, labeled, test = utils.load_data(args.data_dir)
    train, validation = utils.training_split(labeled, folder / "split.csv")
    vocab = AutoTokenizer.from_pretrained(args.model_dir or MODEL, revision=REVISION)
    prefix = [vocab.cls_token_id] + vocab.encode("query: ", add_special_tokens=False)
    np.save(folder / "prefix.npy", prefix)
    positions = {p["item_id"]: i for i, p in enumerate(catalog)}
    np.save(folder / "gold.npy", [positions[row["item_id"]] for row in train])
    categories = [row["category_path"] for row in train]
    np.save(folder / "categories.npy", np.unique(categories, return_inverse=True)[1])
    docs = ["passage: " + utils.product_text(p) for p in catalog]
    products = joint.tokens(docs, vocab, 320)
    values = np.zeros((len(catalog), 320), dtype=np.int32)
    for i, ids in enumerate(products):
        values[i, :len(ids)] = ids
    np.save(folder / "products.npy", values)
    for name, rows in [("train", train), ("validation", validation), ("test", test)]:
        texts = [review["text"] or "" for row in rows for review in row["reviews"]]
        tokens = joint.tokens(texts, vocab, 192, special=False)
        values = np.zeros((len(tokens), 193), dtype=np.int32)
        for i, ids in enumerate(tokens):
            values[i, :len(ids) + 1] = ids + [vocab.sep_token_id]
        np.save(folder / f"{name}.npy", values.reshape(len(rows), 5, -1))
        print("Prepared", name, len(rows), flush=True)


def batches(categories, size):
    groups = []
    for value in np.unique(categories):
        rows = np.flatnonzero(categories == value)
        np.random.shuffle(rows)
        groups.extend(rows[i:i + size] for i in range(0, len(rows), size))
    random.shuffle(groups)
    indices = np.concatenate(groups)
    for i in range(0, len(indices), BATCH):
        yield indices[i:i + BATCH]


def contrast(left, right):
    scores = left @ right.T / 0.022
    target = torch.arange(len(scores), device=scores.device)
    return (F.cross_entropy(scores, target) + F.cross_entropy(scores.T, target)) / 2


def cached_loss(model, inputs, chunk, encode=joint.encode, pair_loss=contrast):
    # 48개 상품을 한꺼번에 비교하되, BERT는 메모리에 맞춰 나눠서 실행
    batches = []
    encoded = []
    with torch.no_grad():
        for tokens in inputs:
            vectors = []
            for block in tokens.split(chunk):
                batches.append((block, torch.cuda.get_rng_state()))
                vectors.append(encode(model, block))
            encoded.append(torch.cat(vectors).requires_grad_())
    docs, *views = encoded
    if len(views) == 1:
        loss = pair_loss(views[0], docs)
    else:
        left, right = views
        query = F.normalize(0.6 * left + 0.4 * right, dim=1)
        loss = pair_loss(query, docs) + 0.2 * pair_loss(left, right)
    loss.backward()
    # 처음 계산할 때와 같은 단어가 dropout에서 빠지게 난수 상태도 복원
    grads = [g for x in encoded for g in x.grad.split(chunk)]
    for (block, state), grad in zip(batches, grads):
        torch.cuda.set_rng_state(state)
        encode(model, block).backward(grad)
    return loss.item()


def train(args, folder):
    products = torch.from_numpy(np.load(folder / "products.npy"))
    reviews = np.load(folder / "train.npy")
    gold = np.load(folder / "gold.npy")
    prefix = np.load(folder / "prefix.npy")
    categories = np.load(folder / "categories.npy")
    model = AutoModel.from_pretrained(args.model_dir or MODEL, revision=REVISION,
                                      use_safetensors=True).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
    steps = EPOCHS * math.ceil(len(gold) / BATCH)
    schedule = get_linear_schedule_with_warmup(optimizer, math.ceil(steps * 0.08), steps)
    for epoch in range(1, EPOCHS + 1):
        running = 0
        # 처음에는 서로 다른 종류를 섞고 뒤로 갈수록 비슷한 상품끼리 비교
        for step, batch in enumerate(batches(categories, 3 * epoch), 1):
            order = np.stack([np.random.permutation(5) for _ in batch])
            inputs = [products[gold[batch]]]
            if step % 2:
                inputs.append(joint.questions(reviews[batch], order, prefix, 320))
            else:
                inputs.append(joint.questions(reviews[batch], order[:, :3], prefix, 208))
                inputs.append(joint.questions(reviews[batch], order[:, 3:], prefix, 160))
            optimizer.zero_grad(set_to_none=True)
            running += cached_loss(model, inputs, args.chunk)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            if step in (1, 5) or step % 25 == 0:
                memory = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                print("Train", epoch, step, round(running / step, 4), memory, flush=True)
        if epoch in (2, 4):
            model.save_pretrained(folder / f"epoch_{epoch}")


@torch.inference_mode()
def predict(args, folder):
    model = AutoModel.from_pretrained(folder / f"epoch_{args.epoch}").cuda().eval()
    path = folder / f"vectors_{args.epoch}"
    path.mkdir(exist_ok=True)
    docfile = path / "products.npy"
    if docfile.exists():
        products = torch.from_numpy(np.load(docfile)).cuda()
    else:
        docs = torch.from_numpy(np.load(folder / "products.npy"))
        vectors = []
        for i, tokens in enumerate(docs.split(32)):
            vectors.append(joint.encode(model, tokens))
            if i % 250 == 0:
                print("Products", i * 32, flush=True)
        products = torch.cat(vectors)
        np.save(docfile, products.cpu().numpy())
    name = args.stage
    reviews = np.load(folder / f"{name}.npy")
    prefix = np.load(folder / "prefix.npy")
    vectors = []
    for i in range(0, len(reviews), 24):
        x = reviews[i:i + 24]
        order = np.tile(np.arange(5), (len(x), 1))
        full = joint.encode(model, joint.questions(x, order, prefix, 480))
        left = joint.encode(model, joint.questions(x, order[:, :3], prefix, 288))
        right = joint.encode(model, joint.questions(x, order[:, 3:], prefix, 224))
        vectors.append(F.normalize(full + 0.6 * left + 0.4 * right, dim=1))
        if i % 2400 == 0:
            print("Encoded", name, i, flush=True)
    queries = torch.cat(vectors)
    np.save(path / f"{name}.npy", queries.cpu().numpy())
    if name == "train":
        return
    width = 300 if name == "validation" else 100
    wide = np.load(args.baseline / "wide" / f"{name}.npz")["items"][:, :width]
    old = np.load(args.output_dir / f"previous_{name}.npy")
    candidates = np.column_stack([wide, old])
    scores = np.empty(candidates.shape, dtype=np.float32)
    top = np.empty((len(queries), 100), dtype=np.int32)
    best = np.empty(top.shape, dtype=np.float32)
    # 재정렬용 점수와 전체 상품에서 새로 고른 후보를 둘 다 남김
    for i in range(0, len(queries), 128):
        part = slice(i, i + 128)
        sim = queries[part] @ products.T
        idx = torch.as_tensor(candidates[part], device="cuda", dtype=torch.long)
        scores[part] = sim.gather(1, idx).cpu().numpy()
        ranked = torch.argsort(sim, dim=1, descending=True, stable=True)[:, :100]
        top[part] = ranked.cpu().numpy()
        best[part] = sim.gather(1, ranked).cpu().numpy()
    np.savez_compressed(folder / f"{name}_{args.epoch}.npz", scores=scores, top=top, best=best)
    print("Scored", name, args.epoch, len(queries), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["prepare", "fit", "validation", "test", "train"])
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epoch", type=int, choices=[2, 4], default=4)
    parser.add_argument("--chunk", type=int, default=8)
    args = parser.parse_args()
    utils.set_seed()
    folder = args.output_dir / "large"
    folder.mkdir(exist_ok=True, parents=True)
    if args.stage == "prepare":
        prepare(args, folder)
    elif args.stage == "fit":
        train(args, folder)
    else:
        predict(args, folder)


if __name__ == "__main__":
    main()
