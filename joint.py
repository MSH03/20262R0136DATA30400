import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import dense
import utils


BATCH_SIZE = 16
TEMPERATURE = 0.025
EPOCHS = 2
LENGTH = 224


def tokens(texts, tokenizer, length, special=True):
    result = []
    for i in range(0, len(texts), 1024):
        batch = tokenizer(texts[i:i + 1024], add_special_tokens=special,
                          truncation=True, max_length=length)
        result.extend(batch["input_ids"])
    return result


def prepare(args, folder):
    catalog, labeled, test = utils.load_data(args.data_dir)
    train, validation = utils.training_split(labeled, folder / "split.csv")
    tok = AutoTokenizer.from_pretrained(dense.MODEL, revision=dense.REVISION)
    texts = ["passage: " + utils.product_text(p) for p in catalog]
    products = tokens(texts, tok, LENGTH)
    ids = np.zeros((len(products), LENGTH), dtype=np.int32)
    for i, product in enumerate(products):
        ids[i, :len(product)] = product
    np.save(folder / "products.npy", ids)
    prefix = [tok.cls_token_id] + tok.encode("query: ", add_special_tokens=False)
    np.save(folder / "prefix.npy", np.array(prefix))
    for name, rows in [("train", train), ("validation", validation), ("test", test)]:
        print(name, len(rows), flush=True)
        texts = [r["text"] or "" for row in rows for r in row["reviews"]]
        reviews = tokens(texts, tok, 150, special=False)
        ids = np.zeros((len(texts), 151), dtype=np.int32)
        for i, review in enumerate(reviews):
            ids[i, :len(review) + 1] = review + [tok.sep_token_id]
        np.save(folder / f"{name}.npy", ids.reshape(len(rows), 5, -1))


def questions(reviews, order, prefix, length):
    # 각 리뷰에 같은 길이를 먼저 배정하고 짧은 리뷰에서 남은 자리를 나눠 씀
    texts = []
    for group, indices in zip(reviews, order):
        selected = group[indices]
        sizes = (selected != 0).sum(1)
        room = length - len(prefix)
        limits = np.minimum(sizes, room // len(indices))
        for j in np.argsort(sizes, kind="stable"):
            limits[j] += min(sizes[j] - limits[j], room - limits.sum())
        text = [prefix]
        for row, size, limit in zip(selected, sizes, limits):
            text.extend([row[:limit - 1], row[size - 1:size]])
        texts.append(torch.from_numpy(np.concatenate(text)))
    return pad_sequence(texts, batch_first=True)


def encode(model, ids):
    ids = ids.to(device=model.device, dtype=torch.long)
    mask = ids != 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(input_ids=ids, attention_mask=mask).last_hidden_state
    mean = (output.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    return F.normalize(mean, dim=1)


def loss_for_batch(model, left, right, products, product_ids):
    # 같은 상품의 리뷰 3개와 2개를 따로 읽음
    a = encode(model, left)
    b = encode(model, right)
    q = F.normalize(0.6 * a + 0.4 * b, dim=1)
    p = encode(model, products)
    n = len(q)
    target = torch.arange(n, device=q.device)
    # 다른 질문에서 뽑아 온 오답이 내 정답과 같으면 중복된 점수는 제외
    duplicated = product_ids[:n, None] == product_ids[None, n:]
    scores = (q @ p.T) / TEMPERATURE
    scores[:, n:] = scores[:, n:].masked_fill(duplicated, -10000)
    item_loss = F.cross_entropy(scores, target)
    reverse_loss = F.cross_entropy(scores[:, :n].T, target)
    support = (a @ b.T) / TEMPERATURE
    same_item = (F.cross_entropy(support, target) + F.cross_entropy(support.T, target)) / 2
    return item_loss + 0.3 * reverse_loss + 0.35 * same_item


def batches(rows):
    # 카테고리가 같은 질문을 네 개씩 묶어 비슷한 정답 상품끼리도 비교
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["category_path"], []).append(i)
    chunks = []
    for group in groups.values():
        random.shuffle(group)
        chunks.extend(group[i:i + 4] for i in range(0, len(group), 4))
    random.shuffle(chunks)
    order = [i for group in chunks for i in group]
    return [order[i:i + BATCH_SIZE] for i in range(0, len(order), BATCH_SIZE)]


def train(args, folder, path):
    labeled = json.loads((args.data_dir / "train_gold.json").read_bytes())
    rows, _ = utils.training_split(labeled, folder / "split.csv")
    reviews = np.load(folder / "train.npy")
    products = torch.from_numpy(np.load(folder / "products.npy"))
    prefix = np.load(folder / "prefix.npy")
    gold = np.load(args.baseline / "wide/pairs.npy")[:, 0]
    negatives = np.load(args.baseline / "wide/negatives.npy")
    model = AutoModel.from_pretrained(args.baseline / "ltr/checkpoint").cuda()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-6)
    steps = EPOCHS * math.ceil(len(rows) / BATCH_SIZE)
    schedule = get_linear_schedule_with_warmup(optimizer, math.ceil(steps * 0.08), steps)
    print(torch.cuda.get_device_name(), len(rows), flush=True)
    for epoch in range(EPOCHS):
        running = 0
        for step, batch in enumerate(batches(rows), 1):
            order = np.array([np.random.permutation(5) for _ in batch])
            left = questions(reviews[batch], order[:, :3], prefix, LENGTH)
            right = questions(reviews[batch], order[:, 3:], prefix, LENGTH)
            # 가까운 오답 20개에서 주로 고르고 가끔 100위까지 범위를 넓힘
            rank = [random.randrange(20 if random.random() < 0.75 else 100) for _ in batch]
            ids = np.concatenate([gold[batch], negatives[batch, rank]])
            docs = products[ids]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for_batch(model, left, right, docs, torch.as_tensor(ids, device="cuda"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            running += loss.item()
            if step % 100 == 0 or step == 1 or step * BATCH_SIZE == len(rows):
                print(epoch + 1, step, round(running / step, 5), flush=True)
        model.save_pretrained(path / f"epoch_{epoch + 1}")


@torch.inference_mode()
def evaluate(args, folder, path):
    checkpoint = path / f"epoch_{args.epoch}"
    output = path / f"vectors_{args.epoch}"
    output.mkdir(exist_ok=True)
    model = AutoModel.from_pretrained(checkpoint).cuda().eval()
    file = output / "products.npy"
    if file.exists():
        products = torch.from_numpy(np.load(file)).cuda()
    else:
        docs = torch.from_numpy(np.load(folder / "products.npy"))
        products = torch.cat([encode(model, batch) for batch in docs.split(48)])
        np.save(file, products.cpu().numpy())
    prefix = np.load(folder / "prefix.npy")
    ids = json.loads((args.baseline / "wide/ids.json").read_bytes())
    name = args.stage
    reviews = np.load(folder / f"{name}.npy")
    vectors = []
    for start in range(0, len(reviews), 32):
        block = reviews[start:start + 32]
        order = np.tile(np.arange(5), (len(block), 1))
        full = encode(model, questions(block, order, prefix, 448))
        a = encode(model, questions(block, order[:, :3], prefix, LENGTH))
        b = encode(model, questions(block, order[:, 3:], prefix, LENGTH))
        vectors.append(F.normalize(full + 0.6 * a + 0.4 * b, dim=1))
        if start % 2048 == 0:
            print(name, start, flush=True)
    q = torch.cat(vectors)
    np.save(output / f"{name}.npy", q.cpu().numpy())
    if name == "validation":
        search = dense.search(ids[name], q, products, ids["items"], 50)
        utils.save_validation(search, output, epoch=args.epoch)


def main():
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--epoch", type=int, choices=[1, 2], default=2)
    parser.add_argument("--stage", choices=["prepare", "fit", "train", "validation", "test"])
    args = parser.parse_args()
    utils.set_seed()
    path = args.output_dir / "joint"
    folder = path / "tokens"
    folder.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(args, folder)
    elif args.stage == "fit":
        train(args, folder, path)
    else:
        evaluate(args, folder, path)


if __name__ == "__main__":
    main()
