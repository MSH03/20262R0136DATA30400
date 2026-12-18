import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import utils


MODEL = "answerdotai/ModernBERT-base"
REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
GROUP = 5
MAX_QUERY = 384
MAX_ITEM = 128


def tokenize(texts, tokenizer, size):
    result = np.full((len(texts), size), tokenizer.pad_token_id, dtype=np.int32)
    for left in range(0, len(texts), 1024):
        ids = tokenizer(texts[left:left + 1024], add_special_tokens=False,
                        max_length=size, truncation=True)["input_ids"]
        for i, row in enumerate(ids):
            result[left + i, :len(row)] = row
    return result


def prepare(args):
    tok = AutoTokenizer.from_pretrained(args.model_dir or MODEL, revision=REVISION)
    folder = args.output_dir
    catalog, labeled, test = utils.load_data(args.data_dir)
    train, validation = utils.training_split(labeled, folder / "split.csv")
    products = tokenize([utils.product_text(p) for p in catalog], tok, 320)
    np.save(folder / "products.npy", products)
    df = np.zeros(len(tok))
    for item in products:
        df[np.unique(item)] += 1
    idf = np.log((len(products) + 1) / (df + 0.5))
    idf[tok.pad_token_id] = 0
    np.save(folder / "idf.npy", idf.astype(np.float32))
    info = dict(pad=tok.pad_token_id, cls=tok.cls_token_id, sep=tok.sep_token_id)
    (folder / "special.json").write_text(json.dumps(info))
    positions = {item["item_id"]: i for i, item in enumerate(catalog)}
    np.save(folder / "gold.npy", [positions[row["item_id"]] for row in train])
    for name, rows in [("train", train), ("validation", validation), ("test", test)]:
        texts = [r["text"] or "" for row in rows for r in row["reviews"]]
        ids = tokenize(texts, tok, 160)
        np.save(folder / f"{name}.npy", ids.reshape(len(rows), 5, -1))
        print("Prepared", name, len(rows), flush=True)


class Groups:
    def __init__(self, root):
        tokens = json.loads((root / "special.json").read_bytes())
        self.pad, self.cls, self.sep = tokens["pad"], tokens["cls"], tokens["sep"]
        self.docs = np.load(root / "products.npy")
        self.idf = np.load(root / "idf.npy")
        self.count = np.zeros(len(self.idf), dtype=np.int32)
        self.query_terms = np.zeros(len(self.idf), dtype=np.int32)

    def question(self, reviews):
        sizes = (reviews != self.pad).sum(1)
        room = MAX_QUERY - 1 - len(reviews)
        limits = np.minimum(sizes, room // len(reviews))
        for j in np.argsort(sizes, kind="stable"):
            limits[j] += min(sizes[j] - limits[j], room - limits.sum())
        ids = [self.cls]
        for review, length in zip(reviews, limits):
            ids.extend(review[:length])
            ids.append(self.sep)
        return np.array(ids)

    def document(self, item):
        tokens = item[item != self.pad]
        # 리뷰에 나오면서 다섯 상품 중 일부에만 있는 단어를 우선해서 읽음
        importance = self.idf[tokens] * np.minimum(self.query_terms[tokens], 3)
        importance = importance / np.maximum(self.count[tokens], 1)
        if len(tokens) > MAX_ITEM - 2:
            # 상품명은 앞에 두고 나머지 설명에서 단서가 많은 구간 하나를 고름
            first = 48
            size = MAX_ITEM - 2 - first
            sums = np.r_[0, np.cumsum(importance[first:])]
            start = first + np.argmax(sums[size:] - sums[:-size])
            selected = np.r_[:first, start:start + size]
            tokens = tokens[selected]
            importance = importance[selected]
        return tokens, 1 + np.minimum(importance, 8) / 4

    def pack(self, reviews, candidates):
        n = len(reviews)
        size = MAX_QUERY + GROUP * MAX_ITEM
        ids = np.full((n, size), self.pad, dtype=np.int64)
        weights = np.zeros((n, GROUP, size), dtype=np.float32)
        width = 0
        for i, indices in enumerate(candidates):
            q = self.question(reviews[i])
            ids[i, :len(q)] = q
            end = len(q)
            self.count.fill(0)
            self.query_terms.fill(0)
            np.add.at(self.query_terms, q, 1)
            for doc in self.docs[indices]:
                self.count[np.unique(doc)] += 1
            for j, doc in enumerate(self.docs[indices]):
                tokens, weight = self.document(doc)
                ids[i, end] = self.cls
                start = end + 1
                end = start + len(tokens)
                ids[i, start:end] = tokens
                weights[i, j, start:end] = weight
                ids[i, end] = self.sep
                end += 1
            width = max(width, end)
        return torch.from_numpy(ids[:, :width]).cuda(), torch.from_numpy(weights[:, :, :width]).cuda()


class Ranker(nn.Module):
    def __init__(self, source, pad):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(source, revision=REVISION, reference_compile=False,
                                                 attn_implementation="sdpa", use_safetensors=True)
        self.pad = pad
        size = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Linear(size, size), nn.GELU(), nn.LayerNorm(size),
                                  nn.Dropout(0.1), nn.Linear(size, 1))

    def forward(self, ids, weight):
        # 질문은 한 번만 읽고 같은 문맥 안에 있는 상품 다섯 개에 따로 점수를 줌
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = self.encoder(input_ids=ids, attention_mask=ids != self.pad).last_hidden_state
            pooled = weight @ tokens
            pooled = pooled / weight.sum(-1, keepdim=True).clamp(min=1)
            return self.head(pooled).squeeze(-1).float()


def sample(gold, wrong):
    # 가까운 오답 두 개와 조금 더 먼 오답 두 개를 넣고 정답 위치를 섞음
    rank = random.sample(range(10), 2) + [random.randrange(10, 35), random.randrange(35, 100)]
    choices = wrong[rank].tolist()
    label = random.randrange(GROUP)
    choices.insert(label, int(gold))
    return choices, label


def train(args, model, data):
    folder = args.output_dir
    reviews = np.load(folder / "train.npy")
    gold = np.load(folder / "gold.npy")
    wrong = np.load(args.baseline / "wide/negatives.npy")
    optimizer = torch.optim.AdamW([dict(params=model.encoder.parameters(), lr=2e-5),
                                   dict(params=model.head.parameters(), lr=1e-4)])
    steps = math.ceil(len(reviews) / 16) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(steps * 0.08), steps)
    for epoch in range(1, args.epochs + 1):
        order = np.random.permutation(len(gold))
        loss_sum = 0
        hits = 0
        model.train()
        for start in range(0, len(order), 16):
            group = order[start:start + 16]
            optimizer.zero_grad(set_to_none=True)
            for i in range(0, len(group), args.batch):
                rows = group[i:i + args.batch]
                choices, labels = zip(*(sample(gold[j], wrong[j]) for j in rows))
                batch = np.stack([reviews[j, np.random.permutation(5)] for j in rows])
                scores = model(*data.pack(batch, np.asarray(choices)))
                target = torch.tensor(labels, device="cuda")
                loss = F.cross_entropy(scores, target, reduction="sum")
                (loss / len(group)).backward()
                hits += (scores.argmax(1) == target).sum().item()
                loss_sum += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            count = start + len(group)
            if count in (16, 160) or count % 800 == 0 or count == len(gold):
                memory = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                print("Train", epoch, count, round(loss_sum / count, 4),
                      round(hits / count, 4), memory, flush=True)
        torch.save(model.state_dict(), folder / f"ranker_{epoch}.pt")
        predict(args, model, data, "validation", epoch)


@torch.inference_mode()
def predict(args, model, data, name, epoch):
    folder = args.output_dir
    model.eval()
    reviews = np.load(folder / f"{name}.npy")
    items = np.load(args.baseline / "wide" / f"{name}.npz")["items"][:, :args.limit]
    # 가까운 후보가 한 묶음에 몰리지 않게 순위 구간마다 하나씩 뽑아 비교
    rng = np.random.default_rng(utils.SEED)
    groups = args.limit // GROUP
    result = np.empty(items.shape, dtype=np.float32)
    for start in range(0, len(items), 100):
        end = min(start + 100, len(items))
        rows = np.repeat(np.arange(start, end), groups)
        positions = np.arange(args.limit).reshape(GROUP, groups)
        columns = []
        for _ in range(start, end):
            grid = np.stack([rng.permutation(section) for section in positions])
            columns.extend(rng.permutation(grid).T)
        columns = np.stack(columns)
        for i in range(0, len(rows), args.batch):
            batch = slice(i, i + args.batch)
            q = rows[batch]
            j = columns[batch]
            scores = model(*data.pack(reviews[q], items[q[:, None], j]))
            result[q[:, None], j] = scores.cpu().numpy()
        if end % 500 == 0 or end == len(items):
            print("Scored", name, epoch, end, flush=True)
    np.save(folder / f"{name}_{epoch}_{args.limit}.npy", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prepare", "fit", "test", "validation"], required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--limit", type=int, choices=[25, 50, 100], default=25)
    args = parser.parse_args()
    utils.set_seed()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(args)
        return
    data = Groups(args.output_dir)
    model = Ranker(args.model_dir or MODEL, data.pad).cuda()
    if args.stage == "fit":
        train(args, model, data)
    else:
        checkpoint = args.output_dir / f"ranker_{args.epochs}.pt"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        predict(args, model, data, args.stage, args.epochs)


if __name__ == "__main__":
    main()
