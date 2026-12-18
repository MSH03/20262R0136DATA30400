import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

import utils
from slate import tokenize


MODEL = "Qwen/Qwen3-1.7B-Base"
REVISION = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
LETTERS = "ABCDEFGH"
N = len(LETTERS)


def prepare(args):
    root = args.output_dir
    tok = AutoTokenizer.from_pretrained(args.model_dir or MODEL, revision=REVISION)
    catalog, labeled, test = utils.load_data(args.data_dir)
    train, validation = utils.training_split(labeled, root / "split.csv")
    positions = {item["item_id"]: i for i, item in enumerate(catalog)}
    np.save(root / "gold.npy", [positions[row["item_id"]] for row in train])
    products = tokenize([utils.product_text(p) for p in catalog], tok, 384)
    np.save(root / "products.npy", products)
    count = np.zeros(len(tok))
    for doc in products:
        count[np.unique(doc)] += 1
    idf = np.log((len(products) + 1) / (count + 1))
    np.save(root / "idf.npy", idf.astype(np.float32))

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    labels = [encode(" " + c) for c in LETTERS + "X"]
    assert all(len(x) == 1 for x in labels)
    prompt = dict(pad=tok.pad_token_id, labels=[x[0] for x in labels],
                  start=encode("Which product do all five customer reviews describe?"),
                  line=encode("\n- "), options=[encode("\n" + c + ". ") for c in LETTERS],
                  end=encode("\nX. None of these products\nAnswer:"))
    (root / "prompt.json").write_text(json.dumps(prompt))
    for name, rows in [("train", train), ("validation", validation), ("test", test)]:
        texts = [r["text"] or "" for row in rows for r in row["reviews"]]
        ids = tokenize(texts, tok, 192)
        np.save(root / f"{name}.npy", ids.reshape(len(rows), 5, -1))
        print("Prepared", name, len(rows), flush=True)


class Questions:
    def __init__(self, root):
        self.prompt = json.loads((root / "prompt.json").read_bytes())
        self.pad = self.prompt["pad"]
        self.products = np.load(root / "products.npy")
        self.idf = np.load(root / "idf.npy")
        self.overlap = np.zeros_like(self.idf)

    def product(self, row):
        tokens = row[row != self.pad]
        if len(tokens) <= 72:
            return tokens
        # 상품명과 리뷰 단서가 가장 많이 겹치는 설명 구간을 같이 넣음
        tail = tokens[40:]
        value = self.overlap[tail] * self.idf[tail]
        sums = np.r_[0, value.cumsum()]
        begin = np.argmax(sums[32:] - sums[:-32])
        return np.r_[tokens[:40], tail[begin:begin + 32]]

    def one(self, reviews, choices):
        p = self.prompt
        ids = p["start"].copy()
        sizes = (reviews != self.pad).sum(1)
        lengths = np.minimum(sizes, 80)
        for j in np.argsort(sizes, kind="stable"):
            lengths[j] += min(sizes[j] - lengths[j], 400 - lengths.sum())
        self.overlap.fill(0)
        for row, size in zip(reviews, lengths):
            ids.extend(p["line"])
            ids.extend(row[:size])
            self.overlap[np.unique(row[:size])] += 1
        ends = []
        for letter, item in zip(p["options"], choices):
            ids.extend(letter)
            ids.extend(self.product(self.products[item]))
            ends.append(len(ids) - 1)
        ids.extend(p["end"])
        return ids, ends + [len(ids) - 1]

    def pack(self, reviews, choices):
        rows, ends = zip(*(self.one(q, items) for q, items in zip(reviews, choices)))
        width = math.ceil(max(map(len, rows)) / 8) * 8
        batch = np.full((len(rows), width), self.pad, dtype=np.int64)
        for i, row in enumerate(rows):
            batch[i, :len(row)] = row
        return torch.from_numpy(batch).cuda(), torch.tensor(ends, device="cuda")


class Adapter(nn.Module):
    def __init__(self, layer, rank=16):
        super().__init__()
        self.layer = layer
        self.down = nn.Linear(layer.in_features, rank, bias=False)
        self.up = nn.Linear(rank, layer.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.layer(x) + 2 * self.up(self.down(x))


class Ranker(nn.Module):
    def __init__(self, encoder, labels):
        super().__init__()
        self.encoder = encoder.requires_grad_(False)
        for block in self.encoder.layers:
            attn = block.self_attn
            attn.q_proj = Adapter(attn.q_proj)
            attn.v_proj = Adapter(attn.v_proj)
        self.head = nn.Linear(encoder.config.hidden_size, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("labels", torch.tensor(labels))

    def forward(self, ids, ends):
        # 오른쪽에 붙인 패딩은 앞에 있는 토큰의 점수에 영향을 주지 않음
        with torch.autocast("cuda", dtype=torch.bfloat16):
            states = self.encoder(input_ids=ids, use_cache=False).last_hidden_state
            hidden = states[torch.arange(len(ids))[:, None], ends]
            # 전체를 읽고 고른 보기와 상품 하나를 읽은 직후의 점수를 따로 계산
            options = self.encoder.get_input_embeddings()(self.labels)
            joint = F.linear(hidden[:, -1], options)
            single = self.head(hidden[:, :-1]).squeeze(-1)
        return joint.float(), single.float()


def sample(gold, wrong):
    # 네 문제 중 하나는 정답을 빼서 전부 틀린 묶음도 구분하게 함
    choices = [int(wrong[random.randrange(j, j + 5)]) for j in range(0, 40, 5)]
    random.shuffle(choices)
    label = N
    if random.random() < 0.75:
        label = random.randrange(N)
        choices[label] = int(gold)
    return choices, label


def fit(args, model, data):
    root = args.output_dir
    gold = np.load(root / "gold.npy")
    reviews = np.load(root / "train.npy")
    wrong = np.load(args.baseline / "wide/negatives.npy")
    assert not (gold[:, None] == wrong[:, :40]).any()
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(params.values(), lr=1e-4, weight_decay=0.01)
    steps = math.ceil(len(gold) / 16)
    scheduler = get_cosine_schedule_with_warmup(optimizer, math.ceil(steps * .06), steps)
    model.train()
    order = np.random.permutation(len(gold))
    loss_sum = hits = 0
    for start in range(0, len(order), 16):
        group = order[start:start + 16]
        optimizer.zero_grad(set_to_none=True)
        for offset in range(0, len(group), args.batch):
            idx = group[offset:offset + args.batch]
            batch = np.stack([reviews[i, np.random.permutation(5)] for i in idx])
            choices, labels = zip(*(sample(gold[i], wrong[i]) for i in idx))
            joint, single = model(*data.pack(batch, choices))
            target = torch.tensor(labels, device="cuda")
            loss = F.cross_entropy(joint, target, reduction="sum")
            loss += 0.5 * F.cross_entropy(F.pad(single, (0, 1)), target, reduction="sum")
            (loss / len(group)).backward()
            loss_sum += loss.item()
            hits += (joint.argmax(1) == target).sum().item()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.)
        optimizer.step()
        scheduler.step()
        n = start + len(group)
        if n in (16, 160) or n % 800 == 0 or n == len(order):
            memory = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            print("Train", n, round(loss_sum / n, 4), round(hits / n, 4), memory, flush=True)
        if n in (6000, 12000, len(order)):
            torch.save({k: v.detach().cpu() for k, v in params.items()}, root / f"step_{n}.pt")


@torch.inference_mode()
def predict(args, model, data):
    root = args.output_dir
    model.eval()
    name = args.stage
    reviews = np.load(root / f"{name}.npy")
    items = np.load(args.baseline / "wide" / f"{name}.npz")["items"][:, :args.limit]
    result = np.empty((*items.shape, 2), dtype=np.float32)
    rng = np.random.default_rng(utils.SEED)
    groups = args.limit // N
    for start in range(0, len(items), 100):
        end = min(start + 100, len(items))
        rows = np.repeat(np.arange(start, end), groups)
        columns = []
        for _ in range(start, end):
            grid = np.stack([rng.permutation(part) for part in np.arange(args.limit).reshape(N, groups)])
            columns.extend(rng.permutation(grid).T)
        columns = np.stack(columns)
        for i in range(0, len(rows), args.batch):
            q, j = rows[i:i + args.batch], columns[i:i + args.batch]
            joint, single = model(*data.pack(reviews[q], items[q[:, None], j]))
            relative = joint[:, :N] - joint[:, N:]
            result[q[:, None], j] = torch.stack([relative, single], -1).cpu().numpy()
        if end % 500 == 0 or end == len(items):
            print("Scored", name, args.step, end, flush=True)
    np.save(root / f"{name}_{args.step}_{args.limit}.npy", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prepare", "fit", "validation", "test"], required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--step", type=int, default=18000)
    parser.add_argument("--limit", type=int, choices=[16, 24, 32, 40, 64], default=32)
    parser.add_argument("--checkpoint", action="store_true")
    args = parser.parse_args()
    utils.set_seed()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(args)
        return
    data = Questions(args.output_dir)
    encoder = AutoModel.from_pretrained(args.model_dir or MODEL, revision=REVISION,
                                        torch_dtype=torch.bfloat16, use_safetensors=True,
                                        attn_implementation="sdpa")
    model = Ranker(encoder, data.prompt["labels"]).cuda()
    if args.stage == "fit":
        if args.checkpoint:
            encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        fit(args, model, data)
    else:
        path = args.output_dir / f"step_{args.step}.pt"
        weights = torch.load(path, map_location="cpu", weights_only=True)
        assert set(weights) == {name for name, p in model.named_parameters() if p.requires_grad}
        model.load_state_dict(weights, strict=False)
        predict(args, model, data)


if __name__ == "__main__":
    main()
