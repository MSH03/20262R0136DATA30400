import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn

import balance_reviews
import partition_score
import rank_balance
import utils


def inputs(args, folder):
    _, train, test = utils.load_data(args.data_dir)
    train, valid = utils.training_split(train, folder / "split.csv")
    rows = train + test + valid
    texts = [r["text"] or "" for row in rows for r in row["reviews"]]
    index = TfidfVectorizer(analyzer=utils.tokenize, dtype=np.float32, min_df=3,
                            max_df=.04, binary=True, norm=None)
    words = index.fit_transform(texts)
    lengths = np.sqrt(np.asarray(words.power(2).sum(1)).ravel()).clip(min=1.)
    root = args.output_dir
    raw = np.load(root / "pairs/stats.npy").astype(np.float32)
    vec = [np.load(root / "subsets" / f"{s}.npy") for s in ("train", "test", "validation")]
    print("Prepared graph", words.shape, raw.shape, flush=True)
    return torch.from_numpy(raw), torch.from_numpy(np.vstack(vec)).float(), words, lengths


def overlap(words, lengths, a, b):
    shape = a.shape
    u, v = a.ravel(), b.ravel()
    common = words[u].multiply(words[v]).tocsr()
    total = np.asarray(common.sum(1)).ravel()
    top = common.max(1).toarray().ravel()
    similarity = total / (lengths[u] * lengths[v])
    parts = [similarity * 10, np.sqrt(top) / 5, np.log1p(np.diff(common.indptr))]
    return torch.tensor(np.column_stack(parts).reshape(*shape, 3), dtype=torch.float32)


def features(data, pairs, left, right, n, m):
    stats, vectors, words, lengths = data
    a, b = stats[left, :n], stats[right, -m:]
    values = torch.cat([a, b], 1)
    x = torch.cat([vectors[left, :n], vectors[right, -m:]], 1)
    raw = partition_score.similarities(values, x, pairs)
    i, j, _ = pairs
    loc = np.column_stack([left[:, None] * 5 + np.arange(n), right[:, None] * 5 + np.arange(5-m, 5)])
    lexical = overlap(words, lengths, loc[:, i], loc[:, j])
    # 원래 어느 쪽에 있었는지 모르는 상태에서 리뷰 두 개의 관계만 비교
    mean = torch.tensor([18000, 4, 1, .85, 5.6])
    scale = torch.tensor([1100, 1.5, 1, .4, .85])
    z = (values - mean) / scale
    joint = z[:, i] * z[:, j]
    length = z[:, i] + z[:, j]
    close = torch.log1p((values[:, i, 0] - values[:, j, 0]).abs())
    return torch.cat([raw, lexical, joint, length, close.unsqueeze(2)], 2)


class Graph(nn.Module):
    def __init__(self, pairs, width):
        super().__init__()
        i, j, same = pairs
        incidence = torch.zeros(len(i), int(j.max()) + 1)
        incidence[torch.arange(len(i)), i] = 1
        incidence[torch.arange(len(i)), j] = 1
        self.register_buffer("edges", incidence)
        self.register_buffer("scheme", same)
        self.pair = nn.Sequential(nn.Linear(width, 40), nn.SiLU(), nn.Linear(40, 20))
        self.node = nn.Sequential(nn.Linear(20, 16), nn.SiLU(), nn.Linear(16, 8))
        self.compare = nn.Sequential(nn.Linear(36, 32), nn.SiLU(), nn.Linear(32, 8))
        self.group = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1, bias=False))

    def forward(self, x):
        # 각 리뷰가 나머지 리뷰와 얼마나 비슷한지 양쪽에 대칭으로 반영
        pair = self.pair(x)
        node = self.node((self.edges.T @ pair) / (self.edges.shape[1]-1))
        mean = self.edges @ node / 2
        var = self.edges @ node.square() / 2 - mean.square()
        local = self.compare(torch.cat([pair, mean, var], 2))
        within = self.scheme.T @ local
        contrast = within - within.mean(1, keepdim=True)
        return contrast[:, :, 0] + self.group(contrast).squeeze(2)


def batch(data, pairs, i, j, n, m):
    parts = []
    for start in range(0, len(i), 768):
        p = slice(start, start + 768)
        parts.append(features(data, pairs, i[p], j[p], n, m))
    return torch.cat(parts)


def fit(data, groups, n, m, repeats=4):
    pairs = partition_score.partitions(n, m)
    i, j = partition_score.different_items(groups, repeats)
    x = batch(data, pairs, i, j, n, m)
    model = Graph(pairs, x.shape[2])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 9)
    for epoch in range(9):
        total = 0.
        for idx in torch.randperm(len(x)).split(256):
            output = model(x[idx])
            loss = -output.log_softmax(1)[:, 0].mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            total += loss.item() * len(idx)
        scheduler.step()
        if epoch in [0, 4, 8]:
            print("Fitted graph", n, m, len(i), epoch+1, round(total / len(i), 4), flush=True)
    return model


@torch.inference_mode()
def predict(model, data, i, j, n, m):
    pairs = partition_score.partitions(n, m)
    results = []
    for start in range(0, len(i), 768):
        p = slice(start, start + 768)
        x = features(data, pairs, i[p], j[p], n, m)
        score = model(x)
        log_ratio = -score.log_softmax(1)[:, 0] - np.log(score.shape[1])
        rank = (score >= score[:, :1]).sum(1)
        results.append(torch.stack([log_ratio, rank, score.std(1)], 1).numpy())
        if start % 153600 == 0:
            print("Scored graph", n, m, start, len(i), flush=True)
    return np.vstack(results)

def run(args):
    root = args.output_dir
    dest = root / "review_graph"
    dest.mkdir(exist_ok=True)
    groups = json.loads((root / "calibration/groups.json").read_bytes())
    data = inputs(args, dest)
    seen = [g for g in groups if len(g) < 100]
    held = [g for g in groups if len(g) >= 100]
    i, j = partition_score.different_items(held, repeats=2)
    # 따로 둔 50개 분류의 서로 다른 상품 쌍에서 실제 분할을 얼마나 잘 찾는지 확인
    stats, vec = data[0][:18000], data[1][:18000]
    old = partition_score.train(stats, vec, seen, 5, 5)
    control = partition_score.predict(old, (stats, stats), (vec, vec), i, j, 5, 5)
    model = fit(data, seen, 5, 5)
    fresh = predict(model, data, i, j, 5, 5)
    np.savez(dest / "checks.npz", old=control, new=fresh)
    for value in [control, fresh]:
        print("Checked loss", round(float(value[:, 0].mean() + np.log(126)), 4),
              round(float((value[:, 1] == 1).mean()), 4), flush=True)
    model = fit(data, groups, 5, 5)
    torch.save(model.state_dict(), dest / "model.pt")
    for name, start in [("validation", 37858), ("test", 18000)]:
        folder = root / "retrieval_100/stream/balance"
        info = np.load(folder / f"{name}_input.npz")
        result = predict(model, data, start + info["rows"], info["refs"], 5, 5)
        np.save(dest / f"{name}.npy", result)


def calibrate(root):
    folder = root / "review_graph"
    source = root / "retrieval_100/stream/balance"
    for name in ["test", "validation"]:
        data = np.load(source / f"{name}_input.npz")
        old = np.load(root / f"partition/{name}.npy")
        new = np.load(folder / f"{name}.npy")
        x = rank_balance.indicators(new, 126)
        group = data["sizes"][:, None] == np.array([20, 35, 190])
        if name == "test":
            s = data["scores"] + .5 * np.load(source / "test_change.npy")
            weights, history = balance_reviews.adjust(data["items"], s, data["odds"], data["known"], x, group)
            np.savez(folder / "fit.npz", weights=weights, history=history)
        correction = np.column_stack([x, group]) @ weights
        delta = np.column_stack([correction, new[:, 0] - old[:, 0]])
        np.save(folder / f"{name}_change.npy", delta.astype(np.float32))
        print("Computed graph correction", name, len(delta), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    utils.set_seed()
    run(args)
    calibrate(args.output_dir)
