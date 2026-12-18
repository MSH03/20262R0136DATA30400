import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn

import utils


def partitions(n, m):
    # 다섯 개씩 나누면 앞뒤를 바꿔도 같아서 252가지 중 126가지만 비교
    groups = list(combinations(range(n + m), n))
    if n == m:
        groups = [g for g in groups if 0 in g]
    side = np.zeros((len(groups), n + m), bool)
    side[np.arange(len(groups))[:, None], groups] = True
    i, j = np.triu_indices(n + m, 1)
    together = side[:, i] == side[:, j]
    return torch.tensor(i), torch.tensor(j), torch.tensor(together.T, dtype=torch.float32)


def similarities(stats, vectors, pairs):
    i, j, _ = pairs
    # 같은 열 개 리뷰에서 어느 둘이 가까운지 먼저 계산
    a, b = stats[:, i], stats[:, j]
    gap = (a - b).abs()
    smooth = torch.tensor([30, .5, .3, .2, .2])
    scale = stats.std(1, keepdim=True) + smooth
    time = (stats[:, :, 0] - 18000) / 1200
    votes = stats[:, :, 2]
    sim = (vectors @ vectors.transpose(1, 2))[:, i, j]
    z = (sim - sim.mean(1, keepdim=True)) / (sim.std(1, keepdim=True) + .03)
    common = torch.stack([sim, z, sim.mean(1, keepdim=True).expand_as(sim),
                          time[:, i] + time[:, j], votes[:, i] + votes[:, j],
                          torch.minimum(votes[:, i], votes[:, j]),
                          torch.log1p(gap[:, :, 0] / 30)], dim=2)
    return torch.cat([gap / scale, (gap / scale).square(), (gap / smooth).log1p(), common], dim=2)


def make_batch(stats, vectors, pairs, left, right, n, m):
    a, b = stats
    x, y = vectors
    s = torch.cat([a[left, :n], b[right, -m:]], 1)
    v = torch.cat([x[left, :n], y[right, -m:]], 1)
    return similarities(s, v, pairs)


def different_items(groups, repeats=3):
    rng = np.random.default_rng(utils.SEED)
    left, right = [], []
    for group in groups:
        # 같은 카테고리에서 서로 다른 상품을 짝지음
        for _ in range(repeats):
            ids = rng.permutation(group)
            left.extend(ids)
            right.extend(np.roll(ids, 1))
    return np.array(left), np.array(right)


def network():
    return nn.Sequential(nn.Linear(22, 24), nn.SiLU(), nn.Linear(24, 1, bias=False))


def train(stats, vectors, groups, n, m):
    pairs = partitions(n, m)
    i, j = different_items(groups)
    batches = []
    for start in range(0, len(i), 1024):
        p = slice(start, start + 1024)
        batches.append(make_batch((stats, stats), (vectors, vectors), pairs, i[p], j[p], n, m))
    x = torch.cat(batches)
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.006)
    for epoch in range(12):
        loss_sum = 0
        for rows in torch.randperm(len(x)).split(512):
            # 원래대로 나눈 경우가 항상 첫 번째 열
            score = model(x[rows]).squeeze(2) @ pairs[2]
            loss = -score.log_softmax(1)[:, 0].mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(rows)
        if epoch in (0, 5, 11):
            print("Fitted partition", n, m, epoch + 1, round(loss_sum / len(x), 5), flush=True)
    return model


@torch.inference_mode()
def predict(model, stats, vectors, left, right, n, m):
    pairs = partitions(n, m)
    result = []
    for start in range(0, len(left), 2048):
        p = slice(start, start + 2048)
        x = make_batch(stats, vectors, pairs, left[p], right[p], n, m)
        score = model(x).squeeze(2) @ pairs[2]
        # 한 상품의 리뷰를 무작위로 나눴다면 모든 분할이 똑같이 가능하다고 봄
        log_ratio = -score.log_softmax(1)[:, 0] - np.log(score.shape[1])
        rank = (score >= score[:, :1]).sum(1)
        result.append(torch.stack([log_ratio, rank, score.std(1)], 1).numpy())
    return np.concatenate(result)


def simulate(root, folder, stats, vectors, groups):
    import balance_sim
    import mixed_pairs

    fit = [g for g in groups if len(g) < 100]
    held = [g for g in groups if len(g) >= 100]
    sizes = [len(g) for g in held]
    model = train(stats, vectors, fit, 3, 2)
    i, j = mixed_pairs.example_pairs(held)
    extra = predict(model, (stats, stats), (vectors, vectors), i, j, 3, 2)
    print("Checked positive ranks", np.bincount(extra[i == j, 1].astype(int)).tolist(), flush=True)
    data = np.load(root / "calibration/held.npz")
    results = []
    for seen in (20, 35, 90):
        rng = np.random.default_rng(utils.SEED)
        k = seen + 60
        items = np.arange(len(held) * k).reshape(-1, k).repeat(40, axis=0)
        known = items % k < seen
        odds = np.where(np.arange(len(held) * k) % k < seen, 20 / max(seen - 20, .5), .5)
        for trial in range(5):
            (base, link, change), correct = mixed_pairs.sample(
                [data["base"], data["link"], extra[:, 0]], sizes, seen, rng)
            # 이미 리뷰 정보를 쓰므로 새 점수를 약하게 더한 경우도 비교
            for w in (0, .125, .25, .5, 1):
                score = base + known * (link + w * change)
                hits = balance_sim.evaluate(items, odds, score, correct, seen)
                results.append(dict(size=seen, trial=trial, weight=w, hits=hits))
        print("Mixed partitions", seen, flush=True)
    (folder / "mixed.json").write_text(json.dumps(results))


def run(root):
    torch.set_num_threads(3)
    folder = root / "partition"
    folder.mkdir(exist_ok=True)
    groups = json.loads((root / "calibration/groups.json").read_bytes())
    stats = torch.from_numpy(np.load(root / "pairs/stats.npy")).float()
    train_stats, test, val = stats.split([18000, 19858, 2000])
    vectors = torch.from_numpy(np.load(root / "subsets/train.npy")).float()
    simulate(root, folder, train_stats, vectors, groups)
    model = train(train_stats, vectors, groups, 5, 5)
    torch.save(model.state_dict(), folder / "model.pt")
    for name, observed in [("validation", val), ("test", test)]:
        data = np.load(root / "retrieval_100/stream/balance" / f"{name}_input.npz")
        other = torch.from_numpy(np.load(root / f"subsets/{name}.npy")).float()
        pred = predict(model, (observed, train_stats), (other, vectors), data["rows"], data["refs"], 5, 5)
        np.save(folder / f"{name}.npy", pred)
        print("Scored", name, pred.shape, flush=True)


def export(args):
    import joint_fusion

    root = args.output_dir
    source = root / args.source / "calibrated/uniform"
    for split in ("validation", "test"):
        data = np.load(source / f"{split}.npz")
        check = np.load(root / "retrieval_100/stream/balance" / f"{split}_input.npz")
        assert np.array_equal(data["items"], check["items"])
        change = np.load(root / "partition" / f"{split}.npy")[:, 0]
        links = data["links"].copy()
        links[check["known"]] += .125 * change
        args.split = split
        joint_fusion.export(args, source / "partition", data["items"], data["base"], links)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--student-id", default="2022320030")
    parser.add_argument("--source", default="fusion_100")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    utils.set_seed()
    if args.export:
        export(args)
    else:
        run(args.output_dir)
