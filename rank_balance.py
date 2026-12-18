import argparse
import json
from pathlib import Path

import numpy as np

import balance_reviews
import utils


def indicators(pairs, n):
    # 같은 상품에서 무작위로 뽑았다면 원래 분할의 순위도 고르게 나옴
    rank, spread = pairs[:, 1], pairs[:, 2]
    p = (rank - .5) / n
    grid = (np.arange(n) + .5) / n
    x = np.column_stack([p - .5, (1 - p)**5 - np.mean((1 - grid)**5),
                         np.log(p) - np.log(grid).mean()])
    # 분할 점수가 전부 비슷하면 순위의 의미도 작아짐
    separation = np.tanh(spread / 4)
    return np.column_stack([x, x * separation[:, None]])


def simulate(root, folder):
    import torch

    import balance_sim
    import mixed_pairs
    import partition_score

    torch.set_num_threads(3)
    groups = json.loads((root / "calibration/groups.json").read_bytes())
    train = [g for g in groups if len(g) < 100]
    held = [g for g in groups if len(g) >= 100]
    sizes = [len(g) for g in held]
    stats = torch.from_numpy(np.load(root / "pairs/stats.npy")[:18000]).float()
    vectors = torch.from_numpy(np.load(root / "subsets/train.npy")).float()
    model = partition_score.train(stats, vectors, train, 3, 2)
    i, j = mixed_pairs.example_pairs(held)
    pairs = partition_score.predict(model, (stats, stats), (vectors, vectors), i, j, 3, 2)
    data = np.load(root / "calibration/held.npz")
    base, links = data["base"], data["link"]
    results = []
    for seen in [20, 35, 90]:
        k = seen + 60
        items = np.arange(len(held) * k).reshape(-1, k).repeat(40, axis=0)
        known = items % k < seen
        odds = np.where(np.arange(len(held) * k) % k < seen, 20 / max(seen - 20, .5), .5)
        rng = np.random.default_rng(utils.SEED)
        for trial in range(5):
            (idx,), correct = mixed_pairs.sample([np.arange(len(i))], sizes, seen, rng)
            features = pairs[idx[known]]
            x = indicators(features, 10)
            group = np.ones((len(x), 1))
            s = base[idx] + known * links[idx]
            weights, history = balance_reviews.adjust(items, s, odds, known, x, group)
            change = np.zeros_like(s)
            change[known] = np.column_stack([x, group]) @ weights
            compare = np.zeros_like(s)
            compare[known] = .125 * features[:, 0]
            options = [s, s + compare, s + .5 * change, s + change, s + .5 * (compare + change)]
            hits = [balance_sim.evaluate(items, odds, score, correct, seen) for score in options]
            results.append(dict(seen=seen, trial=trial, hits=hits, weights=weights.tolist(),
                                before=history[0].tolist(), after=history[-1].tolist()))
        print("Mixed ranks", seen, flush=True)
    (folder / "mixed.json").write_text(json.dumps(results))


def run(root, folder):
    over = root / "retrieval_100/stream/balance"
    for split in ["test", "validation"]:
        data = np.load(over / f"{split}_input.npz")
        pairs = np.load(root / f"partition/{split}.npy")
        x = indicators(pairs, 126)
        group = data["sizes"][:, None] == np.array([20, 35, 190])
        if split == "test":
            s = data["scores"] + .5 * np.load(over / "test_change.npy")
            weights, history = balance_reviews.adjust(data["items"], s, data["odds"], data["known"], x, group)
            np.savez(folder / "fit.npz", weights=weights, history=history)
        change = np.column_stack([x, group]) @ weights
        np.save(folder / f"{split}.npy", change.astype(np.float32))
        print("Scored ranks", split, len(change), flush=True)


def export(args, folder):
    import joint_fusion

    root = args.output_dir
    source = root / args.source
    for split in ("validation", "test"):
        path = source / f"{split}.npz"
        if not path.is_file():
            continue
        data = np.load(path)
        reference = np.load(root / f"retrieval_100/stream/balance/{split}_input.npz")
        assert np.array_equal(data["items"], reference["items"])
        change = np.load(folder / f"{split}.npy")
        args.split = split
        for name, fraction in [("half_ranks", .5), ("rank_balance", 1)]:
            links = data["links"].copy()
            links[reference["known"]] += fraction * change
            joint_fusion.export(args, source / name, data["items"], data["base"], links)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--source", default="fusion_100/calibrated/uniform")
    parser.add_argument("--student-id", default="2022320030")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    utils.set_seed()
    folder = args.output_dir / "rank_balance"
    folder.mkdir(exist_ok=True)
    if args.export:
        export(args, folder)
    else:
        simulate(args.output_dir, folder)
        run(args.output_dir, folder)
