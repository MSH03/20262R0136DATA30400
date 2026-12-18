import argparse
import json
from pathlib import Path

import numpy as np

import assignment
import balance_reviews
import mixed_pairs
import utils


def evaluate(items, odds, scores, correct, seen):
    strength = np.exp(scores - scores.max(1, keepdims=True))
    pressure = np.log(assignment.availability(items, strength, odds))
    prior = np.log(odds / (1 + odds))[items]
    outcomes = []
    for delta in (prior, .9 * (.25 * prior + .75 * pressure), pressure):
        values = scores + delta
        rank = (values > values[np.arange(len(items)), correct, None]).sum(1)
        hit = rank < 10
        known = correct < seen
        outcomes.append([int(hit[known].sum()), int(hit[~known].sum())])
    return outcomes


def run(root):
    path = root / "calibration"
    groups = json.loads((path / "groups.json").read_bytes())
    held = [g for g in groups if len(g) >= 100]
    lengths = [len(g) for g in held]
    stats = np.load(root / "pairs/stats.npy")[:18000].astype(float)
    vectors = np.load(root / "subsets/train.npy").astype(np.float32)
    i, j = mixed_pairs.example_pairs(held)
    pair_stats = (stats[:, :3], stats[:, 3:])
    pair_vectors = (vectors[:, :3], vectors[:, 3:])
    values = balance_reviews.features(pair_stats, pair_vectors, i, j)
    data = np.load(path / "held.npz")
    indices = np.arange(len(i))
    results = []
    for seen in (20, 35, 90):
        rng = np.random.default_rng(utils.SEED)
        size = seen + 60
        items = np.arange(len(held) * size).reshape(-1, size).repeat(40, axis=0)
        known = items % size < seen
        odds = np.where(np.arange(len(held) * size) % size < seen, 20 / max(seen - 20, 0.5), 0.5)
        for trial in range(5):
            (idx,), correct = mixed_pairs.sample([indices], lengths, seen, rng)
            x = values[idx[known]]
            group = np.ones((len(x), 1))
            score = data["base"][idx].astype(float) + known * data["link"][idx]
            weights, hist = balance_reviews.adjust(items, score, odds, known, x, group)
            change = np.zeros_like(score)
            change[known] = np.column_stack([x, group]) @ weights
            # 정답은 보정 전후에 10위 안에 들었는지 셀 때만 사용
            hits = [evaluate(items, odds, score + w * change, correct, seen) for w in (0, .5, 1)]
            results.append(dict(size=seen, trial=trial, weights=weights.tolist(), hits=hits,
                                before=hist[0].tolist(), after=hist[-1].tolist()))
        print("Mixed", seen, len(results), flush=True)
    (root / "balance_sim.json").write_text(json.dumps(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    utils.set_seed()
    run(parser.parse_args().output_dir)
