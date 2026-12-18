import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import score_bank
import utils


def title_words(product):
    words = utils.tokenize(product["title"] or "")
    return {word for word in words if len(word) >= 3 and word not in ENGLISH_STOP_WORDS}


def compare_titles(row, correct, rival):
    gold = title_words(correct)
    other = title_words(rival)
    # 원문을 출력하지 않고 각 종류의 단어와 겹치는 리뷰 수만 셈
    tokens = [set(utils.tokenize(r["text"] or "")) for r in row["reviews"]]
    groups = [gold & other, gold - other, other - gold]
    counts = [sum(bool(review & group) for review in tokens) for group in groups]
    print(row["query_id"], "title overlap", len(gold & other), "review counts", counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("earlier", type=Path)
    args = parser.parse_args()
    utils.set_seed()
    catalog, rows, test = utils.load_data(args.data)
    index = {p["item_id"]: i for i, p in enumerate(catalog)}
    with args.earlier.open(encoding="utf-8") as f:
        old = list(csv.DictReader(f))
    held = {r["query_id"] for r in old}
    train = [r for r in rows if r["query_id"] not in held]
    val = [r for r in rows if r["query_id"] in held]
    assert [r["query_id"] for r in old] == [r["query_id"] for r in val]
    gold = np.array([index[r["item_id"]] for r in val])
    with np.load(args.features) as file:
        scores = dict(file)
    items = scores["items"]
    odds = score_bank.coupled.item_odds(train, index, len(val) / len(test))

    def ranks(values):
        order = np.argsort(-values, axis=1, kind="stable")
        ranked = np.take_along_axis(items, order, axis=1)
        correct = ranked == gold[:, None]
        return np.where(correct.any(axis=1), correct.argmax(axis=1) + 1, 999)

    for pool in [items[:, :100], items[:, 100:], items]:
        print("coverage", (pool == gold[:, None]).any(axis=1).sum())

    values = score_bank.combine(scores)
    adjusted_scores = score_bank.rank_items(items, values, odds)
    final = ranks(adjusted_scores)
    hit = final <= 10
    cases = ["TR09404", "TR19842"]
    positions = {r["query_id"]: i for i, r in enumerate(val)}
    picked = [positions[q] for q in cases]
    print("full", hit.sum(), (final <= 50).sum(), final[picked])

    # 두 상품의 최종 순위 보정 전 점수 차이를 항별로 나눔
    for i, rival in zip(picked, ["I38723", "I44013"]):
        j = np.flatnonzero(items[i] == gold[i])[0]
        k = np.flatnonzero(items[i] == index[rival])[0]
        gap = values[i, j] - values[i, k]
        print("case", val[i]["query_id"], "gap", round(gap, 3))
        print("rival rank", 1 + (adjusted_scores[i] > adjusted_scores[i,k]).sum(), "adjusted gap", round(adjusted_scores[i,j] - adjusted_scores[i,k], 3), "unadjusted rank", 1 + (values[i] > values[i,j]).sum())
        parts = {"H": ["support", "change", "correction"], "L": ["large"],
                 "P": ["profile"], "J": ["joint", "small"], "M": ["bge"],
                 "A": ["attributes"], "U": ["ratio"], "G": ["language"],
                 "c": ["category"]}
        for part, keys in parts.items():
            masked = scores.copy()
            for key in keys:
                masked[key] = np.zeros_like(scores[key])
            z = score_bank.combine(masked)
            print(part, round(gap - (z[i, j] - z[i, k]), 3))
        print("R", round(1.0115 * .55 * (scores["ranks"][i,j] - scores["ranks"][i,k]), 3))

    def compare(name, rank):
        other = rank <= 10
        print(name, other.sum(), (hit & ~other).sum(), (other & ~hit).sum(), rank[picked])

    # 앞에서 구한 후보와 순위는 그대로 두고 결합식에서 한 항씩 제외
    groups = {"H": ["support", "change", "correction"], "L": ["large"],
              "P": ["profile"], "Joint": ["joint", "small"], "M": ["bge"],
              "A": ["attributes"], "category": ["category"]}
    for name, keys in groups.items():
        variant = scores.copy()
        for key in keys:
            variant[key] = np.zeros_like(scores[key])
        values_without = score_bank.combine(variant)
        adjusted = score_bank.rank_items(items, values_without, odds)
        compare(name, ranks(adjusted))
    compare("Z", ranks(values))

    baseline = np.array([int(r["rank_in_top50"] or 999) for r in old])
    compare("earlier", baseline)
    with args.earlier.with_name("top100_after_rrf1.csv").open(encoding="utf-8") as file:
        matched = list(csv.DictReader(file))
    assert [r["query_id"] for r in matched] == [r["query_id"] for r in old]
    rank100 = np.array([int(r["rank_in_top50"] or 999) for r in matched])
    compare("depth100", rank100)
    for split in ["validation", "test"]:
        with np.load(args.features.with_name(split + ".npz")) as bank:
            valid = np.isfinite(bank["ranks"])
            linked = (bank["support"] != 0) & valid
            print(split, "linked share", (linked.sum(1) / valid.sum(1)).mean())
            print("max small residual", np.max(abs(bank["small"][valid] - 32 * bank["joint"][valid])))
    delta = hit.astype(float) - (rank100 <= 10)
    rng = np.random.default_rng(utils.SEED)
    samples = rng.choice(delta, size=(10000, len(delta)))
    print("paired interval", np.percentile(samples.mean(axis=1), [2.5, 97.5]))
    for i, rival in zip(picked, ["I38723", "I44013"]):
        compare_titles(val[i], catalog[gold[i]], catalog[index[rival]])


if __name__ == "__main__":
    main()
