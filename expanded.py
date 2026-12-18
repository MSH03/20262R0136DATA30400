import argparse
from pathlib import Path

import numpy as np
from sklearn.preprocessing import normalize

from large_pool import cosine
from profile_features import review_stats
from robust_profile import log_score
import utils


def retrieve(root, split, density):
    # 두 모델에서 동시에 비슷하고, 아무 질문에나 자주 걸리지는 않는 상품을 찾음
    left = root / "large/vectors_4"
    right = root / "decoder_dense/vectors_2"
    docs = np.column_stack([np.load(path / "products.npy") for path in (left, right)])
    query = np.column_stack([np.load(path / f"{split}.npy") for path in (left, right)])
    rows = []
    for start in range(0, len(query), 128):
        score = query[start:start + 128] @ docs.T - .28 * density
        pos = np.argpartition(-score, 219, axis=1)[:, :220]
        top = np.take_along_axis(score, pos, axis=1)
        rows.append(np.take_along_axis(pos, np.argsort(-top, axis=1), axis=1))
    return np.vstack(rows)


def difference(root, items, split, questions):
    info = np.load(root / "kernel/features.npz")
    predicted = np.load(root / "kernel/pred_3.npy")
    residual = info["target"] - predicted[info["gold"]]
    profile = log_score(items, review_stats(questions), predicted, residual)
    review = np.load(root / f"subsets/{split}.npy").astype(np.float32)
    gap = cosine(normalize(review.mean(1)), np.load(root / "language_gap/gap.npy"), items)
    product = np.load(root / "taxonomy/item_class.npy").astype(np.float32)
    group = np.load(root / f"taxonomy/{split}_class.npy").astype(np.float32)
    overlap = np.empty(items.shape, np.float32)
    for i in range(0, len(items), 24):
        part = slice(i, i + 24)
        overlap[part] = np.minimum(product[items[part]], group[part, None]).sum(2)
    return profile, gap, overlap


def shortlist(items, first, extra, keep=24, count=75):
    # 기존 상위권은 남기고 나머지 자리에는 새로 찾은 후보도 넣음
    order = np.argsort(-first, axis=1, kind="stable")
    center = np.take_along_axis(first, order[:, [35]], axis=1)
    values = extra.copy()
    values[:, :first.shape[1]] += .35 * np.clip(first - center, -15, 15)
    for row, score in zip(items, values):
        _, index = np.unique(row, return_index=True)
        give = score[index]
        score[:] = -np.inf
        score[index] = give
    values[np.arange(len(items))[:, None], order[:, :keep]] = 1e4 - np.arange(keep)
    return np.argsort(-values, axis=1, kind="stable")[:, :count]


def base_scores(args, split):
    import coupled
    import score_bank

    catalog, labeled, test = utils.load_data(args.data_dir)
    train, validation = utils.training_split(labeled, args.output_dir / "split.csv")
    positions = {row["item_id"]: i for i, row in enumerate(catalog)}
    rows = validation if split == "validation" else test
    odds = coupled.item_odds(train, positions, len(rows) / len(test))
    bank = np.load(args.scores / f"{split}.npz")
    items = bank["items"]
    scores = score_bank.rank_items(items, score_bank.combine(bank), odds)
    np.savez_compressed(args.output_dir / f"{split}_base.npz", items=items, scores=scores)


def extend(args, split):
    root = args.output_dir
    folder = root / "expanded"
    folder.mkdir(exist_ok=True)
    _, labeled, test = utils.load_data(args.data_dir)
    _, validation = utils.training_split(labeled, folder / "split.csv")
    questions = validation if split == "validation" else test
    first = np.load(args.scores / f"{split}_base.npz")
    density = np.load(root / "large_pool/neighborhood.npz")["density"][:, 1].astype(np.float32)
    fresh = retrieve(root, split, density)
    items = np.column_stack([first["items"], fresh]).astype(np.int32)
    print("Computed expanded candidates", split, items.shape, flush=True)
    similarity = []
    for path in [root / "large/vectors_4", root / "decoder_dense/vectors_2"]:
        docs = np.load(path / "products.npy")
        query = np.load(path / f"{split}.npy")
        similarity.append(cosine(query, docs, items))
    dense, decoder = similarity
    profile, gap, overlap = difference(root, items, split, questions)
    match = 24 * (dense + decoder - .28 * density[items])
    extra = match + .4 * profile + .5 * np.log(.03 + overlap) + 2 * gap
    order = shortlist(items, first["scores"], extra)
    top = np.take_along_axis(items, order, axis=1)
    assert (np.diff(np.sort(top, axis=1), axis=1) > 0).all()
    np.save(folder / f"{split}_items.npy", top)
    np.savez_compressed(folder / f"{split}.npz", items=items, order=order, extra=extra.astype(np.float32),
                        dense=dense, decoder=decoder, profile=profile.astype(np.float32),
                        gap=gap, overlap=overlap)
    print("Finished expanded candidates", split, top.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=["base", "extend"], required=True)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    args = parser.parse_args()
    utils.set_seed()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    if args.stage == "base":
        base_scores(args, args.split)
    else:
        extend(args, args.split)
