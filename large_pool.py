import argparse
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import torch

import utils
from profile_features import review_stats
from robust_profile import log_score


def neighborhood(products):
    # 검색어와 관계없이 다른 상품에도 잘 맞는 상품인지 측정
    values = torch.from_numpy(products).float()
    density = []
    means = []
    for start in range(0, len(values), 384):
        x = values[start:start+384]
        scores = x @ values.T
        scores[:, start:start+len(x)].fill_diagonal_(-2)
        best, pos = scores.topk(100)
        summary = torch.stack([best[:, :5].mean(1), best[:, :25].mean(1), best.mean(1)], 1)
        density.append(summary)
        means.append(values[pos[:, :25]].mean(1))
        if start % 9600 == 0:
            print("Computed neighborhoods", start, flush=True)
    return torch.vstack(density).numpy(), torch.vstack(means).numpy()


def cosine(q, p, items):
    out = np.empty(items.shape, dtype=np.float32)
    for start in range(0, len(items), 32):
        k = slice(start, start + 32)
        out[k] = np.einsum("ik,ijk->ij", q[k], p[items[k]])
    return out


def lexical(items, catalog, rows):
    names = [p["title"] + " " + (p["store"] or "") for p in catalog]
    fields = [utils.product_text(p) for p in catalog]
    vec = TfidfVectorizer(analyzer=utils.tokenize, sublinear_tf=True, dtype=np.float32)
    docs = vec.fit_transform(fields)
    title = vec.transform(names)
    reviews = vec.transform([utils.review_text(row["reviews"]) for row in rows])
    product = []
    for matrix in (docs, title):
        parts = []
        for start in range(0, len(items), 96):
            k = slice(start, start + 96)
            scores = (reviews[k] @ matrix.T).toarray()
            parts.append(np.take_along_axis(scores, items[k], axis=1))
        product.append(np.vstack(parts))
    return product


def build(args):
    root = args.output_dir
    folder = root / "large_pool"
    folder.mkdir(exist_ok=True)
    split = args.split
    catalog, train, test = utils.load_data(args.data_dir)
    _, val = utils.training_split(train, folder / "split.csv")
    rows = test if split == "test" else val
    stored = np.load(root / "retrieval_100/stream/balance" / f"{split}_input.npz")
    top = np.load(root / f"large/{split}_4.npz")["top"]
    # 기존 후보 순서를 유지하고 새로 찾은 상품은 오른쪽에 붙임
    items = np.column_stack([stored["items"], top])
    large = []
    for k in [2, 4]:
        path = root / f"large/vectors_{k}"
        docs = np.load(path / "products.npy")
        q = np.load(path / f"{split}.npy")
        large.append(cosine(q, docs, items))
    profiles = np.load(root / "kernel/features.npz")
    predicted = np.load(root / "kernel/pred_3.npy")
    diff = profiles["target"] - predicted[profiles["gold"]]
    quality = log_score(items, review_stats(rows), predicted, diff)
    query = np.load(root / f"subsets/{split}.npy").astype(np.float32)
    query = normalize(query.mean(1))
    gap = cosine(query, np.load(root / "language_gap/gap.npy"), items)
    product = np.load(root / "taxonomy/item_class.npy").astype(np.float32)
    review = np.load(root / f"taxonomy/{split}_class.npy").astype(np.float32)
    match = np.empty(items.shape, dtype=np.float32)
    for first in range(0, len(items), 48):
        chosen = slice(first, first + 48)
        match[chosen] = np.minimum(product[items[chosen]], review[chosen, None]).sum(2)
    print("Computed extended scores", items.shape, flush=True)
    file = folder / "neighborhood.npz"
    if not file.exists():
        density, means = neighborhood(docs)
        np.savez(file, density=density, means=means)
    density, means = np.load(file).values()
    distant = cosine(q, means, items)
    centered = cosine(normalize(q - q.mean(0)), normalize(docs - docs.mean(0)), items)
    raw, short = lexical(items, catalog, rows)
    x = np.stack([*large, quality, gap, match, *density[items].transpose(2, 0, 1),
                  distant, centered, raw, short], 2).astype(np.float32)
    np.savez(folder / f"{split}.npz", items=items, scores=x)
    print("Scored expanded pool", split, x.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    utils.set_seed()
    build(args)
