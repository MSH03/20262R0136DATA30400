import json
from pathlib import Path

import numpy as np

import bge_fusion
import bipartite
import combine
import profile_fusion
import utils
from pair_score import read_pairs


def review_scores(root, split, width, stream=False):
    folder = root / "pairs"
    models = folder / "models_100"
    rows, cols, _, _ = read_pairs(folder, split, 100)
    joint = np.load(models / f"{split}_joint.npy")
    if stream:
        other = np.load(root / "stream" / f"{split}.npy")
        values = 0.5 * joint + 0.5 * other
    else:
        other = np.load(models / f"{split}_metadata.npy")
        values = 0.7 * joint + 0.3 * other
    scores = np.zeros((len(np.load(folder / f"{split}.npy", mmap_mode="r")), width + 100))
    # 100위까지 비교한 점수는 후보를 더 늘려도 그대로 남김
    positions = np.where(cols < 100, cols, cols + width - 100)
    scores[rows, positions] = values
    return scores


def align_reviews(root, baseline, split, items):
    # 두 번째 목록은 재정렬되기 전의 상품 번호에 맞춰 점수를 저장했음
    width = items.shape[1] - 100
    scores = review_scores(root, split, width, stream=True)
    original = np.load(baseline / "cross/candidates.npz")[split]
    links = np.zeros_like(scores)
    position = np.empty(50000, dtype=int)
    indices = np.arange(items.shape[1])
    for i, row in enumerate(items):
        position[row[::-1]] = indices[::-1]
        links[i, :width] = scores[i, :width]
        links[i, position[original[i]]] += scores[i, width:]
    return links


def previous_ranking(root, ids, folder, split, indices):
    path = folder / f"previous_{split}.npy"
    if not path.exists():
        old = bge_fusion.old_ranking(root, ids[split], ids["items"], split)
        np.save(path, np.array([[indices[p] for p in row] for row in old], dtype=np.int32))
    return np.load(path)


def base_scores(root, folder, split, k, retrieval_only):
    test = np.load(root / "wide/test.npz")
    x = combine.scale(test["scores"][:, :k])
    degree = bipartite.product_degrees(test["items"][:, :k], x, 50000)
    data = np.load(root / "wide" / f"{split}.npz")
    items = data["items"][:, :k]
    retrieval = combine.scale(data["scores"][:, :k])
    weights = degree[items]
    if split == "validation":
        weights += bipartite.edge_weights(retrieval)
    if retrieval_only:
        return items, bipartite.rerank(retrieval, weights)
    if split == "validation":
        bge = np.load(root / "bge15" / f"validation_{k}.npy")
    else:
        bge = np.load(folder / "bank" / f"test_{k}.npy")
    return items, bipartite.rerank((retrieval + combine.scale(bge)) / 2, weights)


def fuse(items, scores, old, original, pairs):
    # 두 목록에 같은 상품이 있으면 순위 점수만 더하고, 리뷰 비교 점수는 한 번만 반영
    merged = np.column_stack([items, old])
    ranks = np.full(merged.shape, -np.inf)
    links = np.zeros(merged.shape)
    position = np.empty(50000, dtype=int)
    indices = np.arange(merged.shape[1])
    for i, row in enumerate(merged):
        position[row[::-1]] = indices[::-1]
        first = position[items[i, np.argsort(-scores[i], kind="stable")]]
        second = position[old[i]]
        rrf = np.zeros(len(row))
        rrf[first] += 1 / (2 + np.arange(len(first)))
        rrf[second] += 1 / (2 + np.arange(len(second)))
        keep = rrf > 0
        ranks[i, keep] = np.log(rrf[keep])
        other = position[original[i]]
        links[i, :items.shape[1]] = pairs[i, :items.shape[1]]
        links[i, other] += pairs[i, items.shape[1]:]
    return merged, ranks, links


def profile_score(stats, items):
    actual, expected, precision = stats
    # 같은 질문에서 상품별로 달라지는 항만 남김
    left = actual @ precision
    right = ((expected @ precision) * expected).sum(1) / 2
    values = np.empty(items.shape)
    for start in range(0, len(items), 256):
        batch = slice(start, start + 256)
        products = items[batch]
        values[batch] = np.einsum("ij,ikj->ik", left[batch], expected[products]) - right[products]
    return values


def prepare(args):
    root, folder = args.baseline, args.output_dir
    split, k = args.split, args.limit
    ids = json.loads((root / "wide/ids.json").read_text(encoding="utf-8"))
    indices = {p: i for i, p in enumerate(ids["items"])}
    old = previous_ranking(root, ids, folder, split, indices)
    original = np.load(root / "cross/candidates.npz")[split]
    pairs = review_scores(folder, split, k)
    items, scores = base_scores(root, folder, split, k, args.retrieval_only)
    merged, ranks, links = fuse(items, scores, old, original, pairs)
    gold = np.load(root / "wide/pairs.npy")[:, 0]
    stats = profile_fusion.compatibility(folder / "profile", split, gold, list(range(10)))
    profile = profile_score(stats, merged)
    return ids, merged, ranks, profile, links


def main():
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--limit", type=int, choices=[100, 300], default=100)
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()
    utils.set_seed()
    ids, items, ranks, profile, links = prepare(args)
    name = "retrieval" if args.retrieval_only else "fusion"
    path = args.output_dir / f"{name}_{args.limit}"
    path.mkdir(exist_ok=True)
    np.savez(path / f"{args.split}.npz", items=items, ranks=ranks, profile=profile, links=links)
    for weight in [0, 0.7, 1]:
        folder = path / f"link_{weight}"
        folder.mkdir(exist_ok=True)
        total = ranks + 0.5 * profile + weight * links
        if args.split == "validation":
            prediction = utils.rank_candidates(ids["validation"], items, total, ids["items"], 50)
            utils.save_validation(prediction, folder, k=args.limit, link_weight=weight)
        else:
            prediction = utils.rank_candidates(ids["test"], items, total, ids["items"], 10)
            utils.write_submission(prediction, folder / f"{args.student_id}_final.csv")


if __name__ == "__main__":
    main()
