import json
from pathlib import Path

import numpy as np

import coupled
import utils


def joint_scores(root, split, items):
    # 두 번 학습한 결과를 한쪽으로 치우치지 않게 같은 비율로 사용
    score = np.zeros(items.shape, dtype=np.float32)
    for epoch in [1, 2]:
        folder = root / "joint" / f"vectors_{epoch}"
        products = np.load(folder / "products.npy")
        queries = np.load(folder / f"{split}.npy")
        for start in range(0, len(items), 96):
            part = slice(start, start + 96)
            docs = products[items[part]]
            score[part] += np.einsum("ij,ikj->ik", queries[part], docs) / 2
    return score - score.max(1, keepdims=True)


def combine(root, source, name):
    data = np.load(source / f"{name}.npz")
    items, ranks, links = data["items"], data["ranks"], data["links"]
    profile = np.load(source / "store" / f"{name}_profile.npy")
    joint = joint_scores(root, name, items)
    # 코사인 유사도는 차이가 작아서 순위 점수와 비슷한 범위로 맞춤
    retrieval = 0.75 * ranks + 0.25 * 32 * joint
    return items, retrieval + 0.35 * profile, links


def add_margin(args, source, items, base):
    # 순위로만 합치면 1위와 2위가 큰 차이로 갈린 경우도 비슷한 점수를 받음
    k = items.shape[1] - 100
    if args.split == "validation":
        logits = np.load(args.baseline / "bge15" / f"validation_{k}.npy")
    else:
        logits = np.load(args.output_dir / "bank" / f"test_{k}.npy")
    gap = 0.7 * (logits - logits.max(1, keepdims=True))
    # BGE가 읽지 않은 후보에는 읽은 상품 중 가장 낮은 점수를 줌
    margin = np.empty_like(base)
    margin[:, :k] = gap
    margin[:, k:] = gap.min(1, keepdims=True)
    ranks = np.load(source / f"{args.split}.npz")["ranks"]
    keep = np.isfinite(ranks)
    base[keep] += 0.2 * (margin[keep] - ranks[keep])


def export(args, folder, items, base, links):
    name = args.split
    ids = json.loads((args.baseline / "wide/ids.json").read_bytes())
    folder.mkdir(exist_ok=True)
    np.savez(folder / f"{name}.npz", items=items, base=base, links=links)
    labeled = json.loads((args.data_dir / "train_gold.json").read_bytes())
    # 여러 결과를 한 번에 저장해도 같은 상품으로 나눔
    utils.set_seed()
    train, validation = utils.training_split(labeled, folder / "split.csv")
    assert [row["query_id"] for row in validation] == [row["query_id"] for row in ids["validation"]]
    indices = {item: i for i, item in enumerate(ids["items"])}
    odds = coupled.item_odds(train, indices, len(ids[name]) / len(ids["test"]))
    prior = odds / (1 + odds)
    values = 1.4 * base + links
    competition = coupled.compete(items, values, odds)
    options = {
        "independent": base + links,
        "prior": values + np.log(prior[items]),
        "soft": coupled.adjusted_scores(items, values, prior, competition, 0.75, 0.9),
        "full": values + competition,
    }
    for tag, score in options.items():
        output = folder / tag
        output.mkdir(exist_ok=True)
        if name == "validation":
            pred = utils.rank_candidates(ids[name], items, score, ids["items"], 50)
            utils.save_validation(pred, output, source=args.source, method=tag)
        else:
            pred = utils.rank_candidates(ids[name], items, score, ids["items"], 10)
            utils.write_submission(pred, output / f"{args.student_id}_final.csv")


def main():
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--source", default="fusion_100")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--margin", action="store_true")
    args = parser.parse_args()
    utils.set_seed()
    root = args.output_dir
    source = root / args.source
    if args.margin:
        data = np.load(source / "stream" / f"{args.split}.npz")
        items, base, links = data["items"], data["base"], data["links"]
        add_margin(args, source, items, base)
        folder = source / "margin"
    elif args.stream:
        import pair_fusion

        data = np.load(source / "joint" / f"{args.split}.npz")
        items, base = data["items"], data["base"]
        links = pair_fusion.align_reviews(root, args.baseline, args.split, items)
        folder = source / "stream"
    else:
        items, base, links = combine(root, source, args.split)
        folder = source / "joint"
    export(args, folder, items, base, links)


if __name__ == "__main__":
    main()
