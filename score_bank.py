from pathlib import Path

import numpy as np

import coupled
import utils


def collect(root, baseline, split):
    import joint_fusion
    import large_fusion
    from refine import attribute_score

    source = root / "fusion_100"
    balance = root / "retrieval_100/stream/balance"
    data = np.load(source / f"{split}.npz")
    ref = np.load(balance / f"{split}_input.npz")
    items = data["items"]
    assert np.array_equal(items, ref["items"])

    # BGE는 첫 목록의 100개만 읽었으므로 나머지는 따로 구분
    if split == "test":
        bge = np.load(root / "bank/test_100.npy")
    else:
        bge = np.load(baseline / "bge15/validation_100.npy")

    taxonomy = root / "taxonomy"
    category = taxonomy / f"{split}.npz"
    if category.exists():
        overlap = np.load(category)["score"][:, :, 2]
    else:
        overlap = np.load(taxonomy / f"{split}_score.npy")

    support = np.load(source / "stream" / f"{split}.npz")["links"]
    change = np.load(balance / f"{split}_change.npy")
    correction = np.zeros_like(support)
    correction[ref["known"]] = np.load(root / "rank_balance" / f"{split}.npy")
    return dict(
        items=items, ranks=data["ranks"], bge=bge,
        profile=np.load(source / "store" / f"{split}_profile.npy"),
        joint=joint_fusion.joint_scores(root, split, items),
        attributes=attribute_score(root, split, 100),
        ratio=np.load(root / "ratio" / f"{split}.npy")[:, :, 1],
        language=np.load(root / "language_gap" / f"{split}.npy"),
        category=overlap,
        small=large_fusion.small_scores(root, split, items),
        large=large_fusion.large_scores(root, split),
        support=support, change=change, correction=correction,
    )


def combine(scores):
    ranks = scores["ranks"]
    bge = scores["bge"]
    gap = .7 * (bge - bge.max(1, keepdims=True))
    margin = np.empty_like(ranks)
    margin[:, :100] = gap
    margin[:, 100:] = gap.min(1, keepdims=True)

    # 두 목록에 겹치는 상품은 먼저 나온 위치에만 순위 점수가 있음
    valid = np.isfinite(ranks)
    text = .75 * ranks + .25 * 32 * scores["joint"] + .35 * scores["profile"]
    text[valid] += .2 * (margin[valid] - ranks[valid])
    text += .2 * scores["attributes"]
    text += .25 * scores["ratio"] / 1.4
    text += 3 * scores["language"] / 1.4
    text += .4 * np.log(.03 + scores["category"]) / 1.4

    # 큰 E5를 더할 때 이미 들어간 작은 E5의 영향은 줄임
    dense = .6 * scores["large"] - .15 * scores["small"]
    retrieval = .85 * text + dense / 1.4
    support = scores["support"] + .5 * scores["change"] + scores["correction"]
    return 1.4 * (.85 * retrieval) + .85 * support


def rank_items(items, scores, odds):
    prior = odds / (1 + odds)
    competition = coupled.compete(items, scores, odds)
    return coupled.adjusted_scores(items, scores, prior, competition, .75, .9)


def main():
    parser = utils.make_parser()
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--experiment", type=Path)
    args = parser.parse_args()
    utils.set_seed()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    catalog, labeled, test = utils.load_data(args.data_dir)
    train, validation = utils.training_split(labeled, output / "split.csv")
    ids = [item["item_id"] for item in catalog]
    positions = {item: i for i, item in enumerate(ids)}

    for split, rows in [("validation", validation), ("test", test)]:
        path = args.scores / f"{split}.npz"
        if args.experiment:
            args.scores.mkdir(exist_ok=True, parents=True)
            scores = collect(args.experiment, args.baseline, split)
            with path.open("xb") as file:
                np.savez_compressed(file, **scores)
        scores = np.load(path)
        items = scores["items"]
        values = combine(scores)
        odds = coupled.item_odds(train, positions, len(rows) / len(test))
        total = rank_items(items, values, odds)
        predictions = utils.rank_candidates(rows, items, total, ids, 50 if split == "validation" else 10)
        if split == "validation":
            utils.save_validation(predictions, output, method="soft")
        else:
            utils.write_submission(predictions, output / f"{args.student_id}_final.csv")


if __name__ == "__main__":
    main()
