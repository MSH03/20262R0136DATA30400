import json
from collections import Counter
from pathlib import Path

import numpy as np

import assignment
import utils


def item_odds(train, indices, fraction):
    # 학습 상품 수가 적은 카테고리일수록 같은 상품의 새 리뷰가 나올 가능성을 높게 둠
    count = Counter(row["category_path"] for row in train)
    probability = np.full(len(indices), 1 / 3)
    for row in train:
        n = count[row["category_path"]]
        size = 20 if n < 26 else 35 if n < 50 else 190
        probability[indices[row["item_id"]]] = min(0.96, 20 / size)
    # 질문을 일부만 볼 때는 이 안에 해당 상품이 한 번 나올 확률도 작아짐
    probability *= fraction
    return probability / (1 - probability)


def compete(items, scores, odds):
    # 비슷한 질문이 같은 상품을 고르는 경우에도 점수만 조절하고 후보로 남겨 둠
    strength = np.exp(scores - scores.max(1, keepdims=True))
    return np.log(assignment.availability(items, strength, odds))


def adjusted_scores(items, values, prior, competition, share, scale):
    return values + scale * ((1 - share) * np.log(prior[items]) + share * competition)


def main():
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--source", default="fusion_100")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    utils.set_seed()
    root = args.output_dir / args.source
    folder = root / "coupled_scaled"
    folder.mkdir(exist_ok=True)
    ids = json.loads((args.baseline / "wide/ids.json").read_bytes())
    indices = {item: i for i, item in enumerate(ids["items"])}
    labeled = json.loads((args.data_dir / "train_gold.json").read_bytes())
    train, _ = utils.training_split(labeled, folder / "split.csv")
    name = args.split
    fraction = len(ids[name]) / len(ids["test"])
    odds = item_odds(train, indices, fraction)
    prior = odds / (1 + odds)
    data = np.load(root / f"{name}.npz")
    items, ranks, profile, links = (data[k] for k in ["items", "ranks", "profile", "links"])
    scores = 1.5 * (ranks + 0.4 * profile) + links
    competing = compete(items, scores, odds)
    np.save(folder / f"{name}_competition.npy", competing)
    for tag, share, scale in [("base", 0, 0), ("prior", 0, 1),
                              ("soft", 0.75, 0.9), ("full", 1, 1)]:
        output = folder / tag
        output.mkdir(exist_ok=True)
        values = adjusted_scores(items, scores, prior, competing, share, scale)
        if name == "validation":
            pred = utils.rank_candidates(ids[name], items, values, ids["items"], 50)
            utils.save_validation(pred, output, source=args.source, method=tag)
        else:
            pred = utils.rank_candidates(ids[name], items, values, ids["items"], 10)
            utils.write_submission(pred, output / f"{args.student_id}_final.csv")


if __name__ == "__main__":
    main()
