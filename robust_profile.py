import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

import utils


def store_effect(catalog, gold, target, predicted):
    # 같은 판매자의 다른 상품에서 리뷰 시기와 평점이 예상과 얼마나 달랐는지 확인
    stores = [(item["store"] or "").strip().lower() for item in catalog]
    _, key = np.unique(stores, return_inverse=True)
    known = key[gold]
    residual = target - predicted[gold]
    total = np.zeros((key.max() + 1, residual.shape[1]))
    np.add.at(total, known, residual)
    amount = total[key]
    count = np.bincount(known, minlength=len(total))[key]
    # 자기 자신의 리뷰는 제외하고, 상품 수가 적은 판매자는 조정 폭을 줄임
    amount[gold] -= residual
    count[gold] -= 1
    return amount / (count[:, None] + 5)


def log_score(items, observed, predicted, residual):
    precision = np.linalg.inv(np.cov(residual.T))
    logp = np.empty(items.shape)
    for start in range(0, len(items), 128):
        batch = slice(start, start + 128)
        diff = observed[batch, None] - predicted[items[batch]]
        distance = (diff @ precision * diff).sum(2)
        # 통계가 유난히 튀는 리뷰 하나 때문에 상품 점수가 급격히 떨어지지 않게 t분포 사용
        logp[batch] = -(8 + diff.shape[-1]) / 2 * np.log1p(distance / 8)
    return logp


def main():
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--source", default="fusion_100")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    utils.set_seed()
    root = args.output_dir
    split = args.split
    source = root / args.source
    data = np.load(source / f"{split}.npz")
    items, ranks, links = data["items"], data["ranks"], data["links"]
    ids = json.loads((args.baseline / "wide/ids.json").read_bytes())
    catalog = json.loads((args.data_dir / "catalog.json").read_bytes())
    catalog.sort(key=lambda item: item["item_id"])
    gold = np.load(args.baseline / "wide/pairs.npy")[:, 0]
    guess = np.load(root / "profile/predicted.npy")
    target = np.load(root / "profile/train.npy")
    observed = np.load(root / "profile" / f"{split}.npy")
    base = LinearRegression().fit(guess[gold], target).predict(guess)
    store = base + store_effect(catalog, gold, target, base)
    for label, expected, weight in [("student", base, 0.5), ("store", store, 0.35)]:
        folder = source / label
        folder.mkdir(exist_ok=True)
        score = log_score(items, observed, expected, target - expected[gold])
        np.save(folder / f"{split}_profile.npy", score)
        total = ranks + weight * score + links
        if split == "validation":
            pred = utils.rank_candidates(ids[split], items, total, ids["items"], 50)
            utils.save_validation(pred, folder, method=label, weight=weight)
        else:
            pred = utils.rank_candidates(ids[split], items, total, ids["items"], 10)
            utils.write_submission(pred, folder / f"{args.student_id}_final.csv")


if __name__ == "__main__":
    main()
