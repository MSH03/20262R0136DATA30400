from pathlib import Path

import numpy as np

import coupled
import score_bank
import utils


def normalize(values):
    # 같은 질문 안에서 중간 정도인 상품을 0점으로 둠
    center = np.median(values, axis=1, keepdims=True)
    scale = np.median(values.std(1))
    return np.clip((values - center) / scale, -5, 8)


def combine(old, expanded, known):
    items = expanded["items"]
    width = old["items"].shape[1]
    assert np.array_equal(items[:, :width], old["items"])
    links = .85 * (old["support"] + .5 * old["change"] + old["correction"])
    original = score_bank.combine(old) - links

    # 두 방법이 같이 점수를 매긴 상품으로 점수 차이를 맞춤
    extra = .75 * expanded["extra"].astype(np.float64)
    difference = original - extra[:, :width]
    difference[~np.isfinite(original)] = np.nan
    extra += np.nanmedian(difference, axis=1, keepdims=True)
    result = extra.copy()
    result[:, :width] = .65 * original + .35 * extra[:, :width] + links

    # 이전 검색에서 빠진 상품은 보수적으로 추가. 학습 리뷰 대조가 빠진 경우도 고려
    result[:, width:] -= 1.5 + 1.6 * known[items[:, width:]]
    for row, score in zip(items, result):
        _, first = np.unique(row, return_index=True)
        keep = score[first]
        score[:] = -np.inf
        score[first] = keep

    # 새로 고른 75개 안에서 두 검색기가 모두 높게 평가한 상품에 점수를 더 줌
    order = expanded["order"]
    for name in ("dense", "decoder"):
        values = np.take_along_axis(expanded[name], order, axis=1)
        result[np.arange(len(items))[:, None], order] += .25 * normalize(values)
    return result


def main():
    parser = utils.make_parser()
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    args = parser.parse_args()
    utils.set_seed()
    folder = args.output_dir
    folder.mkdir(exist_ok=True, parents=True)
    catalog, labeled, test = utils.load_data(args.data_dir)
    train, validation = utils.training_split(labeled, folder / "split.csv")
    ids = [x["item_id"] for x in catalog]
    positions = {item: i for i, item in enumerate(ids)}
    known = np.zeros(len(ids), dtype=bool)
    known[[positions[q["item_id"]] for q in train]] = True
    split = args.split
    rows = test if split == "test" else validation
    old = np.load(args.scores / f"{split}.npz")
    pool = np.load(args.expanded / f"{split}.npz")
    items = pool["items"]
    values = combine(old, pool, known)
    odds = coupled.item_odds(train, positions, len(rows) / len(test))
    result = score_bank.rank_items(items, values, odds)
    predictions = utils.rank_candidates(rows, items, result, ids, 50 if split == "validation" else 10)
    if split == "validation":
        utils.save_validation(predictions, folder, method="expanded")
    else:
        utils.write_submission(predictions, folder / f"{args.student_id}_final.csv")


if __name__ == "__main__":
    main()
