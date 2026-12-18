from pathlib import Path

import numpy as np

import joint_fusion
import utils


def attribute_score(folder, name, width):
    # 검증은 원래 300개, 테스트는 100개를 채점했고 양쪽 다 뒤에 이전 후보 100개를 붙임
    score = np.load(folder / "attributes" / f"{name}.npy")[:, :, 1]
    return np.column_stack([score[:, :width], score[:, -100:]])


def subset_score(folder, baseline, name, items):
    # 두 리뷰 묶음을 섞은 점수에서 각 묶음 안에서만 비교한 점수를 뺌
    pair = np.load(folder / "pairs" / f"{name}_candidates_100.npz")
    rows = pair["rows"]
    delta = np.load(folder / "subsets" / f"{name}_scores.npy")
    gold = np.load(baseline / "wide/pairs.npy")[:, 0]
    reference = gold[pair["references"]]
    result = np.zeros(items.shape)
    pos = np.empty(50000, dtype=np.int32)
    end = np.cumsum(np.bincount(rows, minlength=len(items)))
    start = 0
    for i, row in enumerate(items):
        pos[row[::-1]] = np.arange(len(row))[::-1]
        section = slice(start, end[i])
        j = pos[reference[section]]
        result[i, j] = delta[section, 0] - delta[section, 1]
        start = end[i]
    return result


def main():
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--source", default="fusion_100")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--method", choices=["attributes", "subsets"], required=True)
    args = parser.parse_args()
    utils.set_seed()
    root = args.output_dir
    parent = root / args.source
    input_dir = parent / ("stream" if args.source == "retrieval_100" else "margin")
    data = np.load(input_dir / f"{args.split}.npz")
    items, base, links = data["items"], data["base"], data["links"]
    if args.method == "attributes":
        base += 0.2 * attribute_score(root, args.split, items.shape[1] - 100)
    else:
        links = subset_score(root, args.baseline, args.split, items)
    joint_fusion.export(args, parent / args.method, items, base, links)


if __name__ == "__main__":
    main()
