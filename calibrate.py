from pathlib import Path

import numpy as np

import joint_fusion
import utils


def corrected(root, source, name):
    data = np.load(root / source / "attributes" / f"{name}.npz")
    # 학습 리뷰와 비교한 점수는 두 검색 방법에서 공통으로 사용
    folder = root / "retrieval_100/stream/balance"
    reference = np.load(folder / f"{name}_input.npz")["items"]
    assert np.array_equal(data["items"], reference)
    change = np.load(folder / f"{name}_change.npy")
    links = data["links"] + .5 * change
    ratio = np.load(root / "ratio" / f"{name}.npy")
    return reference, data["base"], links, ratio


def main():
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--source", choices=["retrieval_100", "fusion_100"], default="fusion_100")
    parser.add_argument("--split", choices=["test", "validation"], required=True)
    args = parser.parse_args()
    utils.set_seed()
    root = args.output_dir
    folder = root / args.source / "calibrated"
    folder.mkdir(exist_ok=True)
    items, base, links, ratio = corrected(root, args.source, args.split)
    # 최종 점수에서 검색 점수의 비중이 1.4라서 그만큼 나눠서 더함
    for name, change in [("balanced", 0), ("posterior", ratio[:, :, 0]), ("uniform", .25 * ratio[:, :, 1])]:
        joint_fusion.export(args, folder / name, items, base + change / 1.4, links)


if __name__ == "__main__":
    main()
