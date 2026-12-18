from pathlib import Path

import numpy as np

import joint_fusion
import utils


def run(args):
    root = args.output_dir
    source = root / args.source
    for split in ["validation", "test"]:
        file = source / f"{split}.npz"
        if not file.is_file():
            continue
        args.split = split
        data = np.load(file)
        refs = np.load(root / f"retrieval_100/stream/balance/{split}_input.npz")
        assert np.array_equal(data["items"], refs["items"])
        old = np.load(root / f"rank_balance/{split}.npy")
        change, likelihood = np.load(root / f"review_graph/{split}_change.npy").T
        links = data["links"].copy()
        # 두 분할 모델의 보정값은 평균을 내고 새 모델이 더 확신하는 정도만 조금 더함
        links[refs["known"]] += .5 * (change - old) + .25 * np.clip(likelihood, -8, 8)
        joint_fusion.export(args, source / "graph", data["items"], data["base"], links)


if __name__ == "__main__":
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--source", default="fusion_100/calibrated/uniform/rank_balance/gap_3/category")
    utils.set_seed()
    run(parser.parse_args())
