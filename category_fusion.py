from pathlib import Path

import numpy as np

import joint_fusion
import utils


def run(args):
    root = args.output_dir
    source = root / args.source
    folder = root / "taxonomy"
    for split in ["validation", "test"]:
        file = source / f"{split}.npz"
        if not file.exists():
            continue
        args.split = split
        data = np.load(file)
        items = data["items"]
        check = np.load(root / f"retrieval_100/stream/balance/{split}_input.npz")
        assert np.array_equal(items, check["items"])
        # 두 분류 확률분포가 겹친 만큼 반영하되 불확실한 분류 하나로 탈락시키지 않음
        path = folder / f"{split}.npz"
        for key, name in [("score", "category"), ("known", "category_known")]:
            if path.exists():
                match = np.load(path)[key][:, :, 2]
            else:
                match = np.load(folder / f"{split}_{key}.npy")
            score = data["base"] + .4 * np.log(.03 + match) / 1.4
            joint_fusion.export(args, source / name, items, score, data["links"])


if __name__ == "__main__":
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--source", default="fusion_100/calibrated/uniform/rank_balance/gap_3")
    utils.set_seed()
    run(parser.parse_args())
