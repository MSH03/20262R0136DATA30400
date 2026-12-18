from pathlib import Path

import numpy as np

import joint_fusion
import utils


def small_scores(root, split, items):
    # 기존 검색 점수에서 작은 E5가 기여한 부분을 다시 꺼냄
    source = root / "retrieval_100"
    data = np.load(source / f"{split}.npz")
    assert np.array_equal(data["items"], items)
    rank = data["ranks"]
    profile = np.load(source / "store" / f"{split}_profile.npy")
    combined = np.load(source / "stream" / f"{split}.npz")["base"]
    score = np.zeros_like(rank)
    ok = np.isfinite(rank)
    score[ok] = (combined[ok] - .75 * rank[ok] - .35 * profile[ok]) / .25
    return score


def large_scores(root, split):
    scores = np.load(root / "large" / f"{split}_4.npz")["scores"]
    # 검증 때는 300개, 테스트 때는 100개를 검색했으니 공통 후보만 남김
    values = np.column_stack([scores[:, :100], scores[:, -100:]])
    return 32 * (values - values.max(1, keepdims=True))


def run(args):
    root = args.output_dir
    source = root / args.source
    for split in ["validation", "test"]:
        if not (source / f"{split}.npz").exists() or not (root / "large" / f"{split}_4.npz").exists():
            continue
        data = np.load(source / f"{split}.npz")
        items = data["items"]
        expected = np.load(args.baseline / "wide" / f"{split}.npz")["items"][:, :100]
        old = np.load(root / f"previous_{split}.npy")
        assert np.array_equal(items, np.column_stack([expected, old]))
        small = small_scores(root, split, items)
        large = large_scores(root, split)
        # 크기만 다른 두 검색 모델에서 중복되는 영향은 줄임
        retrieval = .85 * data["base"] + (.6 * large - .15 * small) / 1.4
        args.split = split
        # 후보들끼리 경쟁하기 전에 1위 후보에 확률이 과하게 쏠리지 않게 함
        for weight, name in [(.85, "large"), (1., "large_raw")]:
            joint_fusion.export(args, source / name, items, weight * retrieval, weight * data["links"])


if __name__ == "__main__":
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--source", default="fusion_100/calibrated/uniform/rank_balance/gap_3/category")
    utils.set_seed()
    run(parser.parse_args())
