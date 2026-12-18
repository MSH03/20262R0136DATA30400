import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import utils
import word_kernel


def dot(q, product, items):
    result = torch.empty(items.shape)
    for i in range(0, len(q), 96):
        rows = slice(i, i + 96)
        result[rows] = (q[rows, None] * product[items[rows]]).sum(2)
    return result


def diagnostics(q, target, product, gold, full, gap, items):
    # 기대한 벡터와의 차이를 그대로 재거나, 학습에서 오차가 컸던 방향을 덜 반영
    pred = product + gap
    error = target - pred[gold]
    cov = error.T @ error / len(error)
    scale = cov.diagonal().mean()
    precision = torch.linalg.inv(.5 * cov / scale + .5 * torch.eye(len(cov)))

    def similarity(v, metric):
        center = v @ metric
        norm = (v * center).sum(1) / 2
        return dot(q, center, items) - norm[items]

    norm_change = ((pred * pred).sum(1) - 1) / 2
    terms = [dot(q, product, items), norm_change[items], dot(q, F.normalize(pred), items),
             similarity(pred, precision), similarity(full, precision)]
    return torch.stack(terms, 2)


def fit(args, folder):
    root = args.output_dir
    data = np.load(root / "kernel/features.npz")
    gold = data["gold"]
    fields = word_kernel.representations(root, data)
    product = F.normalize(fields[0] + fields[1])
    target = word_kernel.reviews(root, "train")
    docs, _ = word_kernel.text_matrices(args, folder)
    print("Prepared words", docs.shape, flush=True)
    kernel = word_kernel.product_kernel(fields, docs, gold)
    inverse = word_kernel.solve(kernel, gold)
    full, gap = word_kernel.dense_predictions(kernel, inverse, gold, product, target)
    print("Fitted language gap", len(product), flush=True)
    np.save(folder / "gap.npy", gap.numpy())
    for name in ["validation", "test"]:
        path = root / "retrieval_100/stream/balance" / f"{name}_input.npz"
        q = word_kernel.reviews(root, name)
        items = np.load(path)["items"]
        score = dot(q, gap, items)
        np.save(folder / f"{name}.npy", score.numpy())
        if name == "validation":
            x = diagnostics(q, target, product, gold, full, gap, items)
            np.save(folder / "diagnostics.npy", x.numpy())
        print("Scored", name, len(items), flush=True)


def export(args, folder):
    import joint_fusion

    root = args.output_dir
    source = root / args.source
    for split in ["validation", "test"]:
        if not (source / f"{split}.npz").is_file():
            continue
        args.split = split
        data = np.load(source / f"{split}.npz")
        check = np.load(root / f"retrieval_100/stream/balance/{split}_input.npz")
        assert np.array_equal(data["items"], check["items"])
        gap = np.load(folder / f"{split}.npy")
        for weight in (3, 4):
            score = data["base"] + weight * gap / 1.4
            joint_fusion.export(args, source / f"gap_{weight}", data["items"], score, data["links"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--student-id", default="2022320030")
    parser.add_argument("--source", default="fusion_100/calibrated/uniform/rank_balance")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    utils.set_seed()
    torch.set_num_threads(3)
    path = args.output_dir / "language_gap"
    path.mkdir(exist_ok=True)
    if args.export:
        export(args, path)
    else:
        fit(args, path)
