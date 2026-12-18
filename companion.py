import json
from pathlib import Path

import numpy as np

import bridge
import coupled
import joint_fusion
import utils


def reference(root, source, split):
    data = np.load(source / f"{split}.npz")
    check = np.load(root / "retrieval_100/stream/balance" / f"{split}_input.npz")
    items = data["items"]
    assert np.array_equal(items, check["items"])
    p = check["odds"] / (1 + check["odds"])
    if split == "validation":
        p *= len(items) / 19858
    values = 1.4 * data["base"] + data["links"]
    return items, values + coupled.compete(items, values, p / (1 - p))


def subset_hits(items, base, ref, score, edges, labels):
    # 테스트 때 참고할 수 있는 질문 수에 맞춰 검증 때도 약 2천 개씩 나눠서 비교
    rows, refs, weights = edges
    part = np.random.default_rng(utils.SEED).permutation(len(ref)) % 10
    records = []
    for k in range(10):
        keep = part[refs] == k
        extra = bridge.transfer(items, ref, score, weights[keep], rows[keep], refs[keep])
        value = base + np.log1p(.1 * extra)
        top = np.argsort(-value, axis=1, kind="stable")[:, :10]
        hit = (np.take_along_axis(items, top, 1) == labels[:, None]).any(1)
        records.append(int(hit.sum()))
    return records


def run(args):
    root = args.output_dir
    path = root / "review_edges.npz"
    if not path.is_file():
        idx, gap = bridge.neighbors(root)
        weights = bridge.pair_weights(root, args.baseline, idx, gap)
        rows, cols = np.where(weights > 0)
        np.savez(path, rows=rows, refs=idx[rows, cols], weights=weights[rows, cols])
    rows, refs, weights = np.load(path).values()
    source = root / args.source
    output = source / "companion"
    for name, other in [("validation", "test"), ("test", "validation")]:
        # 상대편 질문의 예측만 사용하고 실제 상품 ID는 읽지 않음
        ref, score = reference(root, source, other)
        data = np.load(source / f"{name}.npz")
        items, base, links = data["items"], data["base"], data["links"]
        if name == "test":
            rows, refs = refs, rows
        extra = bridge.transfer(items, ref, score, weights, rows, refs)
        args.split = name
        adjusted = base + np.log1p(.1 * extra) / 1.4
        joint_fusion.export(args, output, items, adjusted, links)
        if name == "validation":
            ids = json.loads((args.baseline / "wide/ids.json").read_bytes())
            lookup = {v: i for i, v in enumerate(ids["items"])}
            labels = np.array([lookup[r["item_id"]] for r in ids[name]])
            check = np.load(root / "retrieval_100/stream/balance/validation_input.npz")
            odds = check["odds"]
            before = 1.4 * base + links + np.log(odds / (1 + odds))[items]
            results = subset_hits(items, before, ref, score, (rows, refs, weights), labels)
            print("Reduced references", results, flush=True)
            (output / "reduced.json").write_text(json.dumps(results))


if __name__ == "__main__":
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--source", default="fusion_100/calibrated/uniform")
    utils.set_seed()
    run(parser.parse_args())
