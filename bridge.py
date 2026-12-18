import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import softmax
from sklearn.preprocessing import normalize

import joint_fusion
import stream
import utils


def vectors(folder, split):
    x = np.load(folder / f"{split}.npy", mmap_mode="r")
    if x.ndim == 3:
        x = x.mean(1)
    return normalize(x - x.mean(0))


def neighbors(root):
    # 검증과 테스트의 정답을 모르는 상태에서 두 집합의 질문끼리 비교
    score = 0
    for folder, weight in [("pairs", 0.4), ("joint/vectors_1", 0.3), ("joint/vectors_2", 0.3)]:
        val = vectors(root / folder, "validation")
        test = vectors(root / folder, "test")
        score = score + weight * (val @ test.T)
    items = np.argpartition(-score, 39, axis=1)[:, :40]
    sim = np.take_along_axis(score, items, axis=1)
    return items, sim - np.median(sim, axis=1, keepdims=True)


def pair_weights(root, baseline, items, gap):
    stats = np.load(root / "pairs/stats.npy")
    train, test, val = np.split(stats, [18000, 18000 + 19858])
    rows = np.repeat(np.arange(len(items)), items.shape[1])
    refs = items.ravel()
    x = stream.compare(test, val, refs, rows)
    score = np.empty(len(refs))
    # 임시 정답을 쓴 질문은 해당 모델로 채점하지 않음
    for k, (held, pos, neg) in enumerate(stream.training_pairs(root / "pairs", baseline)):
        bias = np.log(5 * pos.sum() / (3 * len(train) + neg.sum()))
        model = lgb.Booster(model_file=str(root / "stream" / f"fold_{k}.txt"))
        idx = np.isin(refs, held)
        score[idx] = model.predict(x[idx], raw_score=True, num_threads=4) - bias
    log_weight = 1.5 * score.reshape(items.shape) + 30 * gap
    return np.where(log_weight >= 0, np.exp(np.minimum(log_weight, 16)), 0)


def transfer(target, source, scores, weights, rows, refs):
    likelihood = softmax(scores, axis=1)
    extra = np.zeros(target.shape)
    position = np.full(50000, -1)
    order = np.argsort(rows, kind="stable")
    ends = np.cumsum(np.bincount(rows, minlength=len(target)))
    start = 0
    for i, end in enumerate(ends):
        if start == end:
            continue
        pos = order[start:end]
        start = end
        position[target[i, ::-1]] = np.arange(target.shape[1])[::-1]
        j = position[source[refs[pos]]]
        value = likelihood[refs[pos]] * weights[pos, None]
        np.add.at(extra[i], j[j >= 0], value[j >= 0])
        position[target[i]] = -1
    return extra


def main():
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--source", default="fusion_100")
    parser.add_argument("--split", choices=["test", "validation"], default="validation")
    args = parser.parse_args()
    utils.set_seed()
    root = args.output_dir
    folder = root / args.source
    path = root / "review_edges.npz"
    if not path.exists():
        neighbors_idx, gap = neighbors(root)
        weight = pair_weights(root, args.baseline, neighbors_idx, gap)
        q, col = np.where(weight > 0)
        np.savez(path, rows=q, refs=neighbors_idx[q, col], weights=weight[q, col])
    rows, refs, weights = np.load(path).values()
    name = args.split
    other = "test" if name == "validation" else "validation"
    items, base, links = np.load(folder / "margin" / f"{name}.npz").values()
    ref, rank, support = np.load(root / "retrieval_100/stream" / f"{other}.npz").values()
    if name == "test":
        rows, refs = refs, rows
    score = 1.4 * rank + 0.7 * support
    extra = transfer(items, ref, score, weights, rows, refs)
    joint_fusion.export(args, folder / "bridge", items, base + 0.4 * np.log1p(0.1 * extra), links)
    if name == "validation":
        # 실제 테스트 때 참고할 수 있는 검증 질문은 반대 방향의 약 1/10뿐임
        ids = json.loads((args.baseline / "wide/ids.json").read_bytes())
        idx = {s: i for i, s in enumerate(ids["items"])}
        gold = np.array([idx[row["item_id"]] for row in ids[name]])
        group = np.random.default_rng(utils.SEED).permutation(len(ref)) % 10
        counts = []
        for k in range(10):
            keep = group[refs] == k
            small = transfer(items, ref, score, weights[keep], rows[keep], refs[keep])
            values = base + links + 0.4 * np.log1p(0.1 * small)
            order = np.argsort(-values, axis=1, kind="stable")[:, :10]
            hits = (np.take_along_axis(items, order, axis=1) == gold[:, None]).any(1)
            counts.append(int(hits.sum()))
        print("Reduced reference sets", counts)
        (folder / "bridge/reduced.json").write_text(json.dumps(counts))


if __name__ == "__main__":
    main()
