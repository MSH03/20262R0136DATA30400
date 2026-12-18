import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

import review_links
import utils
from neighbors import nearest


def prepare(args, folder):
    data = args.data_dir
    labeled = json.loads((data / "train_gold.json").read_bytes())
    test = json.loads((data / "test_queries.json").read_bytes())
    train, validation = utils.training_split(labeled, folder / "split.csv")
    groups = [row["reviews"] for row in train + test + validation]
    np.save(folder / "stats.npy", review_links.statistics(groups))
    words = review_links.vectorize(groups)
    sparse.save_npz(folder / "words.npz", words)


def encode_views(root, folder):
    # 비교할 두 묶음 모두 같은 기준으로 벡터의 평균을 뺌
    center = np.load(root / "views/train.npy", mmap_mode="r").mean((0, 1))
    for split in ["train", "test", "validation"]:
        source = np.load(root / "views" / f"{split}.npy", mmap_mode="r")
        vectors = np.lib.format.open_memmap(folder / f"{split}.npy", mode="w+",
                                             dtype="float32", shape=source.shape)
        for start in range(0, len(source), 512):
            x = source[start:start + 512] - center
            vectors[start:start + len(x)] = x / np.linalg.norm(x, axis=2, keepdims=True)


def details(x):
    time, rating, votes, verified, length = x.transpose(2, 0, 1)
    # 추천 수가 적은 리뷰끼리 비교하면 인기 상품과 덜 알려진 상품을 구별하기 쉬움
    few = votes == votes.min(1, keepdims=True)
    short = np.where(few, length, np.inf).min(1)
    first = np.where(few, time, np.inf).min(1)
    vote_sizes = np.sort(votes, axis=1)
    return np.column_stack([time.min(1), time.max(1), np.median(time, axis=1),
                            np.log1p(np.ptp(time, axis=1)), vote_sizes, short, first,
                            (votes == 0).mean(1), length.min(1), length.max(1),
                            rating.min(1), (rating == 5).mean(1), verified.mean(1)])


def features(qstats, pstats, qvec, pvec, words, offsets, rows, indices):
    x = qstats[rows]
    y = pstats[indices]
    stats = review_links.pair_stats(x, y)
    a = details(x)
    b = details(y)
    sim = review_links.semantic(qvec[rows], pvec[indices])
    common = words[rows + offsets[0]].multiply(words[indices + offsets[1]])
    overlap = np.asarray(common.sum(1)).ravel()
    best = common.max(1).toarray().ravel()
    # 날짜 차이를 두 묶음의 기간에 비례해서 비교
    duration = np.ptp(x[:, :, 0], axis=1) + np.ptp(y[:, :, 0], axis=1)
    date_diff = np.abs(a[:, :3] - b[:, :3]) / (duration[:, None] + 15)
    return np.column_stack([*stats, sim, overlap, best, a, b, np.abs(a - b), date_diff])


def gather(folder, source, target):
    qvec = np.load(folder / f"{source}.npy", mmap_mode="r")
    pvec = np.load(folder / f"{target}.npy", mmap_mode="r")
    n = len(np.load(folder / "train.npy", mmap_mode="r"))
    m = len(np.load(folder / "test.npy", mmap_mode="r"))
    start = {"train": 0, "test": n, "validation": n + m}
    a, b = start[source], start[target]
    stats = np.load(folder / "stats.npy")
    qstats = stats[a:a + len(qvec)]
    pstats = stats[b:b + len(pvec)]
    words = sparse.load_npz(folder / "words.npz")
    return qstats, pstats, qvec, pvec, words, (a, b)


def compute(args, folder, source, target):
    data = gather(folder, source, target)
    qvec, pvec = data[2:4]
    left = normalize(qvec.mean(1))
    right = normalize(pvec.mean(1))
    k = args.limit
    items = nearest(left, right, k + int(source == target))
    if source == target:
        items = items[:, 1:]
    name = source + "_" + target
    np.save(folder / f"{name}_neighbors.npy", items)
    for start in range(0, len(items), 1024):
        end = min(start + 1024, len(items))
        section = items[start:end].ravel()
        rows = np.repeat(np.arange(start, end), k)
        chunks = []
        for i in range(0, len(rows), 1024):
            pos = slice(i, i + 1024)
            values = features(*data, rows[pos], section[pos])
            chunks.append(values.astype(np.float32))
        x = np.concatenate(chunks).reshape(end - start, k, -1)
        if start == 0:
            result = np.lib.format.open_memmap(folder / f"{name}.npy", mode="w+",
                                                dtype="float32", shape=(*items.shape, x.shape[2]))
        result[start:end] = x
        if start % 5120 == 0 or end == len(items):
            print(name, end, "/", len(items), flush=True)


def catalog_pairs(args, folder, split):
    # 한 질문의 두 검색 목록에서 공통으로 잡힌 상품은 한 번만 비교
    base = args.baseline
    owner = np.full(50000, -1, dtype=np.int32)
    owner[np.load(base / "wide/pairs.npy")[:, 0]] = np.arange(18000)
    first = np.load(base / "wide" / f"{split}.npz")["items"][:, :args.limit]
    second = np.load(base / "cross/candidates.npz")[split]
    merged = np.column_stack([first, second])
    anchors = owner[merged]
    for i, row in enumerate(anchors):
        common = np.isin(row[args.limit:], row[:args.limit])
        row[args.limit:][common] = -1
    rows, cols = np.where(anchors >= 0)
    references = anchors[rows, cols]
    prefix = f"{split}_candidates_{args.limit}"
    np.savez(folder / f"{prefix}.npz", rows=rows, cols=cols, references=references)
    data = gather(folder, split, "train")
    for i in range(0, len(rows), 1024):
        pos = slice(i, i + 1024)
        x = features(*data, rows[pos], references[pos])
        if i == 0:
            result = np.lib.format.open_memmap(folder / f"{prefix}.npy", mode="w+",
                                                dtype="float32", shape=(len(rows), x.shape[1]))
        result[pos] = x
        if i % 204800 == 0 or i + 1024 >= len(rows):
            print(split, min(i + 1024, len(rows)), "/", len(rows), flush=True)


def main():
    parser = utils.make_parser()
    parser.add_argument("--stage", choices=["prepare", "train", "test", "validation", "self", "catalog"])
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    utils.set_seed()
    folder = args.output_dir / "pairs"
    folder.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(args, folder)
        encode_views(args.output_dir, folder)
    elif args.stage == "self":
        compute(args, folder, "test", "test")
    elif args.stage == "catalog":
        for split in ["validation", "test"]:
            catalog_pairs(args, folder, split)
    else:
        compute(args, folder, args.stage, "train")


if __name__ == "__main__":
    main()
