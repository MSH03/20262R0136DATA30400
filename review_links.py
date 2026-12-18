from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

import utils
from neighbors import nearest


def vectorize(groups):
    texts = [utils.review_text(reviews) for reviews in groups]
    words = TfidfVectorizer(analyzer=utils.tokenize, sublinear_tf=True, min_df=2,
                            max_df=0.2, dtype=np.float32)
    matrix = words.fit_transform(texts)
    return matrix


def statistics(groups):
    values = []
    for reviews in groups:
        stats = []
        for review in reviews:
            stats.append([review["timestamp"] / 86400000, review["rating"],
                          np.log1p(review["helpful_vote"]), float(review["verified_purchase"]),
                          np.log1p(len(review["text"] or ""))])
        values.append(stats)
    return np.array(values, dtype=np.float32)


def pair_stats(x, y):
    # 범위가 좁은 두 상품의 리뷰가 며칠 차이인지, 분포가 얼마나 겹치는지 비교
    d = np.abs(x[:, :, None, :] - y[:, None, :, :])
    scale = x.std(1) + y.std(1)
    gap = np.abs(x.mean(1) - y.mean(1))
    relative = gap / (scale + np.array([30, 0.5, 0.3, 0.2, 0.2]))
    overlap = np.minimum(x.max(1), y.max(1)) - np.maximum(x.min(1), y.min(1))
    return [x.mean(1), y.mean(1), x.std(1), y.std(1), gap, relative, overlap,
            d.min((1, 2)), d.min(1).mean(1), d.min(2).mean(1)]


def semantic(left, right):
    sim = left @ right.transpose(0, 2, 1)
    best_left = sim.max(2)
    best_right = sim.max(1)
    q = normalize(left.mean(1))
    p = normalize(right.mean(1))
    return np.column_stack([(q * p).sum(1), sim.mean((1, 2)), sim.std((1, 2)),
                            sim.max((1, 2)), best_left.min(1), best_left.mean(1),
                            best_right.min(1), best_right.mean(1)])


def link_features(query, reference, words, rows, items):
    qstats, qvec = query
    pstats, pvec = reference
    result = []
    for start in range(0, len(items), 2048):
        batch = slice(start, start + 2048)
        q, p = rows[batch], items[batch]
        features = pair_stats(qstats[q], pstats[p])
        features.append(semantic(qvec[q], pvec[p]))
        # 같은 단어가 두 그룹에 모두 나오는지도 비교
        shared = words[q].multiply(words[p + len(qstats)])
        features.append(np.asarray(shared.sum(axis=1)).reshape(-1, 1))
        features.append(shared.max(axis=1).toarray().reshape(-1, 1))
        result.append(np.column_stack(features).astype(np.float32))
    return np.concatenate(result)


def train_model(x, y):
    params = dict(objective="binary", num_leaves=16, min_data_in_leaf=100,
                  learning_rate=0.06, num_threads=6, seed=42, deterministic=True,
                  force_col_wise=True, verbosity=-1)
    return lgb.train(params, lgb.Dataset(x, label=y.astype(int)), num_boost_round=160)


def compare_groups(root, train, rows, split, owner, candidates):
    # 학습 상품은 새 리뷰와 기존 리뷰가 얼마나 잘 맞는지 따로 확인
    old = [row["reviews"] for row in train]
    new = [row["reviews"] for row in rows]
    words = vectorize(new + old)
    reference = np.load(root / "views/train.npy")
    query = np.load(root / "views" / f"{split}.npy")
    center = reference.mean((0, 1))
    for x in [reference, query]:
        x -= center
        x /= np.linalg.norm(x, axis=2, keepdims=True)
    q = statistics(new), query
    p = statistics(old), reference
    model = lgb.Booster(model_file=str(root / "links/links.txt"))
    anchors = owner[candidates]
    scores = np.full(candidates.shape, np.nan, dtype=np.float32)
    qi, j = np.where(anchors >= 0)
    for start in range(0, len(qi), 50000):
        rows = qi[start:start + 50000]
        cols = j[start:start + 50000]
        features = link_features(q, p, words, rows, anchors[rows, cols])
        scores[rows, cols] = model.predict(features, raw_score=True, num_threads=6)
    return scores


def make_probes(train, vectors, docs, folder):
    # 학습 데이터 안에서만 앞의 세 리뷰를 질문, 나머지 두 개를 참고 자료로 사용
    first = [row["reviews"][:3] for row in train]
    last = [row["reviews"][3:] for row in train]
    words = vectorize(first + last)
    q = (statistics(first), vectors[:, :3])
    p = (statistics(last), vectors[:, 3:])
    queries = normalize(q[1].mean(1))
    candidates = nearest(queries, docs, 80)
    base = np.empty(candidates.shape, dtype=np.float32)
    for start in range(0, len(train), 128):
        batch = slice(start, start + 128)
        base[batch] = np.einsum("ij,ikj->ik", queries[batch], docs[candidates[batch]])
    np.savez(folder / "probe.npz", candidates=candidates, scores=base)
    return q, p, words, candidates


def main():
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="train")
    args = parser.parse_args()
    utils.set_seed()
    root = args.output_dir
    folder = root / "links"
    folder.mkdir(parents=True, exist_ok=True)
    catalog, labeled, test = utils.load_data(args.data_dir)
    train, validation = utils.training_split(labeled, folder / "split.csv")
    gold = np.load(args.baseline / "wide/pairs.npy")[:, 0]
    owner = np.full(len(catalog), -1)
    owner[gold] = np.arange(len(train))
    if args.split != "train":
        split = args.split
        rows = validation if split == "validation" else test
        items = np.load(args.baseline / "wide" / f"{split}.npz")["items"]
        old = np.load(args.baseline / "cross/candidates.npz")[split]
        candidates = np.column_stack([old, items[:, :300 if split == "validation" else 100]])
        scores = compare_groups(root, train, rows, split, owner, candidates)
        np.save(folder / f"{split}.npy", scores)
        return
    products = np.load(args.baseline / "dense/products.npy")
    titles = np.load(root / "views/titles.npy")
    docs = normalize(products + titles - products.mean(0) - titles.mean(0))
    vectors = np.load(root / "views/train.npy")
    vectors -= vectors.mean((0, 1))
    vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
    query, reference, words, candidates = make_probes(train, vectors, docs, folder)
    anchor = owner[candidates]
    q, j = np.where(anchor >= 0)
    p = anchor[q, j]
    fit_rows = np.random.permutation(len(train))[:14000]
    fit = np.isin(q, fit_rows) & np.isin(p, fit_rows)
    features = link_features(query, reference, words, q, p)
    model = train_model(features[fit], (q == p)[fit])
    scores = model.predict(features, raw_score=True, num_threads=6)
    np.savez(folder / "proxy.npz", rows=q, columns=j, reference=p, scores=scores, fit=fit_rows)
    model = train_model(features, q == p)
    model.save_model(str(folder / "links.txt"))


if __name__ == "__main__":
    main()
