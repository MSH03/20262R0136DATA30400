import numpy as np
from sklearn.preprocessing import normalize

import utils


def centered(vectors):
    return normalize(vectors - vectors.mean(0))


def nearest(queries, products, k):
    # 각 질문의 상위 k개만 남겨서 전체 점수표를 저장할 필요가 없음
    items = np.empty((len(queries), k), dtype=np.int32)
    for start in range(0, len(queries), 256):
        batch = queries[start:start + 256]
        scores = batch @ products.T
        top = np.argpartition(-scores, k, axis=1)[:, :k]
        values = np.take_along_axis(scores, top, axis=1)
        order = np.argsort(-values, axis=1, kind="stable")
        items[start:start + len(batch)] = np.take_along_axis(top, order, axis=1)
    return items


def main():
    parser = utils.make_parser()
    parser.add_argument("--baseline", required=True)
    args = parser.parse_args()
    utils.set_seed()
    folder = args.output_dir / "views"
    products = centered(np.load(f"{args.baseline}/dense/products.npy"))
    titles = centered(np.load(folder / "titles.npy"))
    # 앞에서 학습한 검색 모델의 정답 암기 효과를 피하려고 원래 E5만 사용
    docs = normalize(products + titles)
    reviews = np.load(folder / "train.npy").mean(1)
    np.save(folder / "neighbors.npy", nearest(centered(reviews), docs, 100))


if __name__ == "__main__":
    main()
