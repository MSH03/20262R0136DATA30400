import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import utils


def style(text):
    text = text or ""
    counts = [len(text), len(text.split()), len(set(text))]
    counts.append(sum(ord(c) > 127 for c in text))
    counts.append(sum(c.isupper() for c in text))
    counts.append(sum(c.isdigit() for c in text))
    counts.extend(text.count(c) for c in ' .:/,;<!()[]{}%^&#+-_?*"|~@$®©™’–')
    return np.log1p(counts)


def review_stats(rows):
    reviews = [row["reviews"] for row in rows]
    days = np.array([[x["timestamp"] for x in group] for group in reviews]) / 86400000
    verified = np.array([[x["verified_purchase"] for x in group] for group in reviews])
    votes = np.array([[x["helpful_vote"] for x in group] for group in reviews])
    lengths = np.array([[len(x["text"] or "") for x in group] for group in reviews])
    ratings = np.array([[x["rating"] for x in group] for group in reviews])
    return np.column_stack([
        days.mean(1), days.min(1), days.max(1), np.log1p(np.ptp(days, axis=1)),
        verified.mean(1), np.log1p(votes).mean(1), np.log1p(lengths).mean(1),
        ratings.mean(1), ratings.std(1), (votes == 0).mean(1),
    ])


def estimate(catalog, train, product_vectors, title_vectors, folder):
    # 상품이 올라온 시기를 직접 알 수 없으니 문구와 표기 방식으로 리뷰 시기를 추정
    layout = [np.concatenate([style(item[k]) for k in utils.FIELDS]) for item in catalog]
    layout = np.asarray(layout, dtype=np.float32)
    inputs = np.column_stack([product_vectors, title_vectors, layout])
    inputs = StandardScaler().fit_transform(inputs)
    inputs[:, -layout.shape[1]:] *= 2
    np.save(folder / "layout.npy", layout)

    position = {item["item_id"]: i for i, item in enumerate(catalog)}
    gold = np.array([position[row["item_id"]] for row in train])
    targets = review_stats(train)
    predictions = np.empty((len(catalog), targets.shape[1]))
    # 자기 리뷰를 읽고 같은 상품의 리뷰 통계를 맞히지 않게 상품 단위로 나눔
    folds = KFold(n_splits=5, shuffle=True, random_state=utils.SEED)
    for _, held in folds.split(catalog):
        fit = ~np.isin(gold, held)
        model = Ridge(alpha=4000)
        model.fit(inputs[gold[fit]], targets[fit])
        predictions[held] = model.predict(inputs[held])
    np.save(folder / "predicted.npy", predictions)


def main():
    parser = utils.make_parser()
    parser.add_argument("--baseline", required=True)
    args = parser.parse_args()
    utils.set_seed()
    folder = args.output_dir / "profile"
    folder.mkdir(exist_ok=True, parents=True)
    catalog, labeled, test = utils.load_data(args.data_dir)
    train, validation = utils.training_split(labeled, folder / "split.csv")
    for name, rows in [("train", train), ("validation", validation), ("test", test)]:
        np.save(folder / f"{name}.npy", review_stats(rows))
    products = np.load(f"{args.baseline}/dense/products.npy")
    titles = np.load(args.output_dir / "views/titles.npy")
    estimate(catalog, train, products, titles, folder)


if __name__ == "__main__":
    main()
