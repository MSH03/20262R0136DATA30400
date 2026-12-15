import csv

import numpy as np

import candidates
import hybrid
import tfidf
import utils


POOL_SIZE = 300


def retrieve(rows, index, products, queries, gold=None):
    dense, category, hard = queries
    shape = (len(rows), POOL_SIZE)
    items = np.empty(shape, dtype=np.int32)
    scores = np.empty(shape, dtype=np.float32)
    category_rank = np.empty(shape, dtype=np.int16)

    for start, word, original in hybrid.score_batches(rows, index, dense, products):
        end = start + len(word)
        aspect = hybrid.normalize(category[start:end] @ products.T)
        negative = hybrid.normalize(hard[start:end] @ products.T)

        # 카테고리까지 학습한 E5로 후보 300개를 고르고 네 점수의 평균으로 다시 정렬
        first = 0.25 * word + 0.75 * aspect
        mean = 0.25 * (word + original + aspect + negative)
        for i, values in enumerate(first):
            row = start + i
            # 학습용 오답을 모을 때만 해당 질문의 정답을 뺌
            if gold is not None:
                values[gold[row]] = -np.inf
            top = np.argsort(-values, kind="stable")[:POOL_SIZE]
            order = np.argsort(-mean[i, top], kind="stable")
            items[row] = top[order]
            scores[row] = mean[i, top[order]]
            category_rank[row] = order + 1

        if start % 3200 == 0 or end == len(rows):
            print(end, "/", len(rows), flush=True)

    return items, scores, category_rank


def coverage(rows, gold, items, category_rank, output):
    # 같은 후보에서 처음 순위와 네 점수를 합친 순위를 비교
    hits = items == np.array(gold)[:, None]
    with (output / "coverage.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["k", "category_hits", "combined_hits", "queries"])
        for k in [10, 50, 100, 150, 200, 300]:
            first = (hits & (category_rank <= k)).sum()
            combined = hits[:, :k].sum()
            writer.writerow([k, first, combined, len(rows)])
            print(k, first, combined, flush=True)


def prepare(catalog, training, validation, test, root, train_queries):
    output = root / "wide"
    item_ids = [item["item_id"] for item in catalog]
    positions = {item: i for i, item in enumerate(item_ids)}
    products = np.load(root / "ltr" / "dense" / "products.npy")
    index = tfidf.build_index(catalog)

    for name, rows in [("validation", validation), ("test", test)]:
        print(name, flush=True)
        folders = ["ltr/dense", "aspect", "hard"]
        queries = [np.load(root / folder / f"{name}.npy") for folder in folders]
        items, scores, ranks = retrieve(rows, index, products, queries)
        np.savez_compressed(output / f"{name}.npz", items=items, scores=scores, category_rank=ranks)
        if name == "validation":
            gold = [positions[row["item_id"]] for row in rows]
            coverage(rows, gold, items, ranks, output)
            ranked = utils.rank_candidates(rows, items, scores, item_ids, 50)
            utils.save_validation(ranked, output, pool_size=POOL_SIZE)

    print("Training negatives", flush=True)
    gold = [positions[row["item_id"]] for row in training]
    negatives, _, _ = retrieve(training, index, products, train_queries, gold)
    np.save(output / "negatives.npy", negatives)


def main():
    args = utils.parse_args()
    utils.set_seed()
    root = args.output_dir
    output = root / "wide"
    output.mkdir(parents=True, exist_ok=True)
    catalog, labeled, test = utils.load_data(args.data_dir)
    training, validation = utils.training_split(labeled, output / "split.csv")

    # 기존 모델로 리뷰를 원래 순서대로 한 번씩 읽어서 학습용 오답을 찾음
    queries = []
    for name in ["ltr", "aspect", "hard"]:
        queries.append(candidates.encode_train(training, root / name / "checkpoint"))
    prepare(catalog, training, validation, test, root, queries)


if __name__ == "__main__":
    main()
