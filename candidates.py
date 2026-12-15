import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

import dense
import hybrid
import tfidf
import utils


@torch.inference_mode()
def encode_train(rows, checkpoint):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(dense.MODEL, revision=dense.REVISION)
    model = AutoModel.from_pretrained(checkpoint).to(device).eval()

    # 오답을 고를 때는 시간을 줄이려고 리뷰를 원래 순서로 한 번만 읽음
    texts = ["query: " + utils.review_text(row["reviews"]) for row in rows]
    return dense.encode(texts, tokenizer, model).cpu().numpy()


def retrieve(rows, index, queries, products, limit, gold=None):
    shape = (len(rows), limit)
    candidates = np.empty(shape, dtype=np.int32)
    word_scores = np.empty(shape, dtype=np.float32)
    dense_scores = np.empty(shape, dtype=np.float32)

    for start, word, semantic in hybrid.score_batches(rows, index, queries, products):
        scores = 0.25 * word + 0.75 * semantic
        for i, row_scores in enumerate(scores):
            row = start + i
            # 학습용 오답을 고를 때만 정답 상품을 순위에서 뺌
            if gold is not None:
                row_scores[gold[row]] = -np.inf

            # 나중에 비율을 바꿔서 합칠 수 있게 상품 번호와 두 점수를 따로 저장
            top = np.argsort(-row_scores, kind="stable")[:limit]
            candidates[row] = top
            word_scores[row] = word[i, top]
            dense_scores[row] = semantic[i, top]
        if start % 3200 == 0:
            print(f"{start + len(scores)} / {len(rows)}", flush=True)
    return candidates, word_scores, dense_scores


def main():
    args = utils.parse_args()
    utils.set_seed()
    ltr = args.output_dir / "ltr"
    output = args.output_dir / "cross"
    output.mkdir(parents=True, exist_ok=True)
    catalog, labeled, test = utils.load_data(args.data_dir)
    train, validation = utils.training_split(labeled, output / "split.csv")

    item_index = {item["item_id"]: i for i, item in enumerate(catalog)}
    gold = [item_index[row["item_id"]] for row in train]
    products = np.load(ltr / "dense" / "products.npy")
    queries = encode_train(train, ltr / "checkpoint")
    index = tfidf.build_index(catalog)
    print("Train negatives", flush=True)
    negatives, _, _ = retrieve(train, index, queries, products, 20, gold)

    # 검증과 테스트는 기존 Hybrid에서 각 질문의 상위 100개를 그대로 가져옴
    data = {"negatives": negatives}
    for name, rows in [("validation", validation), ("test", test)]:
        print(name, flush=True)
        queries = np.load(ltr / "dense" / f"{name}.npy")
        ids, word, semantic = retrieve(rows, index, queries, products, 100)
        data[name] = ids
        data[name + "_tfidf"] = word
        data[name + "_dense"] = semantic
    np.savez_compressed(output / "candidates.npz", **data)


if __name__ == "__main__":
    main()
