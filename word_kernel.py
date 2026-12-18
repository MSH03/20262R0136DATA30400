import argparse
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import torch
import torch.nn.functional as F

import utils


def text_matrices(args, folder):
    catalog, labeled, test = utils.load_data(args.data_dir)
    train, val = utils.training_split(labeled, folder / "split.csv")
    docs = [utils.product_text(p) for p in catalog]
    reviews = [utils.review_text(row["reviews"]) for row in train + test + val]
    vectorizer = TfidfVectorizer(min_df=3, max_df=.25, sublinear_tf=True,
                                 analyzer=utils.tokenize, dtype=np.float32)
    text = vectorizer.fit_transform(docs + reviews)
    return text[:len(docs)], text[len(docs):]


def representations(root, data):
    axes = np.load(root / "distribution/axes.npy")
    docs = []
    for name in ["doc", "title"]:
        field = data[name].astype(np.float32)
        docs.append(torch.from_numpy(normalize((field - field.mean(0)) @ axes)))
    style = torch.from_numpy(data["layout"]).float()
    style = F.normalize((style - style.mean(0)) / style.std(0).clamp(min=.1))
    seller = torch.from_numpy(data["seller"])
    return *docs, style, seller


def product_kernel(fields, words, gold):
    # 상품 설명과 제목이 비슷하거나 판매자가 같을수록 리뷰도 비슷할 것으로 가정
    doc, title, style, seller = fields
    n = len(doc)
    kernel = torch.empty(n, len(gold))
    ref = words[gold].T.tocsr()
    for start in range(0, n, 512):
        s = slice(start, start + 512)
        a = doc[s] @ doc[gold].T
        b = title[s] @ title[gold].T
        c = style[s] @ style[gold].T
        d = torch.from_numpy((words[s] @ ref).toarray())
        same = seller[s, None] == seller[gold]
        kernel[s] = .45*a + .3*b + .15*c + .55*d + .3*same + .4*a.square() + .3*b.square()
        if start % 10240 == 0:
            print("Computed kernel", start, flush=True)
    return kernel


def reviews(root, split):
    x = np.load(root / f"subsets/{split}.npy").astype(np.float32)
    return torch.from_numpy(normalize(x.mean(1)))


def solve(kernel, gold):
    gram = kernel[gold]
    gram.diagonal().add_(2.)
    factor = torch.linalg.cholesky(gram)
    return torch.cholesky_inverse(factor)


def dense_predictions(kernel, inverse, gold, product, target):
    # 원래 리뷰 벡터와 상품 설명에 담기지 않은 차이를 각각 예측
    diff = target - product[gold]
    y = torch.column_stack([target, diff])
    coef = inverse @ y
    pred = kernel @ coef
    # 자기 상품의 리뷰는 빼고 예측한 값으로 바꿈
    pred[gold] = y - coef / inverse.diagonal()[:, None]
    full, extra = pred.chunk(2, 1)
    return full, extra


def lexical_predictions(q, known, docs, kernel, inverse, gold, items):
    # 단어별 예측을 전부 펼치지 않고 질문과의 내적만 구함
    table = torch.empty((*items.shape, 2))
    owner = np.full(len(kernel), -1)
    owner[gold] = np.arange(len(gold))
    for start in range(0, len(items), 256):
        batch = slice(start, start + 256)
        pos = torch.from_numpy((q[batch] @ known.T).toarray())
        same = torch.from_numpy((q[batch] @ docs[gold].T).toarray())
        x = torch.stack([pos, pos - same], 2)
        coef = (x.transpose(1, 2).reshape(-1, len(gold)) @ inverse).reshape(-1, 2, len(gold))
        for left in range(0, len(x), 4):
            rows = slice(left, left + 4)
            cols = items[batch][rows]
            result = kernel[cols] @ coef[rows].transpose(1, 2)
            # 학습 상품에 대해서는 커널 릿지의 leave-one-out 식을 적용
            i, j = np.where(owner[cols] >= 0)
            r = owner[cols[i, j]]
            result[i, j] = x[rows][i, r] - coef[rows][i, :, r] / inverse.diagonal()[r, None]
            table[batch][rows] = result
        if start % 2048 == 0:
            print("Scored words", start, len(items), flush=True)
    return table

def evaluate(vectors, answers, items, words):
    q = vectors
    base, diff = answers
    full = base - base.mean(0)
    unit = F.normalize(full)
    score = torch.empty((*items.shape, 4))
    top = torch.empty((len(q), 100), dtype=torch.int32)
    for start in range(0, len(q), 128):
        rows = slice(start, start + 128)
        cols = items[rows]
        sim = q[rows] @ unit.T
        top[rows] = sim.topk(100, dim=1).indices.int()
        score[rows, :, 0] = torch.gather(sim, 1, torch.as_tensor(cols, dtype=torch.long))
        score[rows, :, 1] = (q[rows, None] * full[cols]).sum(2)
        score[rows, :, 2] = score[rows, :, 1] - .5 * full[cols].square().sum(2)
        score[rows, :, 3] = (q[rows, None] * diff[cols]).sum(2)
    return torch.cat([score, words], 2).numpy(), top.numpy()


def run(args):
    torch.set_num_threads(3)
    root = args.output_dir
    folder = root / "word_kernel"
    folder.mkdir(exist_ok=True)
    data = np.load(root / "kernel/features.npz")
    gold = data["gold"]
    fields = representations(root, data)
    product = F.normalize(fields[0] + fields[1])
    docs, queries = text_matrices(args, folder)
    print("Prepared texts", docs.shape, queries.shape, flush=True)
    target = reviews(root, "train")
    kernel = product_kernel(fields, docs, gold)
    inv = solve(kernel, gold)
    print("Fitted inverse", len(gold), flush=True)
    predicted = dense_predictions(kernel, inv, gold, product, target)

    split = args.split
    q = reviews(root, split)
    start = 18000 if split == "test" else 37858
    items = np.load(root / f"retrieval_100/stream/balance/{split}_input.npz")["items"]
    score = lexical_predictions(queries[start:start + len(q)], queries[:len(gold)], docs,
                                kernel, inv, gold, items)
    values, top = evaluate(q, predicted, items, score)
    np.savez_compressed(folder / f"{split}.npz", scores=values, top=top)
    print("Finished", split, values.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    utils.set_seed()
    run(parser.parse_args())
