import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

import combine
import dense


def field_scores(queries, vectors, candidates, missing):
    result = []
    for start in range(0, len(queries), 64):
        end = start + 64
        items = candidates[start:end]
        # 리뷰 묶음 하나와 개별 리뷰 다섯 개를 후보 100개와 비교
        products = vectors[items].transpose(0, 2, 1)
        scores = queries[start:end] @ products
        empty = missing[items]
        scores = np.where(empty[:, None, :], -1, scores)
        result.append(scores)
    return np.concatenate(result)


def match_fields(queries, fields, candidates):
    # 리뷰마다 상품명, 특징, 설명 중 가장 잘 맞는 항목을 고름
    scores = []
    for vectors, missing in fields:
        scores.append(field_scores(queries, vectors, candidates, missing))
    best = np.max(scores, axis=0)

    # 리뷰를 모아 읽은 점수와 따로 읽은 점수의 평균을 같은 비중으로 반영
    group = best[:, 0]
    single = best[:, 1:].mean(axis=1)
    return combine.scale(group + single)


@torch.inference_mode()
def encode(catalog, validation, test, root, output):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(dense.MODEL, revision=dense.REVISION)
    model = AutoModel.from_pretrained(root / "ltr" / "checkpoint").to(device).eval()
    candidates = np.load(root / "cross" / "candidates.npz")

    # 상품 항목별 벡터는 한 번만 계산해서 검증과 테스트에 같이 사용
    title = [item["title"] + " " + (item["store"] or "") for item in catalog]
    features = [item["features"] or "" for item in catalog]
    description = [item["description"] or "" for item in catalog]
    fields = []
    for field in [title, features, description]:
        texts = ["passage: " + text for text in field]
        vectors = dense.encode(texts, tokenizer, model).cpu().numpy()
        missing = np.array([not text for text in field])
        fields.append((vectors, missing))

    for name, rows in [("validation", validation), ("test", test)]:
        texts = ["query: " + (r["text"] or "") for row in rows for r in row["reviews"]]
        reviews = dense.encode(texts, tokenizer, model).cpu().numpy()
        single = reviews.reshape(len(rows), 5, -1)
        group = np.load(root / "ltr" / "dense" / f"{name}.npy")
        queries = np.concatenate([group[:, None, :], single], axis=1)
        scores = match_fields(queries, fields, candidates[name])
        np.save(output / f"{name}_fields.npy", scores)
