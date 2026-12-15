import math
from collections import Counter

import numpy as np

import utils


def bigrams(words):
    return {a + " " + b for a, b in zip(words, words[1:])}


def product_terms(catalog):
    products = []
    frequency = Counter()
    for item in catalog:
        fields = []
        pairs = set()
        for field in utils.FIELDS:
            words = utils.tokenize(item[field] or "")
            fields.append(set(words))
            pairs.update(bigrams(words))

        # 같은 단어가 상품명과 설명에 다 있어도 상품 하나로 셈
        fields.append(pairs)
        frequency.update(set().union(*fields))
        products.append(fields)

    idf = {}
    for term, count in frequency.items():
        idf[term] = math.log((len(catalog) + 1) / (count + 0.5))
    return products, idf


def review_counts(reviews):
    # 한 리뷰에서 여러 번 반복한 말과 여러 리뷰에서 공통으로 쓴 말을 구분
    counts = Counter()
    for review in reviews:
        words = utils.tokenize(review["text"] or "")
        counts.update(set(words))
        counts.update(bigrams(words))
    return counts


def match_features(fields, counts, idf):
    features = []
    for terms in fields:
        common = terms & counts.keys()
        total = rarest = repeated = 0
        for term in sorted(common):
            weight = idf[term]
            total += weight
            rarest = max(rarest, weight)
            repeated += weight * (counts[term] - 1)

        # 긴 설명은 우연히 겹치는 단어도 많아서 길이도 같이 넣음
        features.extend([math.log1p(len(terms)), len(common), total, rarest, repeated])
    return features


def build_features(rows, candidates, products, idf):
    result = []
    for row, items in zip(rows, candidates):
        counts = review_counts(row["reviews"])
        features = [match_features(products[i], counts, idf) for i in items]
        result.append(np.asarray(features, dtype=np.float32))
    return np.stack(result)
