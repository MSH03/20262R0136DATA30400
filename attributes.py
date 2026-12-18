import argparse
import html
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy import sparse

import utils


COLORS = set("black white red pink orange yellow olive brown beige tan gold silver grey navy blue "
             "green teal turquoise aqua purple clear ivory cream bronze copper rose walnut natural".split())
MATERIALS = set("steel metal plastic silicone wood bamboo rubber glass ceramic porcelain stone iron "
                "aluminum cotton paper vinyl acrylic brass polyester fabric leather nylon resin marble "
                "foam mesh enamel chrome copper cork microfiber wax felt linen fleece".split())
UNITS = {
    "mm": ("length", 1), "cm": ("length", 10), "inch": ("length", 25.4),
    "foot": ("length", 304.8), "oz": ("volume", 29.57), "ml": ("volume", 1),
    "liter": ("volume", 1000), "quart": ("volume", 946.35), "cup": ("volume", 236.59),
    "gallon": ("volume", 3785.4), "lb": ("weight", 453.59), "kg": ("weight", 1000),
    "g": ("weight", 1), "watt": ("power", 1), "pack": ("count", 1), "piece": ("count", 1),
}
ALIAS = {
    "inches": "inch", "feet": "foot", "ft": "foot", "ozs": "oz", "ounce": "oz",
    "qt": "quart", "litre": "liter", "pound": "lb", "lbs": "lb", "pcs": "piece", "pc": "piece",
    "wooden": "wood", "gray": "grey", "aluminium": "aluminum", "silicon": "silicone",
}
NUMBER = re.compile(r"\d+(?:\.\d+)?")
TOKEN = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+")


def terms(text):
    text = html.unescape(text or "").lower().replace('″', '"').replace('”', '"')
    text = re.sub(r'(?<=\d)"', " inch ", text)
    words = TOKEN.findall(text)
    result = []
    for word in words:
        if word.endswith("s") and word[:-1] in UNITS:
            word = word[:-1]
        result.append(ALIAS.get(word, word))
    return result


def facts(words):
    # 치수는 단위를 맞춰 비교하고 변환하면서 생긴 반올림 차이를 허용
    values = set()
    for i, token in enumerate(words):
        if not NUMBER.fullmatch(token) or len(token) > 8:
            continue
        x = float(token)
        if x <= 0:
            continue
        unit = words[i + 1] if i + 1 < len(words) else ""
        if unit in UNITS:
            kind, scale = UNITS[unit]
            if kind == "count":
                values.add((kind, x))
            else:
                k = int(np.rint(np.log(x * scale) * 16))
                values.update([(kind, k), (kind, k + 1)])
        if i and words[i - 1] in ("x", "by"):
            values.add(("dim", x))
        if i >= 2 and words[i - 1] in ("x", "by") and NUMBER.fullmatch(words[i - 2]):
            values.add(("pair", words[i - 2], token))
    return values


def tokens(words, key):
    if key == "measure":
        return facts(words)
    if key == "color":
        return COLORS.intersection(words)
    if key == "material":
        return MATERIALS.intersection(words)
    if key == "number":
        return {t for t in words if NUMBER.fullmatch(t)}
    if key == "phrase":
        return {(a, b) for a, b in zip(words, words[1:]) if len(a) + len(b) >= 6}
    return {t for t in words if len(t) >= 3}


def encode(groups, key, vocab=None):
    build = vocab is None
    if build:
        vocab = {}
    indices, ptr = [], [0]
    for parts in groups:
        # 같은 표현을 몇 명이 언급했는지 세기 위해 한 리뷰에서 한 번만 추가
        for words in parts:
            for term in sorted(tokens(words, key)):
                if build:
                    indices.append(vocab.setdefault(term, len(vocab)))
                elif term in vocab:
                    indices.append(vocab[term])
        ptr.append(len(indices))
    values = np.ones(len(indices), dtype=np.float32)
    x = sparse.csr_matrix((values, indices, ptr), shape=(len(groups), len(vocab)))
    x.sum_duplicates()
    return vocab, x


def comparison(queries, documents, candidates):
    freq = np.bincount(documents.indices, minlength=documents.shape[1])
    idf = np.log((len(documents.indptr) + 1) / (freq + 0.5)).astype(np.float32)
    qsize = np.diff(queries.indptr)
    dsize = np.diff(documents.indptr)
    values = np.empty((*candidates.shape, 8), dtype=np.float32)
    for i in range(0, len(candidates), 256):
        part = slice(i, i + 256)
        rows = np.repeat(np.arange(i, min(i + 256, len(candidates))), candidates.shape[1])
        products = candidates[part].ravel()
        match = queries[rows].multiply(documents[products]).tocsr()
        count = np.diff(match.indptr)
        signal = np.asarray(match.sum(1)).ravel()
        match.data *= idf[match.indices]
        weight = np.asarray(match.sum(1)).ravel()
        best = match.max(axis=1).toarray().ravel()
        # 단서가 양쪽에 있는데 서로 다른 경우와 한쪽에 정보가 없는 경우를 구분
        n, m = qsize[rows], dsize[products]
        conflict = (n > 0) & (m > 0) & (count == 0)
        values[part] = np.column_stack([n, m, count, signal, weight, best, conflict,
                                        weight / np.sqrt(1 + m)]).reshape(len(candidates[part]), -1, 8)
    return values


def features(catalog, rows, candidates):
    docs = [[terms(utils.product_text(p))] for p in catalog]
    reviews = [[terms(v["text"]) for v in row["reviews"]] for row in rows]
    signals = []
    for key in ("measure", "color", "material", "number", "brand", "title", "phrase"):
        if key == "brand":
            source = [[terms(p["store"])] for p in catalog]
        elif key in ("title", "phrase"):
            source = [[terms(p["title"])] for p in catalog]
        else:
            source = docs
        vocab, x = encode(source, key)
        _, q = encode(reviews, key, vocab)
        print("Attribute", key, len(vocab), int((np.diff(q.indptr) > 0).sum()), flush=True)
        signals.append(comparison(q, x, candidates))
    return np.concatenate(signals, axis=2)


def run(args):
    root = args.output_dir
    path = root / "attributes"
    path.mkdir(exist_ok=True, parents=True)
    catalog, labeled, test = utils.load_data(args.data_dir)
    train, valid = utils.training_split(labeled, path / "split.csv")
    if args.stage == "fit":
        gold = np.load(args.baseline / "wide/pairs.npy")[:, 0]
        wrong = np.load(args.baseline / "wide/negatives.npy")
        candidates = np.column_stack([gold, wrong[:, :16], wrong[:, 16:100:7]])
        x = features(catalog, train, candidates)
        labels = np.zeros(candidates.shape, dtype=np.int32)
        labels[:, 0] = 1
        # 정답을 맨 앞에 붙였으므로 후보의 위치나 점수는 학습에 사용하지 않음
        for name, width in [("physical", 40), ("all", 56)]:
            data = lgb.Dataset(x[:, :, :width].reshape(-1, width), label=labels.ravel())
            params = dict(objective="binary", num_leaves=15, learning_rate=0.055,
                          min_data_in_leaf=120, deterministic=True, num_threads=4,
                          force_col_wise=True, seed=42, verbosity=-1)
            model = lgb.train(params, data, num_boost_round=145)
            model.save_model(str(path / f"{name}.txt"))
            print("Fitted", name, x.shape, flush=True)
    else:
        name = args.stage
        width = 300 if name == "validation" else 100
        first = np.load(args.baseline / "wide" / f"{name}.npz")["items"][:, :width]
        other = np.load(root / f"previous_{name}.npy")
        candidates = np.column_stack([first, other])
        rows = valid if name == "validation" else test
        x = features(catalog, rows, candidates)
        scores = []
        for tag in ("physical", "all"):
            model = lgb.Booster(model_file=str(path / f"{tag}.txt"))
            size = model.num_feature()
            score = model.predict(x[:, :, :size].reshape(-1, size), raw_score=True, num_threads=4)
            scores.append(score.reshape(candidates.shape))
        np.save(path / f"{name}.npy", np.stack(scores, axis=2).astype(np.float32))
        print("Scored", name, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=["fit", "validation", "test"], required=True)
    args = parser.parse_args()
    utils.set_seed()
    run(args)
