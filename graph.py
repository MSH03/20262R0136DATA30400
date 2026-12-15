import csv
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import combine
import late
import matches
import utils


BATCH_SIZE = 128
HIDDEN = 32
EPOCHS = 6


def store_ids(catalog):
    stores = {}
    ids = []
    for item in catalog:
        name = (item["store"] or "").strip().casefold()
        # 상점 이름이 비어 있는 상품끼리 연결되지 않게 따로 번호를 줌
        if name:
            ids.append(stores.setdefault(name, len(stores)))
        else:
            ids.append(-len(ids) - 1)
    return torch.tensor(ids)


class Ranker(nn.Module):
    def __init__(self, size, method):
        super().__init__()
        self.method = method
        self.input = nn.Linear(size, HIDDEN)
        self.local = nn.Linear(HIDDEN, HIDDEN)
        self.neighbor = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.score = nn.Linear(HIDDEN, 1)
        if method == "gat":
            self.query = nn.Linear(HIDDEN, HIDDEN)
            self.key = nn.Linear(HIDDEN, HIDDEN)

    def forward(self, features, stores):
        hidden = F.relu(self.input(features))
        if self.method == "mlp":
            neighbors = hidden
        else:
            # 한 질문 안에서 같은 상점의 상품끼리 연결하고 자기 자신도 포함
            linked = stores.unsqueeze(2) == stores.unsqueeze(1)
            if self.method == "gcn":
                weights = linked.float() / linked.sum(dim=2, keepdim=True)
            else:
                # GAT는 같은 상점 안에서도 어떤 상품을 더 참고할지 학습
                queries = self.query(hidden)
                keys = self.key(hidden)
                scores = (queries @ keys.transpose(1, 2)) / math.sqrt(HIDDEN)
                scores = scores.masked_fill(~linked, -torch.inf)
                weights = scores.softmax(dim=2)
            neighbors = weights @ hidden

        # 이웃 정보를 섞은 뒤에도 원래 상품의 단서는 남겨 둠
        update = self.local(hidden) + self.neighbor(neighbors)
        return self.score(hidden + F.relu(update)).squeeze(-1)


def train(features, stores, method):
    utils.set_seed()
    model = Ranker(features.size(-1), method)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for epoch in range(EPOCHS):
        order = torch.randperm(len(features))
        total_loss = 0
        for batch in order.split(BATCH_SIZE):
            scores = model(features[batch], stores[batch])
            # 학습할 때만 정답을 맨 앞에 놓고 오답 20개를 뒤에 붙임
            labels = torch.zeros(len(batch), dtype=torch.long)
            loss = F.cross_entropy(scores, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        print(method, epoch + 1, round(total_loss / len(features), 4), flush=True)
    return model


@torch.inference_mode()
def predict(model, features, stores):
    model.eval()
    scores = []
    for start in range(0, len(features), BATCH_SIZE):
        end = start + BATCH_SIZE
        scores.append(model(features[start:end], stores[start:end]))
    return torch.cat(scores).numpy()


def main():
    args = utils.parse_args()
    utils.set_seed()
    torch.set_num_threads(4)
    root = args.output_dir
    output = root / "graph"
    output.mkdir(parents=True, exist_ok=True)
    catalog, labeled, _ = utils.load_data(args.data_dir)
    rows, validation = utils.training_split(labeled, output / "split.csv")
    item_ids = [item["item_id"] for item in catalog]
    index = {item: i for i, item in enumerate(item_ids)}
    gold = [index[row["item_id"]] for row in rows]
    data = np.load(root / "cross" / "candidates.npz")
    train_items = np.column_stack([gold, data["negatives"]])
    products = np.load(root / "ltr" / "dense" / "products.npy")
    candidates, base = late.blend(root, "validation", products, "aspect", 0.75)
    word = combine.scale(data["validation_tfidf"])

    terms, idf = matches.product_terms(catalog)
    train_features = matches.build_features(rows, train_items, terms, idf)
    val_features = matches.build_features(validation, candidates, terms, idf)

    # 검증 데이터도 학습할 때 구한 평균과 표준편차로 맞춤
    train_features = torch.from_numpy(train_features).log1p()
    val_features = torch.from_numpy(val_features).log1p()
    mean = train_features.mean(dim=(0, 1))
    std = train_features.std(dim=(0, 1)).clamp_min(1e-6)
    train_features = (train_features - mean) / std
    val_features = (val_features - mean) / std
    stores = store_ids(catalog)

    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "setting", "hits_at_10", "hits_at_50"])
        for method in ["mlp", "gcn", "gat"]:
            model = train(train_features, stores[train_items], method)
            scores = predict(model, val_features, stores[candidates])
            scaled = combine.scale(scores)
            # 새 점수를 5% 섞거나 TF-IDF 비중에서만 5%p를 가져옴
            settings = {
                "alone": scores,
                "blend": 0.95 * base + 0.05 * scaled,
                "replace": base + 0.05 * (scaled - word),
            }
            for name, values in settings.items():
                ranked = utils.rank_candidates(validation, candidates, values, item_ids, 50)
                metrics = utils.evaluate(ranked, output / f"{method}_{name}.csv")
                writer.writerow([method, name, metrics["hits_at_10"], metrics["hits_at_50"]])


if __name__ == "__main__":
    main()
