import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import combine
import dense
import hard_negative
import utils


REVIEW_LENGTH = 40
PRODUCT_LENGTH = 128
BATCH_SIZE = 16
LEARNING_RATE = 1e-5
TEMPERATURE = 0.02
WEIGHT = 0.15


def query_ids(rows, tokenizer):
    # 긴 리뷰 하나가 입력을 다 차지하지 않게 리뷰마다 앞에서 40토큰씩 가져옴
    prefix = [tokenizer.cls_token_id] + tokenizer.encode("query: ", add_special_tokens=False)
    queries = []
    for start in range(0, len(rows), 256):
        batch = rows[start:start + 256]
        texts = [r["text"] or "" for row in batch for r in row["reviews"]]
        reviews = tokenizer(texts, add_special_tokens=False, truncation=True,
                            max_length=REVIEW_LENGTH)["input_ids"]
        for i in range(0, len(reviews), 5):
            ids = prefix.copy()
            for review in reviews[i:i + 5]:
                ids.extend(review)
            queries.append(ids + [tokenizer.sep_token_id])
    length = len(prefix) + 5 * REVIEW_LENGTH + 1
    for ids in queries:
        padding = length - len(ids)
        ids.extend([tokenizer.pad_token_id] * padding)
    return torch.tensor(queries)


def product_ids(catalog, tokenizer):
    texts = ["passage: " + utils.product_text(item) for item in catalog]
    return tokenizer(texts, truncation=True, max_length=PRODUCT_LENGTH,
                     padding="max_length", return_tensors="pt")["input_ids"]


def encode(ids, model, tokenizer):
    mask = ids != tokenizer.pad_token_id
    use_bf16 = model.device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        tokens = model(input_ids=ids, attention_mask=mask).last_hidden_state

    # [CLS], query 또는 passage, 콜론과 [SEP]은 비교에서 제외
    valid = mask & (ids != tokenizer.sep_token_id)
    valid[:, :3] = False
    vectors = F.normalize(tokens.float(), dim=-1)
    return vectors.half(), valid


def maxsim(queries, query_mask, products, product_mask):
    # 각 리뷰 토큰에 대해 상품에서 가장 비슷한 토큰 하나를 찾음
    similarities = queries.unsqueeze(1) @ products.transpose(-1, -2)
    similarities.masked_fill_(~product_mask.unsqueeze(-2), -1)
    best = similarities.max(dim=-1).values.float()
    # 리뷰 토큰별 최고점을 더하면 해당 상품의 점수
    return (best * query_mask.unsqueeze(1)).sum(dim=-1)


def train(model, tokenizer, queries, products, gold, negatives):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    steps = math.ceil(len(queries) / BATCH_SIZE)
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(steps * 0.06), steps)
    order = list(range(len(queries)))
    random.shuffle(order)
    total_loss = 0
    for start in range(0, len(order), BATCH_SIZE):
        batch = order[start:start + BATCH_SIZE]
        # 다른 질문의 정답과 내 질문에서 뽑은 오답 하나를 함께 비교
        correct = [gold[i] for i in batch]
        wrong = [random.choice(negatives[i]) for i in batch]
        optimizer.zero_grad(set_to_none=True)
        query_vectors, query_mask = encode(queries[batch], model, tokenizer)
        item_vectors, item_mask = encode(products[correct + wrong], model, tokenizer)
        n = len(batch)
        # 앞의 n개는 모든 질문과 비교하고, 뒤의 n개는 각 질문에 하나씩만 붙임
        batch_scores = maxsim(query_vectors, query_mask, item_vectors[:n], item_mask[:n])
        wrong_vectors = item_vectors[n:].unsqueeze(1)
        wrong_mask = item_mask[n:].unsqueeze(1)
        wrong_scores = maxsim(query_vectors, query_mask, wrong_vectors, wrong_mask)
        scores = torch.cat([batch_scores, wrong_scores], dim=1)

        # 긴 리뷰일수록 합계가 커지므로 학습할 때는 토큰 수로 나눔
        token_count = query_mask.sum(dim=1, keepdim=True)
        scores = scores / token_count.clamp_min(1)
        labels = torch.arange(n, device=model.device)
        loss = F.cross_entropy(scores / TEMPERATURE, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * n
        if start % 1600 == 0:
            print("Trained", start + n, total_loss / (start + n), flush=True)
    return total_loss / len(queries)


@torch.inference_mode()
def index_products(ids, model, tokenizer):
    model.eval()
    # 상품마다 토큰 벡터를 한 번만 계산해 두고 여러 질문에서 사용
    shape = (len(ids), PRODUCT_LENGTH, model.config.hidden_size)
    vectors = torch.empty(shape, device=model.device, dtype=torch.float16)
    masks = torch.empty(ids.shape, device=model.device, dtype=torch.bool)
    for start in range(0, len(ids), 64):
        end = start + 64
        vectors[start:end], masks[start:end] = encode(ids[start:end], model, tokenizer)
        if start % 12800 == 0:
            print("Indexed", min(end, len(ids)), flush=True)
    return vectors, masks


@torch.inference_mode()
def predict(ids, candidates, index, model, tokenizer):
    products, masks = index
    scores = np.empty(candidates.shape, dtype=np.float32)
    for start in range(0, len(ids), 8):
        end = start + 8
        queries, valid = encode(ids[start:end], model, tokenizer)
        items = candidates[start:end]
        batch_scores = maxsim(queries, valid, products[items], masks[items])
        scores[start:end] = batch_scores.cpu().numpy()
        if start % 2000 == 0:
            print("Scored", start, "/", len(ids), flush=True)
    return scores


def blend(results, name, products, encoder, new_weight):
    # 같은 후보 100개에 토큰별 유사도를 추가
    queries = np.load(results / encoder / f"{name}.npy")
    candidates, base = hard_negative.candidate_scores(name, queries, products, results, new_weight)
    late = np.load(results / "late" / f"{name}.npy")
    return candidates, (1 - WEIGHT) * base + WEIGHT * combine.scale(late)


def submit(args, validation, test, item_ids):
    output = args.output_dir / ("late_category" if args.category else "late")
    encoder = "aspect" if args.category else "hard"
    new_weight = 0.75 if args.category else 0.25
    products = np.load(args.output_dir / "ltr" / "dense" / "products.npy")
    candidates, scores = blend(args.output_dir, "validation", products, encoder, new_weight)
    predictions = utils.rank_candidates(validation, candidates, scores, item_ids, 50)
    utils.save_validation(predictions, output, late_weight=WEIGHT,
                          encoder=encoder, new_e5_weight=new_weight)

    candidates, scores = blend(args.output_dir, "test", products, encoder, new_weight)
    predictions = utils.rank_candidates(test, candidates, scores, item_ids, 10)
    utils.write_submission(predictions, output / f"{args.student_id}_final.csv")


def main():
    parser = utils.make_parser()
    parser.add_argument("--category", action="store_true")
    args = parser.parse_args()
    utils.set_seed()
    output = args.output_dir / ("late_category" if args.category else "late")
    output.mkdir(parents=True, exist_ok=True)
    catalog, labeled, test = utils.load_data(args.data_dir)
    rows, validation = utils.training_split(labeled, output / "split.csv")
    item_ids = [item["item_id"] for item in catalog]
    # 카테고리 실험은 E5 점수만 바꾸므로 앞에서 구한 MaxSim을 그대로 사용
    if args.category:
        submit(args, validation, test, item_ids)
        return

    data = np.load(args.output_dir / "cross" / "candidates.npz")
    item_index = {item: i for i, item in enumerate(item_ids)}
    gold = [item_index[row["item_id"]] for row in rows]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(dense.MODEL, revision=dense.REVISION)
    model = AutoModel.from_pretrained(args.output_dir / "ltr" / "checkpoint").to(device)
    items = product_ids(catalog, tokenizer).to(device)
    queries = query_ids(rows, tokenizer).to(device)
    loss = train(model, tokenizer, queries, items, gold, data["negatives"].tolist())
    print(f"Training loss {loss:.4f}", flush=True)
    model.save_pretrained(output / "checkpoint")

    index = index_products(items, model, tokenizer)
    for name, group in [("validation", validation), ("test", test)]:
        queries = query_ids(group, tokenizer).to(device)
        scores = predict(queries, data[name], index, model, tokenizer)
        np.save(output / f"{name}.npy", scores)

    submit(args, validation, test, item_ids)


if __name__ == "__main__":
    main()
