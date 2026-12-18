import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

import choice
import large
import utils


class Text:
    def __init__(self, path, tokenizer):
        self.folder = path
        self.pad = tokenizer.pad_token_id
        self.products = np.load(path / "products.npy")
        self.docs = tokenizer.encode("Product details:\n", add_special_tokens=False)
        self.query = tokenizer.encode("Five reviews of one product:\n", add_special_tokens=False)
        self.sep = tokenizer.encode("\n", add_special_tokens=False)
        self.end = tokenizer.encode("\nThe specific product is", add_special_tokens=False) + [tokenizer.eos_token_id]

    def batch(self, rows):
        width = math.ceil(max(map(len, rows)) / 8) * 8
        # 이 토크나이저는 EOS와 패딩 번호가 같으니 붙인 부분은 따로 구별
        ids = np.full((len(rows), width), -1, dtype=np.int64)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = row
        return torch.from_numpy(ids)

    def documents(self, items, limit):
        texts = []
        for row in self.products[items]:
            tokens = row[row != self.pad][:limit]
            texts.append(self.docs + tokens.tolist() + self.end)
        return self.batch(texts)

    def questions(self, groups, limit, shuffle=False):
        texts = []
        for reviews in groups:
            if shuffle:
                reviews = reviews[np.random.permutation(5)]
            sizes = (reviews != self.pad).sum(1)
            lengths = np.minimum(sizes, limit // 5)
            for j in np.argsort(sizes, kind="stable"):
                lengths[j] += min(sizes[j] - lengths[j], limit - lengths.sum())
            tokens = self.query.copy()
            for row, length in zip(reviews, lengths):
                tokens.extend(row[:length])
                tokens.extend(self.sep)
            texts.append(tokens + self.end)
        return self.batch(texts)


class Decoder(nn.Module):
    def __init__(self, encoder, pad):
        super().__init__()
        self.encoder = encoder.requires_grad_(False)
        self.pad = pad
        for layer in self.encoder.layers[-18:]:
            attn = layer.self_attn
            attn.q_proj = choice.Adapter(attn.q_proj)
            attn.v_proj = choice.Adapter(attn.v_proj)
            attn.o_proj = choice.Adapter(attn.o_proj)

    def forward(self, ids):
        ids = ids.to(self.encoder.device)
        last = (ids != -1).long().sum(1) - 1
        ids = ids.masked_fill(ids == -1, self.pad)
        # 인과 어텐션이라 오른쪽에 붙인 패딩은 앞쪽 출력에 영향을 주지 않음
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
            states = self.encoder(input_ids=ids, use_cache=False).last_hidden_state
        rows = torch.arange(len(last), device=ids.device)
        end = states[rows, last].float()
        # 상품과 리뷰 뒤에 똑같은 문구를 붙이고 그 위치에서 읽은 정보도 사용
        prompt = states[rows[:, None], last[:, None] - torch.arange(1, 5, device=ids.device)].float()
        return F.normalize(F.normalize(end, dim=1) + F.normalize(prompt.mean(1), dim=1), dim=1)


def objective(q, d):
    scores = q @ d.T / .025
    label = torch.arange(len(q), device=q.device)
    return (F.cross_entropy(scores, label) + F.cross_entropy(scores.T, label)) / 2


def gradient(model, questions, documents, chunk):
    # 기본 모델과 어댑터 모두 dropout이 없어서 다시 계산한 벡터가 같음
    with torch.no_grad():
        q = torch.cat([model(block) for block in questions.split(chunk)]).requires_grad_()
        d = torch.cat([model(block) for block in documents.split(chunk)]).requires_grad_()
    loss = objective(q, d)
    loss.backward()
    for tokens, vectors in [(questions, q), (documents, d)]:
        for block, grad in zip(tokens.split(chunk), vectors.grad.split(chunk)):
            model(block).backward(grad)
    return loss.item()


def train(args, model, text, folder):
    gold = np.load(args.tokens / "gold.npy")
    categories = np.load(args.output_dir / "large/categories.npy")
    assert np.array_equal(gold, np.load(args.output_dir / "large/gold.npy"))
    reviews = np.load(args.tokens / "train.npy")
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    optimizer = torch.optim.AdamW(params.values(), lr=8e-5, weight_decay=.01, fused=True)
    steps = 2 * math.ceil(len(gold) / large.BATCH)
    schedule = get_cosine_schedule_with_warmup(optimizer, math.ceil(.08 * steps), steps)
    model.train()
    for epoch in (1, 2):
        total = 0.
        for i, rows in enumerate(large.batches(categories, 4 * epoch), 1):
            q = text.questions(reviews[rows], 320, shuffle=True)
            d = text.documents(gold[rows], 208)
            optimizer.zero_grad(set_to_none=True)
            total += gradient(model, q, d, args.chunk)
            norm = nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if i in (1, 5) or i % 25 == 0:
                peak = torch.cuda.max_memory_allocated() / 2**30
                print("Step decoder", epoch, i, round(total/i, 4), round(norm.item(), 2), round(peak, 2), flush=True)
        torch.save({k: v.detach().cpu() for k, v in params.items()}, folder / f"epoch_{epoch}.pt")


@torch.inference_mode()
def predict(args, model, text, folder):
    model.eval()
    name = args.stage
    weights = torch.load(folder / f"epoch_{args.epoch}.pt", map_location="cpu", weights_only=True)
    assert set(weights) == {k for k, v in model.named_parameters() if v.requires_grad}
    model.load_state_dict(weights, strict=False)
    vectors = folder / f"vectors_{args.epoch}"
    vectors.mkdir(exist_ok=True)
    cache = vectors / "products.npy"
    if not cache.exists():
        # 길이가 비슷한 상품끼리 묶어서 읽은 후 원래 상품 순서로 되돌림
        docs = torch.empty((len(text.products), model.encoder.config.hidden_size), device="cuda")
        lengths = (text.products != text.pad).sum(1)
        order = np.argsort(lengths, kind="stable")
        for i in range(0, len(order), 24):
            batch = order[i:i+24]
            docs[batch] = model(text.documents(batch, 320))
            if i % 4800 == 0:
                print("Encoded decoder products", i, flush=True)
        np.save(cache, docs.cpu().numpy())
    else:
        docs = torch.from_numpy(np.load(cache)).cuda()
    groups = np.load(args.tokens / f"{name}.npy")
    queries = []
    for i in range(0, len(groups), 16):
        queries.append(model(text.questions(groups[i:i+16], 512)))
        if i % 2400 == 0:
            print("Encoded decoder", name, i, flush=True)
    q = torch.cat(queries)
    np.save(vectors / f"{name}.npy", q.cpu().numpy())
    first = np.load(args.output_dir / f"retrieval_100/stream/balance/{name}_input.npz")["items"]
    second = np.load(args.output_dir / f"large/{name}_4.npz")["top"]
    items = torch.tensor(np.column_stack([first, second]), device="cuda", dtype=torch.long)
    scores, top = [], []
    for i in range(0, len(q), 96):
        part = slice(i, i+96)
        similarity = q[part] @ docs.T
        scores.append(similarity.gather(1, items[part]).cpu().numpy())
        order = torch.argsort(similarity, dim=1, descending=True, stable=True)
        top.append(order[:, :100].int().cpu().numpy())
    np.savez_compressed(folder / f"{name}_{args.epoch}.npz", scores=np.vstack(scores), top=np.vstack(top))
    print("Scored decoder", name, args.epoch, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--stage", choices=["fit", "validation", "test"], required=True)
    parser.add_argument("--epoch", type=int, default=2, choices=[1, 2])
    parser.add_argument("--chunk", type=int, default=4)
    args = parser.parse_args()
    utils.set_seed()
    folder = args.output_dir / "decoder_dense"
    folder.mkdir(exist_ok=True)
    source = args.model_dir or choice.MODEL
    tokenizer = AutoTokenizer.from_pretrained(source, revision=choice.REVISION)
    texts = Text(args.tokens, tokenizer)
    backbone = AutoModel.from_pretrained(source, revision=choice.REVISION, torch_dtype=torch.bfloat16,
                                         use_safetensors=True, attn_implementation="sdpa")
    assert backbone.config.attention_dropout == 0.
    net = Decoder(backbone, texts.pad).cuda()
    if args.stage == "fit":
        train(args, net, texts, folder)
    else:
        predict(args, net, texts, folder)
