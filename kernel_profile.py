import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import utils


def prepare(args, folder):
    catalog = json.loads((args.data_dir / "catalog.json").read_bytes())
    catalog.sort(key=lambda item: item["item_id"])
    stores = [(item["store"] or "").strip().lower() for item in catalog]
    _, seller = np.unique(stores, return_inverse=True)
    root = args.output_dir
    layout = np.load(root / "profile/layout.npy")
    doc = np.load(args.baseline / "dense/products.npy")
    title = np.load(root / "views/titles.npy")
    gold = np.load(args.baseline / "wide/pairs.npy")[:, 0]
    y = np.load(root / "profile/train.npy")
    np.savez(folder / "features.npz", doc=doc.astype(np.float16), title=title.astype(np.float16),
             seller=seller, layout=layout, gold=gold, target=y)


def centered(x):
    return F.normalize(x - x.mean(0), dim=1)


def similarity(inputs, rows, gold):
    doc, title, style, seller = inputs
    a = doc[rows] @ doc[gold].T
    b = title[rows] @ title[gold].T
    c = style[rows] @ style[gold].T
    same = seller[rows, None] == seller[gold]
    # 비슷한 상품 중에서도 제목과 문구가 유독 가까운 상품에 가중치를 더 줌
    linear = (a + b) / 2 + 0.35 * c
    near = 0.35 * same + 0.4 * a.square() + 0.3 * b.square() + 0.2 * c.square()
    return linear + near


def fit(folder, device):
    data = np.load(folder / "features.npz")
    doc = centered(torch.tensor(data["doc"], device=device, dtype=torch.float32))
    title = centered(torch.tensor(data["title"], device=device, dtype=torch.float32))
    layout = torch.tensor(data["layout"], device=device, dtype=torch.float32)
    style = centered(layout / layout.std(0).clamp(min=0.1))
    seller = torch.tensor(data["seller"], device=device)
    gold = torch.tensor(data["gold"], device=device, dtype=torch.long)
    target = torch.tensor(data["target"], device=device, dtype=torch.float32)
    mean = target.mean(0)
    scale = target.std(0)
    y = (target - mean) / scale
    inputs = (doc, title, style, seller)
    print("Building kernel", len(gold), flush=True)
    kernel = torch.empty((len(gold), len(gold)), device=device)
    for start in range(0, len(gold), 512):
        idx = slice(start, start + 512)
        kernel[idx] = similarity(inputs, gold[idx], gold)
    for alpha in [1, 3, 9]:
        reg = kernel.clone()
        reg.diagonal().add_(alpha)
        chol = torch.linalg.cholesky(reg)
        del reg
        inverse = torch.cholesky_inverse(chol)
        del chol
        coef = inverse @ y
        # 커널 릿지에서 학습 상품 하나를 뺀 경우의 오차를 역행렬의 대각선으로 계산
        error = coef / inverse.diagonal()[:, None]
        print("Training LOO", alpha, error.square().mean(0).cpu().numpy().round(4).tolist(), flush=True)
        del inverse
        prediction = torch.empty((len(doc), y.shape[1]), device=device)
        for i in range(0, len(doc), 512):
            batch = slice(i, i + 512)
            prediction[batch] = similarity(inputs, batch, gold) @ coef
        prediction[gold] = y - error
        np.save(folder / f"pred_{alpha}.npy", (prediction * scale + mean).cpu().numpy())


if __name__ == "__main__":
    parser = utils.make_parser()
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--stage", choices=["prepare", "fit"], required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    utils.set_seed()
    output = args.output_dir / "kernel"
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(args, output)
    else:
        fit(output, args.device)
