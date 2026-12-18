import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

import bge
import utils


@torch.inference_mode()
def predict(root, output, limit):
    data = root / "wide"
    output.mkdir(parents=True, exist_ok=True)
    model = AutoModelForSequenceClassification.from_pretrained(root / "bge15/checkpoint")
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    products = bge.read_tokens(data / "products.npz")
    queries = bge.read_tokens(data / "test_tokens.npz")
    items = np.load(data / "test.npz")["items"]
    scores = np.empty((len(queries), limit), dtype=np.float32)

    # 검증과 같은 순서로 묶고, 중간에 끊기면 마지막 200문제부터 이어서 계산
    left = 0
    for right in [50, 100, 150, 300]:
        if right > limit:
            break
        for start in range(0, len(queries), 200):
            end = min(start + 200, len(queries))
            path = output / f"part_{right}_{start}.npy"
            if path.exists():
                scores[start:end, left:right] = np.load(path)
            else:
                for i in range(start, end):
                    for j in range(left, right, 16):
                        stop = min(j + 16, right)
                        values = bge.score(model, queries[i], products, items[i, j:stop])
                        scores[i, j:stop] = values.cpu().numpy()
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, scores[start:end, left:right])
                tmp.replace(path)
            print(f"Top {right}  {end}/{len(queries)}", flush=True)
        np.save(output / f"test_{right}.npy", scores[:, :right])
        left = right


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, choices=[50, 100, 150, 300], default=100)
    args = parser.parse_args()
    utils.set_seed()
    predict(args.root, args.output_dir, args.limit)
