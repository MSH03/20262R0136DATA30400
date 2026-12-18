import numpy as np
import torch

import dense
import utils


@torch.inference_mode()
def main():
    args = utils.parse_args()
    utils.set_seed()
    folder = args.output_dir / "views"
    folder.mkdir(parents=True, exist_ok=True)
    catalog, labeled, test = utils.load_data(args.data_dir)
    train, validation = utils.training_split(labeled, folder / "split.csv")
    tokenizer, model = dense.load_encoder()
    model.eval()

    # 상품 설명과 별도로 제목만 읽었을 때의 유사도도 계산
    titles = ["passage: " + item["title"] + " " + (item["store"] or "") for item in catalog]
    vectors = dense.encode(titles, tokenizer, model)
    np.save(folder / "titles.npy", vectors.cpu().numpy())

    for name, rows in [("train", train), ("validation", validation), ("test", test)]:
        print(name, flush=True)
        # 리뷰별로 따로 읽어서 다섯 개 중 몇 개가 같은 상품을 가리키는지 비교
        texts = ["query: " + (review["text"] or "") for row in rows for review in row["reviews"]]
        vectors = dense.encode(texts, tokenizer, model)
        np.save(folder / f"{name}.npy", vectors.cpu().numpy().reshape(len(rows), 5, -1))


if __name__ == "__main__":
    main()
