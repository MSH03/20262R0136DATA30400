import numpy as np

import late
import utils


TEMPERATURE = 0.15
REVERSE_WEIGHT = 0.5


def edge_weights(scores):
    # 점수가 높은 질문과 상품일수록 더 강하게 연결
    return np.exp((scores - 1) / TEMPERATURE)


def product_degrees(candidates, scores, num_products):
    # 여러 질문에서 같은 상품이 후보로 나왔으면 그 상품의 가중치를 전부 더함
    degree = np.zeros(num_products)
    for items, weights in zip(candidates, edge_weights(scores)):
        degree[items] += weights
    return degree


def rerank(scores, degree):
    # 여러 질문에 두루 잘 맞는 상품보다 이 질문에 특히 잘 맞는 상품을 우대
    penalty = TEMPERATURE * np.log(degree)
    return scores - REVERSE_WEIGHT * penalty


def main():
    args = utils.parse_args()
    utils.set_seed()
    root = args.output_dir
    output = root / "bipartite"
    output.mkdir(parents=True, exist_ok=True)
    catalog, labeled, test = utils.load_data(args.data_dir)
    item_ids = [item["item_id"] for item in catalog]
    products = np.load(root / "ltr" / "dense" / "products.npy")

    # 테스트 질문과 각 질문의 후보 100개만 가지고 상품별 가중치 합을 구함
    candidates, scores = late.blend(root, "test", products, "aspect", 0.75)
    degree = product_degrees(candidates, scores, len(catalog))
    adjusted = rerank(scores, degree[candidates])
    predictions = utils.rank_candidates(test, candidates, adjusted, item_ids, 10)
    utils.write_submission(predictions, output / f"{args.student_id}_final.csv")

    validation = utils.split_by_product(labeled, output / "split.csv")
    candidates, scores = late.blend(root, "validation", products, "aspect", 0.75)
    # 검증 질문은 그래프에 없으니 자기 점수를 한 번씩 더해서 비교
    val_degree = degree[candidates] + edge_weights(scores)
    adjusted = rerank(scores, val_degree)
    predictions = utils.rank_candidates(validation, candidates, adjusted, item_ids, 50)
    utils.save_validation(predictions, output, temperature=TEMPERATURE,
                          reverse_weight=REVERSE_WEIGHT, reference_queries=len(test))


if __name__ == "__main__":
    main()
