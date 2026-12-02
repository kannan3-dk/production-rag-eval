import json
import pandas as pd
from tqdm import tqdm

from src.config import settings
from src.pipeline import RAGPipeline
from src.retriever import RetrievalMode
from eval.metrics import (
    compute_recall_at_k,
    compute_mrr_at_k,
    judge_faithfulness,
)

MODES: list[RetrievalMode] = [
    "dense_only",
    "sparse_only",
    "hybrid_no_rerank",
    "hybrid_rerank",
]


def run_ablation() -> None:
    eval_file = settings.eval_dir / "eval_questions.json"

    with open(eval_file, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    pipeline = RAGPipeline()
    summary_rows = []

    for mode in MODES:
        print(f"\n=== Evaluating Mode: {mode} ===")

        recalls = []
        mrrs = []
        faithfulness_scores = []
        refusal_accs = []
        latencies = []

        for item in tqdm(dataset):
            out = pipeline.query(
                item["question"],
                mode=mode,
                bypass_cache=True
            )

            retrieved_ids = [
                c["chunk_id"]
                for c in out["retrieved_chunks"]
            ]

            contexts = [
                c["text"]
                for c in out["retrieved_chunks"]
            ]

            if item["expected_refusal"]:
                refusal_accs.append(
                    1.0 if out["refused"] else 0.0
                )
            else:
                recalls.append(
                    compute_recall_at_k(
                        retrieved_ids,
                        item["gold_chunk_ids"]
                    )
                )

                mrrs.append(
                    compute_mrr_at_k(
                        retrieved_ids,
                        item["gold_chunk_ids"]
                    )
                )

                f_res = judge_faithfulness(
                    item["question"],
                    out["answer"],
                    contexts
                )

                faithfulness_scores.append(
                    f_res["faithful"]
                )

            latencies.append(
                out["latency_ms"]["total"]
            )

        summary_rows.append({
            "Configuration": mode,
            "Recall@5 (%)":
                round(
                    sum(recalls)
                    / max(1, len(recalls))
                    * 100,
                    1
                ),
            "MRR@5 (%)":
                round(
                    sum(mrrs)
                    / max(1, len(mrrs))
                    * 100,
                    1
                ),
            "Faithfulness (%)":
                round(
                    sum(faithfulness_scores)
                    / max(1, len(faithfulness_scores))
                    * 100,
                    1
                ),
            "Refusal Acc (%)":
                round(
                    sum(refusal_accs)
                    / max(1, len(refusal_accs))
                    * 100,
                    1
                ),
            "Avg Latency (ms)":
                round(
                    sum(latencies)
                    / max(1, len(latencies)),
                    0
                ),
        })

    df = pd.DataFrame(summary_rows)

    print("\n================ ABLATION RESULTS ================")
    print(df.to_markdown(index=False))

    df.to_csv(
        settings.eval_dir / "ablation_results.csv",
        index=False
    )

    with open(
        settings.eval_dir / "ablation_results.md",
        "w",
        encoding="utf-8"
    ) as f:
        f.write("# RAG Ablation Study Results\n\n")
        f.write(df.to_markdown(index=False))


if __name__ == "__main__":
    run_ablation()