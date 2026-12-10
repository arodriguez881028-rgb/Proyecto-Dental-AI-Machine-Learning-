
import json

from pathlib import Path
from unittest.mock import patch
from collections import Counter

import rag_app

from evaluation_dataset import EVALUATION_DATASET
from evaluate_retrieval import evaluate_question, summarize


# ============================================================
# 1. CONFIGURACION
# ============================================================

DB_PATH = Path("data/indice_v2.sqlite3")
OUTPUT_PATH = Path("data/experimentos_diversidad.json")

ORIGINAL_HYBRID = rag_app.hybrid_retrieve
ORIGINAL_RERANK = rag_app.rerank_passages


# ============================================================
# 2. SELECCION DIVERSIFICADA
# ============================================================

def diversify_passages(
    passages,
    top_k=5,
    max_per_page=1,
):

    selected = []
    page_counts = Counter()

    for passage in passages:

        key = (
            passage["source"],
            passage["page"],
        )

        if page_counts[key] >= max_per_page:
            continue

        selected.append(passage.copy())
        page_counts[key] += 1

        if len(selected) >= top_k:
            break

    for rank, passage in enumerate(selected, start=1):
        passage["ref"] = f"F{rank}"

    return selected


# ============================================================
# 3. RECUPERADOR EXPERIMENTAL
# ============================================================

def create_hybrid(candidate_k):

    def experimental_hybrid(*args, **kwargs):

        kwargs["candidate_k"] = candidate_k

        return ORIGINAL_HYBRID(
            *args,
            **kwargs,
        )

    return experimental_hybrid


# ============================================================
# 4. RERANKING EXPERIMENTAL
# ============================================================

def create_reranker(max_per_page):

    def experimental_rerank(
        passages,
        classification,
        top_k=5,
        question="",
    ):

        ranked = ORIGINAL_RERANK(
            passages=passages,
            classification=classification,
            top_k=len(passages),
            question=question,
        )

        if max_per_page is None:
            return ranked[:top_k]

        return diversify_passages(
            passages=ranked,
            top_k=top_k,
            max_per_page=max_per_page,
        )

    return experimental_rerank


# ============================================================
# 5. CONFIGURACIONES EXPERIMENTALES
# ============================================================

EXPERIMENTS = [

    {
        "name": "D0_baseline",
        "candidate_k": 20,
        "max_per_page": None,
    },

    {
        "name": "D1_diversity_1",
        "candidate_k": 20,
        "max_per_page": 1,
    },

    {
        "name": "D2_diversity_2",
        "candidate_k": 20,
        "max_per_page": 2,
    },

    {
        "name": "D3_candidates_40",
        "candidate_k": 40,
        "max_per_page": None,
    },

    {
        "name": "D4_candidates_40_diversity_1",
        "candidate_k": 40,
        "max_per_page": 1,
    },

    {
        "name": "D5_candidates_40_diversity_2",
        "candidate_k": 40,
        "max_per_page": 2,
    },
]


# ============================================================
# 6. EJECUCION DEL EXPERIMENTO
# ============================================================

def run_experiment(config):

    results = []

    hybrid = create_hybrid(config["candidate_k"])
    reranker = create_reranker(config["max_per_page"])

    with patch.object(
        rag_app,
        "hybrid_retrieve",
        hybrid,
    ), patch.object(
        rag_app,
        "rerank_passages",
        reranker,
    ):

        # Calentamiento del modelo

        evaluate_question(
            EVALUATION_DATASET[0],
            DB_PATH,
        )

        # Evaluacion

        for example in EVALUATION_DATASET:

            result = evaluate_question(
                example,
                DB_PATH,
            )

            pages = {
                (p["source"], p["page"])
                for p in result["passages"]
            }

            result["unique_pages"] = len(pages)

            results.append(result)

    summary = summarize(results)

    retrieval_results = [
        r for r in results
        if r["metrics"] is not None
    ]

    summary["mean_unique_pages_at_5"] = (
        sum(
            r["unique_pages"]
            for r in retrieval_results
        )
        / len(retrieval_results)
    )

    return {
        "configuration": config,
        "summary": summary,
        "results": results,
    }


# ============================================================
# 7. MOSTRAR RESULTADOS
# ============================================================

def print_results(name, experiment):

    print("\n" + "=" * 70)
    print("EXPERIMENTO:", name)
    print("=" * 70)

    for metric, value in experiment["summary"].items():

        print(metric, ":", round(value, 4))

    print("\nRESULTADOS POR PREGUNTA")

    for result in experiment["results"]:

        print(
            "\n",
            result["id"],
            "|",
            result["question"],
        )

        print("ESTADO:", result["actual_status"])
        print("PAGINAS UNICAS:", result["unique_pages"])

        if result["metrics"] is not None:

            print(
                "RECALL:",
                round(
                    result["metrics"]["recall_page_at_5"],
                    4,
                )
            )

            print(
                "MRR:",
                round(
                    result["metrics"]["reciprocal_rank"],
                    4,
                )
            )

        for passage in result["passages"]:

            print(
                "F" + str(passage["rank"]),
                "|",
                passage["source"],
                "| PAGINA:",
                passage["page"],
                "| SCORE:",
                round(passage["rerank_score"], 4),
            )


# ============================================================
# 8. PROGRAMA PRINCIPAL
# ============================================================

def main():

    if not DB_PATH.is_file():
        raise FileNotFoundError(DB_PATH)

    all_results = {}

    for config in EXPERIMENTS:

        name = config["name"]

        print(
            "\nINICIANDO:",
            name,
            flush=True,
        )

        result = run_experiment(config)

        all_results[name] = result

        print_results(name, result)

    baseline = all_results["D0_baseline"]["summary"]

    print("\n" + "=" * 70)
    print("COMPARACION GLOBAL")
    print("=" * 70)

    for name, result in all_results.items():

        print("\n", name)

        for metric, value in result["summary"].items():

            difference = value - baseline[metric]

            print(
                metric,
                "| VALOR:",
                round(value, 4),
                "| DIFERENCIA:",
                round(difference, 4),
            )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            all_results,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\nARCHIVO GENERADO:", OUTPUT_PATH)


if __name__ == "__main__":

    main()

