
import json
import time
import math

from pathlib import Path
from statistics import mean

from rag_app import smart_retrieve
from evaluation_dataset import EVALUATION_DATASET


DATABASES = {
    "V1": Path("data/indice.sqlite3"),
    "V2": Path("data/indice_v2.sqlite3"),
}

TOP_K = 5


# ============================================================
# 1. PAGINAS RELEVANTES
# ============================================================

def get_relevant_pages(example):

    return {
        (source, page)
        for source, pages in example["relevant_pages"].items()
        for page in pages
    }


# ============================================================
# 2. METRICAS DE RECUPERACION
# ============================================================

def calculate_metrics(passages, relevant_pages):

    # Cada pagina relevante aporta credito una sola vez

    seen = set()
    relevance = []

    for passage in passages[:TOP_K]:

        key = (
            passage["source"],
            passage["page"]
        )

        hit = (
            key in relevant_pages
            and key not in seen
        )

        relevance.append(int(hit))
        seen.add(key)

    hits = sum(relevance)

    precision = hits / TOP_K

    recall = (
        hits / len(relevant_pages)
        if relevant_pages
        else 0.0
    )

    hit_rate = float(hits > 0)

    reciprocal_rank = next(
        (
            1 / rank
            for rank, value in enumerate(
                relevance, start=1
            )
            if value
        ),
        0.0
    )

    dcg = sum(
        value / math.log2(rank + 1)
        for rank, value in enumerate(
            relevance, start=1
        )
    )

    ideal_hits = min(
        len(relevant_pages),
        TOP_K
    )

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    ndcg = dcg / idcg if idcg else 0.0

    return {
        "precision_page_at_5": precision,
        "recall_page_at_5": recall,
        "hit_rate_at_5": hit_rate,
        "reciprocal_rank": reciprocal_rank,
        "ndcg_page_at_5": ndcg,
    }


# ============================================================
# 3. EVALUAR UNA CONSULTA
# ============================================================

def evaluate_question(example, db):

    start = time.perf_counter()

    result = smart_retrieve(
        example["question"],
        db
    )

    latency = time.perf_counter() - start

    status_ok = (
        result["status"]
        == example["expected_status"]
    )

    passages = result["passages"]

    metrics = None

    if example["relevant_pages"]:

        metrics = calculate_metrics(
            passages,
            get_relevant_pages(example)
        )

    return {
        "id": example["id"],
        "question": example["question"],
        "topic": example["topic"],
        "expected_status": example["expected_status"],
        "actual_status": result["status"],
        "status_ok": status_ok,
        "latency_seconds": latency,
        "metrics": metrics,
        "passages": [
            {
                "rank": rank,
                "source": passage["source"],
                "page": passage["page"],
                "score": passage.get("score"),
                "rerank_score": passage.get("rerank_score"),
                "text": passage["text"],
            }
            for rank, passage in enumerate(
                passages, start=1
            )
        ],
    }


# ============================================================
# 4. RESUMEN GLOBAL
# ============================================================

def summarize(results):

    retrieval_results = [
        result
        for result in results
        if result["metrics"] is not None
    ]

    control_results = [
        result
        for result in results
        if result["metrics"] is None
    ]

    metric_names = [
        "precision_page_at_5",
        "recall_page_at_5",
        "hit_rate_at_5",
        "reciprocal_rank",
        "ndcg_page_at_5",
    ]

    summary = {}

    for metric in metric_names:

        summary[metric] = mean(
            result["metrics"][metric]
            for result in retrieval_results
        )

    summary["status_accuracy"] = mean(
        result["status_ok"]
        for result in results
    )

    summary["control_accuracy"] = mean(
        result["status_ok"]
        and not result["passages"]
        for result in control_results
    )

    summary["mean_retrieval_latency_seconds"] = mean(
        result["latency_seconds"]
        for result in retrieval_results
    )

    return summary


# ============================================================
# 5. EVALUACION COMPARATIVA
# ============================================================

def main():

    for db in DATABASES.values():

        if not db.is_file():

            raise FileNotFoundError(db)

    all_results = {
        version: []
        for version in DATABASES
    }

    # Calentamiento del modelo

    for db in DATABASES.values():

        smart_retrieve(
            "Protocolo caries profunda",
            db
        )

    # Alternar el orden de evaluacion

    for number, example in enumerate(
        EVALUATION_DATASET
    ):

        versions = list(DATABASES)

        if number % 2:
            versions.reverse()

        print("\n" + "=" * 70)
        print("PREGUNTA:", example["question"])

        for version in versions:

            result = evaluate_question(
                example,
                DATABASES[version]
            )

            all_results[version].append(result)

            print("\nVERSION:", version)
            print("ESTADO:", result["actual_status"])
            print("ESTADO CORRECTO:", result["status_ok"])
            print(
                "LATENCIA:",
                round(result["latency_seconds"], 3)
            )

            print("METRICAS:", result["metrics"])

            for passage in result["passages"]:

                print(
                    "F" + str(passage["rank"]),
                    "|",
                    passage["source"],
                    "| Pagina:",
                    passage["page"],
                    "| Score:",
                    round(
                        passage["rerank_score"], 4
                    )
                )

    summaries = {
        version: summarize(results)
        for version, results in all_results.items()
    }

    print("\n" + "=" * 70)
    print("COMPARACION GLOBAL")
    print("=" * 70)

    for metric in summaries["V1"]:

        v1 = summaries["V1"][metric]
        v2 = summaries["V2"][metric]

        print(
            metric,
            "| V1:", round(v1, 4),
            "| V2:", round(v2, 4),
            "| Diferencia:", round(v2 - v1, 4)
        )

    output = Path(
        "data/evaluacion_v1_v2.json"
    )

    with open(
        output,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "summaries": summaries,
                "results": all_results,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\nARCHIVO GENERADO:", output)


if __name__ == "__main__":

    main()
