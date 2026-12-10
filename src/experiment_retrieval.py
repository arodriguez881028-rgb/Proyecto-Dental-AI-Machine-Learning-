
import re
import json

from pathlib import Path
from copy import deepcopy
from unittest.mock import patch

import rerank_utils
import hybrid_utils

from query_utils import normalize_text
from document_utils import classify_chunk

from evaluation_dataset import EVALUATION_DATASET

from evaluate_retrieval import (
    evaluate_question,
    summarize,
)


# ============================================================
# 1. CONFIGURACION
# ============================================================

DB_PATH = Path("data/indice_v2.sqlite3")

OUTPUT_PATH = Path(
    "data/experimentos_retrieval.json"
)


# ============================================================
# 2. CLASIFICADOR EXPERIMENTAL DE DENTICION
# ============================================================

TEMPORARY_TERMS = [
    "denticion temporal",
    "denticion primaria",
    "dientes temporales",
    "diente temporal",
    "diente primario",
    "dientes primarios",
    "diente deciduo",
    "dientes deciduos",
    "denticion decidua",
    "diente de leche",
    "dientes de leche",
    "primary dentition",
    "primary teeth",
    "primary tooth",
    "deciduous teeth",
    "deciduous tooth",
]

PERMANENT_TERMS = [
    "denticion permanente",
    "diente permanente",
    "dientes permanentes",
    "permanent teeth",
    "permanent tooth",
    "permanent dentition",
]


def contains_term(text, terms):

    return any(
        re.search(
            r"\b" + re.escape(term) + r"\b",
            text,
        )
        for term in terms
    )


def classify_chunk_experimental(text):

    result = classify_chunk(text).copy()

    normalized = normalize_text(text)

    normalized = re.sub(
        r"\s+",
        " ",
        normalized,
    )

    temporary = contains_term(
        normalized,
        TEMPORARY_TERMS,
    )

    permanent = contains_term(
        normalized,
        PERMANENT_TERMS,
    )

    if temporary and permanent:

        result["dentition"] = (
            "mixta_o_comparativa"
        )

    elif temporary:

        result["dentition"] = "temporal"

    elif permanent:

        result["dentition"] = "permanente"

    else:

        result["dentition"] = None

    return result


# ============================================================
# 3. EXPANSION LEXICA EXPERIMENTAL
# ============================================================

def expanded_concepts():

    concepts = deepcopy(
        hybrid_utils.CONCEPTS
    )

    additional_terms = {
        "temporal": [
            "primarias",
            "deciduo",
            "deciduos",
            "decidua",
            "deciduas",
        ],

        "indicaciones": [
            "recommended",
            "recommendation",
            "recommendations",
            "should be prescribed",
            "should be managed",
            "may require",
            "should not be treated",
            "not indicated",
            "contraindicated",
            "se recomienda",
            "recomendaciones",
            "contraindicaciones",
            "no indicado",
        ],
    }

    for concept, terms in additional_terms.items():

        concepts[concept] = list(
            dict.fromkeys(
                concepts[concept] + terms
            )
        )

    return concepts


# ============================================================
# 4. DEFINICION DE EXPERIMENTOS
# ============================================================

EXPERIMENTS = [
    {
        "name": "E0_baseline",
        "dentition": False,
        "lexical": False,
    },
    {
        "name": "E1_dentition",
        "dentition": True,
        "lexical": False,
    },
    {
        "name": "E2_lexical",
        "dentition": False,
        "lexical": True,
    },
    {
        "name": "E3_combined",
        "dentition": True,
        "lexical": True,
    },
]


# ============================================================
# 5. EJECUTAR UN EXPERIMENTO
# ============================================================

def run_experiment(experiment):

    classifier = (
        classify_chunk_experimental
        if experiment["dentition"]
        else classify_chunk
    )

    concepts = (
        expanded_concepts()
        if experiment["lexical"]
        else deepcopy(hybrid_utils.CONCEPTS)
    )

    results = []

    with patch.object(
        rerank_utils,
        "classify_chunk",
        classifier,
    ), patch.object(
        hybrid_utils,
        "CONCEPTS",
        concepts,
    ):

        # Calentamiento del modelo

        evaluate_question(
            EVALUATION_DATASET[0],
            DB_PATH,
        )

        for example in EVALUATION_DATASET:

            result = evaluate_question(
                example,
                DB_PATH,
            )

            results.append(result)

    return {
        "configuration": experiment,
        "summary": summarize(results),
        "results": results,
    }


# ============================================================
# 6. MOSTRAR RESULTADOS
# ============================================================

def print_experiment(name, experiment):

    print("\n" + "=" * 70)
    print("EXPERIMENTO:", name)
    print("=" * 70)

    for metric, value in (
        experiment["summary"].items()
    ):

        print(
            metric,
            ":",
            round(value, 4)
        )

    print("\nRESULTADOS POR PREGUNTA:")

    for result in experiment["results"]:

        metrics = result["metrics"]

        print(
            "\n",
            result["id"],
            "|",
            result["question"],
        )

        print(
            "ESTADO:",
            result["actual_status"]
        )

        if metrics is not None:

            print(
                "RECALL:",
                round(
                    metrics["recall_page_at_5"],
                    4,
                )
            )

            print(
                "RECIPROCAL RANK:",
                round(
                    metrics["reciprocal_rank"],
                    4,
                )
            )

        for passage in result["passages"]:

            score = passage.get(
                "rerank_score"
            )

            print(
                "F" + str(passage["rank"]),
                "|",
                passage["source"],
                "| PAGINA:",
                passage["page"],
                "| SCORE:",
                round(score, 4)
                if score is not None
                else None,
            )


# ============================================================
# 7. COMPARACION GLOBAL
# ============================================================

def main():

    if not DB_PATH.is_file():

        raise FileNotFoundError(DB_PATH)

    all_results = {}

    for experiment in EXPERIMENTS:

        name = experiment["name"]

        result = run_experiment(
            experiment
        )

        all_results[name] = result

        print_experiment(
            name,
            result
        )

    print("\n" + "=" * 70)
    print("COMPARACION GLOBAL")
    print("=" * 70)

    baseline = all_results[
        "E0_baseline"
    ]["summary"]

    for name, result in all_results.items():

        print("\n", name)

        for metric, value in (
            result["summary"].items()
        ):

            difference = (
                value - baseline[metric]
            )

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

    print(
        "\nARCHIVO GENERADO:",
        OUTPUT_PATH
    )


if __name__ == "__main__":

    main()
