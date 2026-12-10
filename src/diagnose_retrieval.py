
import json
import sqlite3

from pathlib import Path

from rag_app import (
    embed_texts,
    load_metadata,
    filter_source,
    _cosine,
)

from query_utils import (
    classify_query,
    rewrite_query,
)

from hybrid_utils import (
    lexical_search,
    reciprocal_rank_fusion,
    passage_key,
    build_fts_query,
)

from rerank_utils import rerank_passages


DATABASES = {
    "V1": Path("data/indice.sqlite3"),
    "V2": Path("data/indice_v2.sqlite3"),
}

CANDIDATE_K = 20

TARGET_QUERIES = [
    {
        "question": (
            "Avulsion de un diente temporal en niños"
        ),
        "source": (
            "Spanish-IADT-guidelines-FULL-new-REV-2.pdf"
        ),
        "pages": [79],
    },
    {
        "question": (
            "Indicaciones de antibioticos en odontopediatria"
        ),
        "source": "bp_antibiotictherapy-2.pdf",
        "pages": [2, 3],
    },
]


# ============================================================
# 1. RECUPERAR CORPUS FILTRADO
# ============================================================

def load_passages(db, classification, query_vector):

    metadata = load_metadata(db)

    with sqlite3.connect(
        f"file:{db.resolve()}?mode=ro",
        uri=True
    ) as conn:

        rows = conn.execute("""
            SELECT source, page, text, vector
            FROM chunks
            ORDER BY id
        """).fetchall()

    passages = []

    for source, page, text, raw_vector in rows:

        if not filter_source(
            source=source,
            metadata=metadata,
            topic=classification["topics"],
            population=classification["population"],
            dentition=classification["dentition"],
            clinical_scope=classification["clinical_scope"],
        ):
            continue

        vector = json.loads(raw_vector)

        passages.append({
            "source": source,
            "page": page,
            "text": text,
            "score": _cosine(query_vector, vector),
            "metadata": metadata[source],
        })

    return passages


# ============================================================
# 2. DIAGNOSTICAR UNA CONSULTA
# ============================================================

def diagnose(example, db, classification, query_vector):

    question = example["question"]

    passages = load_passages(
        db,
        classification,
        query_vector,
    )

    # Ranking vectorial completo

    vector_results = sorted(
        passages,
        key=lambda p: p["score"],
        reverse=True,
    )

    vector_ranks = {
        passage_key(p): rank
        for rank, p in enumerate(
            vector_results, start=1
        )
    }

    # Ranking lexico completo

    lexical_results = lexical_search(
        passages=passages,
        question=question,
        top_k=len(passages),
    )

    lexical_ranks = {
        passage_key(p): rank
        for rank, p in enumerate(
            lexical_results, start=1
        )
    }

    # Simular recuperacion hibrida actual

    combined = reciprocal_rank_fusion(
        vector_results=vector_results[:CANDIDATE_K],
        lexical_results=lexical_results[:CANDIDATE_K],
        top_k=CANDIDATE_K * 2,
        k=60,
    )

    for passage in combined:

        passage["rrf_normalized"] = (
            passage["rrf_score"] / (2 / 61)
        )

        passage["hybrid_score"] = (
            passage["score"]
            + 0.10 * passage["rrf_normalized"]
        )

    # Reranking de todos los candidatos fusionados

    ranked = rerank_passages(
        passages=combined,
        classification=classification,
        top_k=len(combined),
        question=question,
    )

    final_ranks = {
        passage_key(p): rank
        for rank, p in enumerate(
            ranked, start=1
        )
    }

    final_items = {
        passage_key(p): p
        for p in ranked
    }

    print("CANDIDATOS FILTRADOS:", len(passages))
    print("COINCIDENCIAS BM25:", len(lexical_results))
    print("CANDIDATOS RRF:", len(combined))

    print("\nTOP 5 FINAL:")

    for rank, passage in enumerate(
        ranked[:5], start=1
    ):

        print(
            rank,
            "|",
            passage["source"],
            "| PAGINA:",
            passage["page"],
            "| SCORE:",
            round(passage["rerank_score"], 4),
        )

    # Localizar todos los fragmentos relevantes

    relevant_passages = [
        p for p in vector_results
        if p["source"] == example["source"]
        and p["page"] in example["pages"]
    ]

    print(
        "\nFRAGMENTOS EN PAGINAS OBJETIVO:",
        len(relevant_passages)
    )

    for passage in relevant_passages:

        key = passage_key(passage)

        vrank = vector_ranks.get(key)
        lrank = lexical_ranks.get(key)
        frank = final_ranks.get(key)

        final = final_items.get(key)

        # Clasificar el fragmento aunque no llegue a RRF

        inspected = rerank_passages(
            passages=[passage],
            classification=classification,
            top_k=1,
            question=question,
        )[0]

        print("\n" + "-" * 70)

        print("DOCUMENTO:", passage["source"])
        print("PAGINA:", passage["page"])
        print("LONGITUD:", len(passage["text"]))

        print("RANK VECTORIAL:", vrank)
        print("RANK BM25:", lrank)
        print("RANK FINAL:", frank)

        print("COSENO:", round(passage["score"], 4))

        print(
            "TIPO:",
            inspected["chunk_metadata"]["content_type"]
        )

        print(
            "DENTICION:",
            inspected["chunk_metadata"]["dentition"]
        )

        print(
            "AJUSTE CONTENIDO:",
            inspected["content_adjustment"]
        )

        print(
            "AJUSTE DENTICION:",
            inspected["dentition_adjustment"]
        )

        print(
            "AJUSTE INTENCION:",
            inspected["intent_adjustment"]
        )

        print(
            "MOTIVOS:",
            inspected["intent_reasons"]
        )

        if final is not None:

            print(
                "HYBRID SCORE:",
                round(final["hybrid_score"], 4)
            )

            print(
                "RERANK SCORE:",
                round(final["rerank_score"], 4)
            )

        else:

            print(
                "FUERA DEL CONJUNTO DE CANDIDATOS RRF"
            )

        print("\nTEXTO COMPLETO:\n")
        print(passage["text"])


# ============================================================
# 3. COMPARAR V1 Y V2
# ============================================================

def main():

    for db in DATABASES.values():
        if not db.is_file():
            raise FileNotFoundError(db)

    for example in TARGET_QUERIES:

        question = example["question"]

        classification = classify_query(question)

        rewritten = rewrite_query(
            question,
            classification,
        )

        query_vector = embed_texts(
            [rewritten],
            is_query=True,
        )[0]

        print("\n" + "=" * 70)
        print("PREGUNTA:", question)
        print("CLASIFICACION:", classification)
        print("REFORMULACION:", rewritten)
        print("CONSULTA FTS:", build_fts_query(question))

        for version, db in DATABASES.items():

            print("\n" + "=" * 70)
            print("VERSION:", version)
            print("=" * 70)

            diagnose(
                example,
                db,
                classification,
                query_vector,
            )


if __name__ == "__main__":
    main()
