import json
import sqlite3

from pathlib import Path
from typing import Any

from hybrid_utils import (
    lexical_search,
    reciprocal_rank_fusion,
)


STORED_FIELDS = (
    "chunk_number",
    "start_char",
    "end_char",
    "length",
    "section",
    "content_type",
    "dentition",
    "possible_table",
    "verification_status",
    "metadata",
)


def hybrid_retrieve(
    question: str,
    rewritten_question: str,
    db_path: Path,
    classification: dict,
    candidate_k: int = 20,
) -> list[dict[str, Any]]:

    from rag_app import (
        load_metadata,
        filter_source,
        embed_texts,
        _cosine,
    )

    # 1. Cargar metadatos documentales

    metadata = load_metadata(db_path)

    # 2. Detectar esquema SQLite V1 o V2

    uri = Path(db_path).resolve().as_uri() + "?mode=ro"

    connection = sqlite3.connect(uri, uri=True)

    try:
        connection.row_factory = sqlite3.Row

        columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(chunks)"
            )
        }

        required = (
            "id",
            "source",
            "page",
            "text",
            "vector",
        )

        if not set(required).issubset(columns):
            raise ValueError(
                "Esquema de chunks incompatible"
            )

        extra = [
            field
            for field in STORED_FIELDS
            if field in columns
        ]

        fields = ", ".join((*required, *extra))

        rows = connection.execute(
            f"""
            SELECT {fields}
            FROM chunks
            ORDER BY id
            """
        ).fetchall()

    finally:
        connection.close()

    # 3. Aplicar filtros documentales

    filtered_rows = [
        row
        for row in rows
        if filter_source(
            source=row["source"],
            metadata=metadata,
            topic=classification["topics"],
            population=classification["population"],
            dentition=classification["dentition"],
            clinical_scope=classification["clinical_scope"],
        )
    ]

    if not filtered_rows:
        return []

    # 4. Generar embedding de la consulta

    query_vector = embed_texts(
        [rewritten_question],
        is_query=True,
    )[0]

    # 5. Calcular similitud y enriquecer fragmentos

    passages = []

    for row in filtered_rows:

        source = row["source"]

        document_vector = json.loads(row["vector"])

        score = _cosine(
            query_vector,
            document_vector,
        )

        stored = {
            field: row[field]
            for field in extra
            if field != "metadata"
        }

        table_flag = stored.get("possible_table")

        stored["possible_table"] = (
            bool(table_flag)
            if table_flag in (0, 1)
            else None
        )

        if "metadata" in extra:

            raw = row["metadata"]

            stored["index_metadata"] = (
                json.loads(raw)
                if raw is not None
                else None
            )

        passages.append({
            "source": source,
            "page": row["page"],
            "text": row["text"],
            "score": score,

            # Metadatos documentales
            "metadata": metadata[source],

            # Identificador original de SQLite
            "chunk_id": row["id"],

            # Metadatos persistidos del fragmento
            "stored_chunk_metadata": stored,

            # Compatibilidad con evidence_utils.py
            "possible_table": stored["possible_table"],
        })

    # 6. Ranking vectorial

    vector_results = sorted(
        passages,
        key=lambda item: item["score"],
        reverse=True,
    )[:candidate_k]

    # 7. Ranking léxico

    lexical_results = lexical_search(
        passages=passages,
        question=question,
        top_k=candidate_k,
    )

    # 8. Fusionar rankings mediante RRF

    rrf_k = 60

    combined = reciprocal_rank_fusion(
        vector_results=vector_results,
        lexical_results=lexical_results,
        top_k=candidate_k * 2,
        k=rrf_k,
    )

    # 9. Normalizar puntuaciones RRF

    max_rrf = 2 / (rrf_k + 1)

    for passage in combined:

        normalized_rrf = (
            passage["rrf_score"] / max_rrf
        )

        passage["rrf_normalized"] = normalized_rrf

        passage["hybrid_score"] = (
            passage["score"]
            + 0.10 * normalized_rrf
        )

        passage["retrieval_method"] = (
            "hybrid"
            if (
                passage.get("vector_rank") is not None
                and passage.get("lexical_rank") is not None
            )
            else "vector"
            if passage.get("vector_rank") is not None
            else "lexical"
        )

    return combined