
import re
import sqlite3

from query_utils import normalize_text


# ============================================================
# 1. DICCIONARIO DE EQUIVALENCIAS BILINGUES
# ============================================================

CONCEPTS = {
    "caries": [
        "caries",
        "carious",
    ],
    "profundidad": [
        "profunda",
        "profundas",
        "deep",
    ],
    "avulsion": [
        "avulsion",
        "avulsionado",
        "avulsionados",
        "avulsed",
    ],
    "temporal": [
        "temporal",
        "temporales",
        "primaria",
        "primarios",
        "primario",
        "primary",
        "deciduous",
    ],
    "permanente": [
        "permanente",
        "permanentes",
        "permanent",
    ],
    "antibioterapia": [
        "antibiotico",
        "antibioticos",
        "antibioterapia",
        "antibiotic",
        "antibiotics",
        "antimicrobial",
    ],
    "pediatria": [
        "odontopediatria",
        "pediatria",
        "pediatrica",
        "pediatricos",
        "nino",
        "ninos",
        "pediatric",
        "paediatric",
        "children",
        "child",
    ],
    "indicaciones": [
        "indicacion",
        "indicaciones",
        "indicado",
        "indicados",
        "indications",
        "indicated",
    ],
    "terceros_molares": [
        "tercer molar",
        "terceros molares",
        "muela del juicio",
        "muelas del juicio",
        "third molar",
        "third molars",
        "3m",
        "3ms",
    ],
    "extraccion": [
        "extraccion",
        "exodoncia",
        "extraction",
        "extractions",
    ],
    "selectiva": [
        "selectiva",
        "selectivo",
        "selective",
    ],
    "remocion": [
        "remocion",
        "eliminacion",
        "excavacion",
        "removal",
        "excavation",
    ],
    "no_profunda": [
        "superficial",
        "no profunda",
        "no profundas",
        "shallow",
        "initial caries",
        "early caries",
        "non-deep",
    ],
}


STOPWORDS = {
    "el", "la", "los", "las",
    "un", "una", "unos", "unas",
    "de", "del", "en", "con",
    "por", "para", "sobre",
    "que", "como", "cuando",
    "cual", "cuales", "es",
    "son", "se", "y", "o",
    "the", "of", "a", "an",
    "for", "and", "in",
    "protocolo", "tratamiento",
    "diente", "dientes",
    "denticion", "dental",
}


# ============================================================
# 2. CONSTRUIR CONSULTAS FTS5
# ============================================================

def build_fts_query(question: str) -> str:

    normalized = normalize_text(question)

    normalized = re.sub(
        r"\s+",
        " ",
        normalized
    ).strip()

    groups = []
    remaining = normalized

    # Detectar primero la negacion de profundidad

    non_deep = bool(
        re.search(
            r"\b(?:no profundas?|superficiales?|"
            r"non-deep|shallow)\b",
            normalized
        )
    )

    # Identificar conceptos

    for concept, synonyms in CONCEPTS.items():

        if concept == "profundidad" and non_deep:
            continue

        matched = False

        for synonym in synonyms:

            pattern = (
                r"\b"
                + re.escape(synonym)
                + r"\b"
            )

            if re.search(pattern, normalized):

                matched = True

                remaining = re.sub(
                    pattern,
                    " ",
                    remaining
                )

        if matched:

            alternatives = " OR ".join(
                f'"{term}"'
                for term in synonyms
            )

            groups.append(
                f"({alternatives})"
            )

    # Si hay conceptos reconocidos, combinarlos con AND

    if groups:

        return " AND ".join(groups)

    # Busqueda general para consultas sin conceptos

    tokens = re.findall(
        r"\b[a-z0-9]+\b",
        remaining
    )

    tokens = [
        token
        for token in tokens
        if token not in STOPWORDS
        and len(token) >= 2
    ]

    tokens = list(dict.fromkeys(tokens))[:15]

    return " OR ".join(
        f'"{token}"'
        for token in tokens
    )


# ============================================================
# 3. BUSQUEDA LEXICA CON BM25
# ============================================================

def lexical_search(
    passages: list[dict],
    question: str,
    top_k: int = 20,
) -> list[dict]:

    fts_query = build_fts_query(question)

    if not fts_query or not passages:
        return []

    conn = sqlite3.connect(":memory:")

    try:

        conn.execute("""
            CREATE VIRTUAL TABLE chunks_fts
            USING fts5(
                passage_index UNINDEXED,
                text,
                tokenize='unicode61 remove_diacritics 2'
            )
        """)

        conn.executemany(
            """
            INSERT INTO chunks_fts
            (passage_index, text)
            VALUES (?, ?)
            """,
            [
                (index, passage["text"])
                for index, passage in enumerate(passages)
            ]
        )

        rows = conn.execute(
            """
            SELECT
                passage_index,
                bm25(chunks_fts) AS lexical_score
            FROM chunks_fts
            WHERE chunks_fts MATCH ?
            ORDER BY lexical_score ASC, rowid ASC
            LIMIT ?
            """,
            (fts_query, top_k)
        ).fetchall()

        results = []

        for rank, (index, score) in enumerate(
            rows,
            start=1,
        ):

            item = passages[int(index)].copy()

            item["bm25_score"] = float(score)
            item["lexical_rank"] = rank

            results.append(item)

        return results

    finally:

        conn.close()


# ============================================================
# 4. IDENTIFICACION DE FRAGMENTOS
# ============================================================

def passage_key(passage: dict) -> tuple:

    return (
        passage["source"],
        passage["page"],
        passage["text"],
    )


# ============================================================
# 5. RECIPROCAL RANK FUSION
# ============================================================

def reciprocal_rank_fusion(
    vector_results: list[dict],
    lexical_results: list[dict],
    top_k: int = 20,
    k: int = 60,
) -> list[dict]:

    if k <= 0:
        raise ValueError("k debe ser positivo")

    combined = {}

    rankings = [
        ("vector", vector_results),
        ("lexical", lexical_results),
    ]

    for method, passages in rankings:

        seen = set()

        for rank, passage in enumerate(
            passages,
            start=1,
        ):

            key = passage_key(passage)

            if key in seen:
                continue

            seen.add(key)

            if key not in combined:

                combined[key] = passage.copy()

                combined[key]["rrf_score"] = 0.0
                combined[key]["vector_rank"] = None
                combined[key]["lexical_rank"] = None

            item = combined[key]

            item["rrf_score"] += 1 / (k + rank)

            item[f"{method}_rank"] = rank

            if method == "lexical":

                item["bm25_score"] = passage.get(
                    "bm25_score"
                )

            if method == "vector":

                item["score"] = passage.get("score")

    results = sorted(
        combined.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )[:top_k]

    for rank, item in enumerate(results, start=1):

        item["ref"] = f"F{rank}"

    return results
