
import re
import unicodedata
from typing import Any


EXCLUDED_CONTENT_TYPES = {
    "bibliografia",
    "metodologia",
    "glosario",
}


def normalize_text(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFD", text.lower())
        if unicodedata.category(char) != "Mn"
    )


def validate_passage(
    passage: dict[str, Any],
    classification: dict[str, Any],
) -> dict[str, Any]:

    text = passage.get("text", "").strip()
    metadata = passage.get("metadata") or {}
    chunk_metadata = passage.get("chunk_metadata") or {}

    rejection_reasons = []
    review_reasons = []

    requested_dentition = classification.get("dentition")
    chunk_dentition = chunk_metadata.get("dentition")

    requested_population = classification.get("population")
    document_population = metadata.get("population", [])

    content_type = chunk_metadata.get("content_type")

    # 1. Validación básica del contenido
    if not text:
        rejection_reasons.append("Fragmento vacío")

    elif len(text) < 80:
        review_reasons.append("Fragmento demasiado breve")

    # 2. Tipo de contenido
    if content_type in EXCLUDED_CONTENT_TYPES:
        review_reasons.append(
            f"Contenido de tipo {content_type}"
        )

    # 3. Compatibilidad de dentición
    if requested_dentition in {"temporal", "permanente"}:

        if chunk_dentition in {"temporal", "permanente"}:

            if requested_dentition != chunk_dentition:
                rejection_reasons.append(
                    "Posible incompatibilidad de dentición"
                )

        elif chunk_dentition in {
            None,
            "mixta_o_comparativa",
        }:
            review_reasons.append(
                "Dentición del fragmento no determinada "
                "de forma inequívoca"
            )

    # 4. Compatibilidad de población
    if requested_population in {"adulta", "pediatrica"}:

        if requested_population not in document_population:

            if (
                not document_population
                or "no_especificada" in document_population
            ):
                review_reasons.append(
                    "Población documental no especificada"
                )

            else:
                rejection_reasons.append(
                    "Posible incompatibilidad de población"
                )

    # 5. Verificación del documento
    verification_status = metadata.get(
        "verification_status",
        "desconocido",
    )

    if verification_status != "verificado":
        review_reasons.append("Documento no verificado")

    # 6. Verificación de tablas
    # Si el recuperador no devuelve este campo,
    # no asumimos que el fragmento esté libre de tablas.
    possible_table = passage.get("possible_table")

    if possible_table is None:
        review_reasons.append(
            "Estado de tabla desconocido"
        )

    elif possible_table:
        review_reasons.append(
            "Posible contenido tabular pendiente de revisión"
        )

    # 7. Señales farmacológicas
    normalized = normalize_text(text)

    if classification.get("pharmacological"):

        dosage_pattern = re.search(
            r"\b(?:mg|g|ui)\s*/\s*kg\b",
            normalized,
        )

        if dosage_pattern:
            review_reasons.append(
                "Contiene información de dosificación"
            )

    # 8. Resultado
    if rejection_reasons:
        status = "excluded"

    elif review_reasons:
        status = "requires_review"

    else:
        status = "candidate"

    return {
        **passage,
        "evidence_validation": {
            "status": status,
            "rejection_reasons": rejection_reasons,
            "review_reasons": review_reasons,
            "cosine_score": passage.get("score"),
            "rerank_score": passage.get("rerank_score"),
            "semantic_sufficiency": "not_evaluated",
            "generation_allowed": False,
        },
    }


def validate_evidence(
    passages: list[dict[str, Any]],
    classification: dict[str, Any],
) -> dict[str, Any]:

    evaluated = [
        validate_passage(passage, classification)
        for passage in passages
    ]

    candidates = []
    excluded = []
    requires_review = []

    for passage in evaluated:

        status = passage["evidence_validation"]["status"]

        if status == "candidate":
            candidates.append(passage)

        elif status == "excluded":
            excluded.append(passage)

        else:
            requires_review.append(passage)

    return {
        "total_passages": len(evaluated),
        "candidate_count": len(candidates),
        "excluded_count": len(excluded),
        "review_count": len(requires_review),
        "candidates": candidates,
        "excluded": excluded,
        "requires_review": requires_review,
        "semantic_sufficiency": "not_evaluated",
        "generation_allowed": False,
    }
