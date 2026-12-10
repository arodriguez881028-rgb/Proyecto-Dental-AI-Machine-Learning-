import re

from document_utils import classify_chunk
from query_utils import normalize_text


CONTENT_WEIGHTS = {
    "recomendacion_clinica": 0.05,
    "contenido_mixto": 0.00,
    "contenido_general": 0.00,
    "glosario": -0.08,
    "metodologia": -0.10,
    "bibliografia": -0.20,
}


# ============================================================
# 1. AJUSTE SEGUN LA INTENCION DE LA CONSULTA
# ============================================================

def calculate_intent_adjustment(
    question: str,
    passage: dict,
) -> tuple[float, list[str]]:

    query = normalize_text(question)
    text = normalize_text(passage["text"])
    source = normalize_text(passage["source"])

    text = re.sub(r"\s+", " ", text)

    adjustment = 0.0
    reasons = []

    # Caries no profunda

    non_deep_caries = (
        "caries" in query
        and any(
            term in query
            for term in [
                "no profunda",
                "superficial",
                "no profundas",
            ]
        )
    )

    if non_deep_caries:

        if source == "deep_caries_management_guideline.pdf":

            adjustment -= 0.20

            reasons.append(
                "Guia centrada en caries profundas"
            )

    # Tipo de traumatismo

    if "avulsion" in query:

        table_match = re.search(
            r"\btabla\s+\d+.{0,160}",
            text
        )

        if table_match:

            heading = table_match.group()

            if "avulsion" in heading:

                adjustment += 0.06

                reasons.append(
                    "Tabla especifica de avulsion"
                )

            elif any(
                term in heading
                for term in [
                    "contusion",
                    "extrusion",
                    "intrusion",
                    "subluxacion",
                ]
            ):

                adjustment -= 0.10

                reasons.append(
                    "Tabla de otro traumatismo"
                )

    # Indicaciones frente a dosificacion

    asks_indications = any(
        term in query
        for term in [
            "indicacion",
            "indicad",
            "cuando usar",
            "cuando utilizar",
        ]
    )

    asks_dosage = any(
        term in query
        for term in [
            "dosis",
            "posologia",
            "dosificacion",
            "cuantos mg",
        ]
    )

    dosage_pattern = re.search(
        r"\bmg\s*/\s*kg\b",
        text
    )

    if asks_indications and not asks_dosage:

        if dosage_pattern:

            adjustment -= 0.08

            reasons.append(
                "Contiene informacion de dosificacion"
            )

    return adjustment, reasons


# ============================================================
# 2. RERANKING DE FRAGMENTOS
# ============================================================

def rerank_passages(
    passages: list[dict],
    classification: dict,
    top_k: int = 5,
    question: str = "",
) -> list[dict]:

    requested_dentition = classification.get(
        "dentition"
    )

    ranked = []

    for passage in passages:

        item = passage.copy()

        # Clasificar el fragmento

        chunk_metadata = classify_chunk(
            item["text"]
        )

        content_type = chunk_metadata["content_type"]
        chunk_dentition = chunk_metadata["dentition"]

        original_score = item["score"]

        # Ajuste por tipo de contenido

        content_adjustment = CONTENT_WEIGHTS.get(
            content_type, 0.0
        )

        # Ajuste por denticion

        dentition_adjustment = 0.0

        if (
            requested_dentition in [
                "temporal",
                "permanente",
            ]
            and chunk_dentition in [
                "temporal",
                "permanente",
            ]
        ):

            if requested_dentition == chunk_dentition:

                dentition_adjustment = 0.03

            else:

                dentition_adjustment = -0.15

        # Ajuste por intencion

        intent_adjustment, intent_reasons = (
            calculate_intent_adjustment(
                question,
                item,
            )
        )

        # Puntuacion final

        rerank_score = (
            item.get("hybrid_score", original_score)
            + content_adjustment
            + dentition_adjustment
            + intent_adjustment
        )

        # Guardar informacion explicable

        item["chunk_metadata"] = chunk_metadata

        item["content_adjustment"] = (
            content_adjustment
        )

        item["dentition_adjustment"] = (
            dentition_adjustment
        )

        item["intent_adjustment"] = (
            intent_adjustment
        )

        item["intent_reasons"] = intent_reasons

        item["rerank_score"] = rerank_score

        ranked.append(item)

    # Ordenar resultados

    ranked.sort(
        key=lambda item: item["rerank_score"],
        reverse=True,
    )

    # Seleccionar los mejores

    ranked = ranked[:top_k]

    # Actualizar referencias

    for rank, item in enumerate(ranked, start=1):

        item["ref"] = f"F{rank}"

    return ranked