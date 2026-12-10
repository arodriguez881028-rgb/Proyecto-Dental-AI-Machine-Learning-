
import re

from query_utils import normalize_text


def classify_chunk(text: str) -> dict:

    normalized = normalize_text(text)

    # Detectar referencias bibliográficas
    references = re.findall(
        r"(?:19|20)\d{2}\s*;\s*\d+",
        normalized
    )

    reference_words = [
        "references",
        "referencias bibliograficas",
        "bibliografia",
    ]

    clinical_words = [
        "clinical recommendations",
        "grade of recommendation",
        "we recommend",
        "we suggest",
        "recomendaciones clinicas",
        "se recomienda",
        "tratamiento recomendado",
        "protocolo de actuacion",
    ]

    methodology_words = [
        "methodology",
        "methodological framework",
        "metodologia",
        "marco metodologico",
        "systematic reviews",
    ]

    glossary_words = [
        "glossary of terms",
        "glosario de terminos",
        "glossary",
        "glosario",
    ]

    if len(references) >= 3:
        content_type = "bibliografia"

    elif any(word in normalized for word in clinical_words):
        content_type = "recomendacion_clinica"

    elif any(word in normalized for word in reference_words):
        content_type = "bibliografia"

    elif any(word in normalized for word in glossary_words):
        content_type = "glosario"

    elif any(word in normalized for word in methodology_words):
        content_type = "metodologia"

    else:
        content_type = "contenido_general"

    # Detectar dentición
    temporary_terms = [
        "denticion temporal",
        "denticion primaria",
        "dientes temporales",
        "diente temporal",
        "primary dentition",
        "primary teeth",
        "primary tooth",
        "dientes de leche",
    ]

    permanent_terms = [
        "denticion permanente",
        "dientes permanentes",
        "diente permanente",
        "permanent teeth",
        "permanent tooth",
        "permanent dentition",
    ]

    temporary = any(
        term in normalized
        for term in temporary_terms
    )

    permanent = any(
        term in normalized
        for term in permanent_terms
    )

    if temporary and permanent:
        dentition = "mixta_o_comparativa"

    elif temporary:
        dentition = "temporal"

    elif permanent:
        dentition = "permanente"

    else:
        dentition = None

    return {
        "content_type": content_type,
        "dentition": dentition,
        "bibliographic_matches": len(references),
    }

