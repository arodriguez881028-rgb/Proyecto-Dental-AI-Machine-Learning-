
import re

from query_utils import normalize_text


def classify_chunk(text: str) -> dict:

    normalized = normalize_text(text)
    normalized = re.sub(r"\s+", " ", normalized)

    # ==========================================
    # 1. DETECCION DE BIBLIOGRAFIA
    # ==========================================

    references = re.findall(
        r"\b(?:19|20)\d{2}"
        r"(?:\s+[a-z]{3,10})?"
        r"(?:\s+\d{1,2})?"
        r"\s*;\s*\d+",
        normalized
    )

    numbered_references = re.findall(
        r"(?:^|\n)\s*\d{1,3}\.\s+"
        r"[A-ZÁÉÍÓÚ][A-Za-zÀ-ÿ'’-]+"
        r"(?:,\s*|\s+)[A-Z]{1,4}\b",
        text
    )

    bibliography_heading = bool(
        re.search(
            r"(?im)^\s*(?:\d+[.)]?\s+)?"
            r"(?:references|bibliografia|"
            r"referencias bibliograficas)\s*$",
            normalize_text(text)
        )
    )

    is_bibliography = (
        len(references) >= 3
        or (
            len(numbered_references) >= 3
            and len(references) >= 1
        )
    )

    # ==========================================
    # 2. RECOMENDACIONES CLINICAS
    # ==========================================

    clinical_terms = [
        "clinical recommendations",
        "grade of recommendation",
        "grado de recomendacion",
        "we recommend",
        "we suggest",
        "se recomienda",
        "es recomendable",
        "debe realizarse",
        "debe siempre ser realizado",
        "deberian ser informados",
        "deberan ser sometidos",
        "no esta indicada",
        "no esta indicado",
        "tratamiento recomendado",
        "evaluaciones clinicas y radiograficas",
        "protocolo de actuacion",
        "seguimiento clinico",
    ]

    clinical_matches = sum(
        term in normalized
        for term in clinical_terms
    )

    # ==========================================
    # 3. METODOLOGIA
    # ==========================================

    methodology_terms = [
        "methodology",
        "methodological framework",
        "critical appraisal",
        "quality assessment",
        "risk of bias",
        "certainty of evidence",
        "grading scheme",
        "strength of recommendations",
        "consensus process",
        "metodologia",
        "marco metodologico",
        "grupo de trabajo",
        "revisores externos",
        "revision sistematica",
        "valoracion critica",
    ]

    methodology_matches = sum(
        term in normalized
        for term in methodology_terms
    )

    grading_framework = (
        "grading scheme" in normalized
        or "strength of recommendations" in normalized
    )

    # ==========================================
    # 4. GLOSARIO
    # ==========================================

    glossary_heading = bool(
        re.search(
            r"(?im)^\s*(?:[\d.]+\s*)?"
            r"(?:appendix:\s*)?"
            r"(?:anexo\s+\d+\.\s*)?"
            r"(?:glossary|glosario)\b",
            normalize_text(text)
        )
    )

    # ==========================================
    # 5. CLASIFICACION DEL CONTENIDO
    # ==========================================

    if is_bibliography:
        content_type = "bibliografia"

    elif bibliography_heading and not clinical_matches:
        content_type = "bibliografia"

    elif grading_framework and methodology_matches >= 2:
        content_type = "metodologia"

    elif clinical_matches and methodology_matches:
        content_type = "contenido_mixto"

    elif clinical_matches:
        content_type = "recomendacion_clinica"

    elif methodology_matches:
        content_type = "metodologia"

    elif glossary_heading:
        content_type = "glosario"

    else:
        content_type = "contenido_general"

    # ==========================================
    # 6. DETECCION DE DENTICION
    # ==========================================

    temporary_terms = [
        "denticion temporal",
        "denticion primaria",
        "dientes temporales",
        "diente temporal",
        "primary dentition",
        "primary teeth",
        "primary tooth",
        "deciduous teeth",
        "deciduous tooth",
        "dientes de leche",
        "diente de leche",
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

    # ==========================================
    # 7. RESULTADO
    # ==========================================

    return {
        "content_type": content_type,
        "dentition": dentition,
        "bibliographic_matches": len(references),
        "numbered_references": len(numbered_references),
        "clinical_matches": clinical_matches,
        "methodology_matches": methodology_matches,
    }
