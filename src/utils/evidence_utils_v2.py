"""Experimental compatibility rules; never authorizes generation."""
import re
from typing import Any
from clinical_context import extract_clinical_context, _normalize

TRAUMA_PATTERNS = {
    'avulsion': r'\bavulsion\b|\bavulsionad[oa]s?\b',
    'extrusion': r'\bextrusion\b|\bluxacion extrusiva\b',
    'intrusion': r'\bintrusion\b|\bluxacion intrusiva\b',
    'luxacion_lateral': r'\bluxacion lateral\b',
    'subluxacion': r'\bsubluxacion\b',
    'contusion': r'\b(?:contusion|concusion)\b',
}


def validate_passage(passage: dict[str, Any], classification: dict[str, Any], question: str = '') -> dict[str, Any]:
    text = passage.get('text', '').strip()
    metadata = passage.get('metadata') or {}
    dynamic = passage.get('chunk_metadata') or {}
    stored = passage.get('stored_chunk_metadata') or {}
    context = extract_clinical_context(passage)
    reject, review = [], []
    if not text:
        reject.append('Fragmento vacío')
    elif len(text) < 80:
        review.append('Fragmento demasiado breve')
    if dynamic.get('content_type') in {'bibliografia', 'metodologia', 'glosario'}:
        review.append(f"Contenido de tipo {dynamic['content_type']}")

    requested = classification.get('dentition')
    observed = context.get('dentition')
    lexical = context.get('lexical_dentition')
    # Only the experimental heading rule can exclude; never lexical alone.
    specific = context.get('basis') == 'table_page_heading'
    if requested in {'temporal', 'permanente'}:
        if observed in {'temporal', 'permanente'}:
            if requested != observed:
                (reject if specific else review).append('Dentición contextual incompatible')
        elif lexical in {'temporal', 'permanente'} and lexical != requested:
            review.append('Posible incompatibilidad léxica de dentición')
        else:
            review.append('Dentición contextual no determinada')
    if context.get('dentition_disagreement'):
        review.append('Discrepancia entre dentición léxica y contextual')

    q = _normalize(question)
    requested_traumas = [name for name, pattern in TRAUMA_PATTERNS.items() if re.search(pattern, q)]
    observed_trauma = context.get('trauma_type')
    # Multiple or negated injuries, and comparisons, require review, not exclusion.
    complex_query = bool(re.search(r'\b(?:no|sin|versus|vs|compar\w*|diferenci\w*|excepto|frente a)\b', q))
    if 'traumatologia' in classification.get('topics', []) and len(requested_traumas) == 1 and observed_trauma and observed_trauma != requested_traumas[0]:
        (reject if specific and not complex_query else review).append('Tipo de traumatismo contextual diferente')
    if len(requested_traumas) > 1:
        review.append('Consulta con múltiples traumatismos')
    if context.get('root_maturity_heading_signals'):
        review.append('Madurez radicular requiere revisión del subapartado')

    population = classification.get('population')
    doc_population = metadata.get('population') or []
    if population in {'adulta', 'pediatrica'} and population not in doc_population:
        if not doc_population or 'no_especificada' in doc_population:
            review.append('Población documental no especificada')
        else:
            reject.append('Posible incompatibilidad de población')
    if metadata.get('verification_status') != 'verificado':
        review.append('Documento no verificado')
    if stored.get('verification_status') != 'verificado':
        review.append('Fragmento no verificado')
    flag = passage.get('possible_table')
    if flag is None:
        review.append('Estado de tabla desconocido')
    elif flag:
        review.append('Posible contenido tabular pendiente de revisión')
    if classification.get('pharmacological') and re.search(r'\b(?:mg|g|ui)\s*/\s*kg\b', _normalize(text)):
        review.append('Contiene información de dosificación')
    status = 'excluded' if reject else 'requires_review' if review else 'candidate'
    return {**passage, 'clinical_context': context, 'evidence_validation': {
        'status': status, 'rejection_reasons': reject, 'review_reasons': review,
        'cosine_score': passage.get('score'), 'rerank_score': passage.get('rerank_score'),
        'semantic_sufficiency': 'not_evaluated', 'generation_allowed': False,
        'clinical_context': context, 'requested_traumas': requested_traumas,
    }}


def validate_evidence(passages: list[dict[str, Any]], classification: dict[str, Any], question: str = '') -> dict[str, Any]:
    groups = {'candidates': [], 'excluded': [], 'requires_review': []}
    for passage in passages:
        item = validate_passage(passage, classification, question)
        status = item['evidence_validation']['status']
        groups['candidates' if status == 'candidate' else status].append(item)
    return {**groups, 'total_passages': len(passages), 'candidate_count': len(groups['candidates']), 'excluded_count': len(groups['excluded']), 'review_count': len(groups['requires_review']), 'semantic_sufficiency': 'not_evaluated', 'generation_allowed': False}
