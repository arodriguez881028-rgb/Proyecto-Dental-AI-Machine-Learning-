"""Experimental extension of V2. Never authorizes generation."""
import re
from typing import Any
from clinical_context import _normalize
from evidence_utils_v2 import validate_passage as validate_v2

ORGANIZATIONS = {
    'AAPD': r'aapd|american academy of pediatric dentistry',
    'IADT': r'iadt|international association of dental traumatology',
    'ADA': r'ada|american dental association',
    'AEMPS-PRAN': r'aemps(?:-pran)?|pran',
    'SECIB': r'secib',
    'SEIP': r'seip',
}
MATURITY = {
    'maduro': r'\bmaduros?\b|\bapices? cerrados?\b|\bapice cerrado\b|\bformacion radicular completa\b',
    'inmaduro': r'\binmaduros?\b|\bapices? abiertos?\b|\bapice abierto\b|\bformacion radicular incompleta\b',
}
COMPLEX = r'\b(?:no|sin|excepto|versus|vs|compar\w*|diferenci\w*|frente a|ambos|ambas)\b'
DOSE = r'\b\d+(?:[.,]\d+)?\s*(?:mg|g|mcg|ui)\b|\b(?:mg|g|ui)\s*/\s*kg\b'


def validate_passage(passage: dict[str, Any], classification: dict[str, Any], question: str = '') -> dict[str, Any]:
    item = validate_v2(passage, classification, question)
    v = item['evidence_validation']
    context = item['clinical_context']
    reject = v['rejection_reasons']
    review = v['review_reasons']
    q = _normalize(question)
    text = _normalize(passage.get('text') or '')
    complex_query = bool(re.search(COMPLEX, q))
    metadata = passage.get('metadata') or {}
    # Explicit source request only, not a mere mention of an organization.
    requested_orgs = [name for name, pattern in ORGANIZATIONS.items()
                      if re.search(r'\b(?:segun|according to|de acuerdo con|conforme a)\s+(?:(?:la|el|the)\s+)?(?:' + pattern + r')\b', q)]
    mentioned_orgs = [name for name, pattern in ORGANIZATIONS.items() if re.search(r'\b(?:' + pattern + r')\b', q)]
    source_status = 'not_requested'
    if len(requested_orgs) == 1 and len(mentioned_orgs) == 1 and not re.search(r'\b(?:compar\w*|versus|vs|frente a|diferenci\w*)\b', q):
        actual = metadata.get('organization')
        if actual and actual in ORGANIZATIONS:
            source_status = 'match' if actual == requested_orgs[0] else 'mismatch'
            if source_status == 'mismatch':
                reject.append('Fuente documental solicitada incompatible')
        else:
            source_status = 'unknown'
            review.append('Organización documental no determinada')
    elif requested_orgs:
        source_status = 'ambiguous'
        review.append('Restricción de fuente ambigua')

    # Provisional chapter scopes stay review-only. Do not promote to verified.
    # Maturity signals are subheading evidence, not proof of entire chunk scope.
    requested_maturity = [name for name, pattern in MATURITY.items() if re.search(pattern, q)]
    headings = context.get('root_maturity_heading_signals') or []
    maturity_status = 'unknown'
    if len(requested_maturity) == 1 and len(headings) == 1 and not complex_query:
        maturity_status = 'match' if requested_maturity[0] == headings[0] else 'possible_mismatch'
        if maturity_status == 'possible_mismatch':
            review.append('Madurez radicular del encabezado incompatible con consulta')
    elif len(requested_maturity) > 1:
        review.append('Consulta sobre múltiples estadios radiculares')
    # Dose detection includes fixed doses, not only weight-based expressions.
    if classification.get('pharmacological') and re.search(DOSE, text):
        review.append('Información de dosis fija o ponderal requiere revisión')
    v.update(status='excluded' if reject else 'requires_review' if review else 'candidate',
             rejection_reasons=list(dict.fromkeys(reject)), review_reasons=list(dict.fromkeys(review)),
             requested_organizations=requested_orgs, source_constraint_status=source_status,
             requested_root_maturity=requested_maturity, root_maturity_status=maturity_status,
             generation_allowed=False, semantic_sufficiency='not_evaluated')
    return item


def validate_evidence(passages: list[dict[str, Any]], classification: dict[str, Any], question: str = '') -> dict[str, Any]:
    groups = {'candidates': [], 'excluded': [], 'requires_review': []}
    for passage in passages:
        item = validate_passage(passage, classification, question)
        status = item['evidence_validation']['status']
        groups['candidates' if status == 'candidate' else status].append(item)
    return {**groups, 'total_passages': len(passages), 'candidate_count': len(groups['candidates']), 'excluded_count': len(groups['excluded']), 'review_count': len(groups['requires_review']), 'semantic_sufficiency': 'not_evaluated', 'generation_allowed': False}
