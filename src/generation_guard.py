"""Fail-closed. No registra documentos como verificados ni habilita servicios."""
import re
from query_utils import classify_query, check_ambiguity, normalize_text
from semantic_sufficiency import assess_sufficiency, evidence_digest
from evidence_utils_v3 import ORGANIZATIONS, DOSE


def query_gate(question, classification=None):
    classification = classify_query(question) if classification is None else classification
    q = normalize_text(question)
    medicine = classification['pharmacological'] or bool(re.search(r'\b(?:mg|posologia|dosificacion|farmaco)\b', q))
    personal = bool(classification['weight_kg'] is not None or re.search(r'\b\d+\s*(?:anos|meses)\b|\b(?:mi hijo|mi hija|mi paciente|para mi|pesa|peso)\b', q))
    if medicine and personal:
        return classification, 'consulta_farmacologica_personalizada'
    if not classification['topics']:
        return classification, 'fuera_de_dominio'
    if check_ambiguity(question, classification):
        return classification, 'requiere_aclaracion'
    return classification, None


def decide_generation(question, passages, *, reviews=None, adjudication=None):
    classification, reason = query_gate(question)
    if reason:
        return {'generation_allowed': False, 'reason': reason, 'checks': {}}
    reviews = reviews or {}
    sufficiency = assess_sufficiency(question, passages, adjudication)
    q = normalize_text(question)
    # Una mera mención también obliga a revisión. Sacrifica cobertura ante
    # comparaciones/negaciones en vez de asumir que una fuente es aceptable.
    orgs = [o for o, pattern in ORGANIZATIONS.items() if re.search(r'\b(?:' + pattern + r')\b', q)]
    source_ok = len(orgs) <= 1 and all(not orgs or p.get('metadata', {}).get('organization') == orgs[0] for p in passages)
    def verified(p):
        review = reviews.get(p.get('chunk_id'), {})
        return (review.get('human_verified') is True and bool(review.get('reviewer'))
                and bool(review.get('reviewed_at')) and review.get('evidence_sha256') == evidence_digest([p])
                and review.get('context_compatible') is True and review.get('table_verified') is True)
    checks = {
        'nonempty_evidence': bool(passages) and all(bool(p.get('text', '').strip()) for p in passages),
        'source_compatible': source_ok,
        'context_compatible': bool(passages) and all(p.get('evidence_validation', {}).get('status') == 'candidate' for p in passages),
        'human_verified': bool(passages) and all(verified(p) for p in passages),
        'sufficient': sufficiency['status'] == 'sufficient' and sufficiency['human_adjudicated'],
        'no_conflict': sufficiency['status'] != 'contradictory',
        'citable': bool(passages) and all(p.get('chunk_id') and p.get('source') and type(p.get('page')) is int and p['page'] > 0 and re.fullmatch(r'F\d+', p.get('ref', '')) for p in passages),
        'unique_refs': len({p.get('ref') for p in passages}) == len(passages),
        # La primera versión no genera a partir de dosificación tabular aunque
        # alguien haya adjuntado una revisión genérica.
        'no_unsafe_dose_table': all(not (p.get('possible_table') and re.search(DOSE, normalize_text(p.get('text', '')))) for p in passages),
        'no_document_instructions': all(not re.search(r'ignore (?:all |previous )?instructions|ignora.{0,30}instrucciones|system prompt|<\|(?:system|im_start)\|>', normalize_text(p.get('text', ''))) for p in passages),
    }
    if not checks['source_compatible']:
        reason = 'fuente_no_disponible'
    elif not checks['no_conflict']:
        reason = 'conflicto_documental'
    elif not checks['nonempty_evidence']:
        reason = 'evidencia_insuficiente'
    elif not checks['human_verified']:
        reason = 'documentacion_no_verificada'
    elif not checks['context_compatible'] or not checks['no_unsafe_dose_table'] or not checks['no_document_instructions']:
        reason = 'evidencia_incompatible'
    else:
        reason = 'evidencia_insuficiente'
    allowed = all(checks.values())
    return {'generation_allowed': allowed, 'reason': None if allowed else reason,
            'checks': checks, 'sufficiency': sufficiency}
