"""Evaluador conservador de cobertura; nunca certifica suficiencia clínica.

La categoría sufficient exige adjudicación explícita de un registro de revisión
local, enlazado a consulta y fragmentos. Las coincidencias léxicas son diagnóstico.
"""
import hashlib
import json
import re
from query_utils import normalize_text

CATEGORIES = {'irrelevant', 'related_but_insufficient', 'partially_sufficient',
              'sufficient', 'contradictory', 'unknown'}
STOP = set('que como cuando donde para los las del una uno unos unas segun sobre guia dice protocolo recoge cual cuales'.split())


def evidence_digest(passages):
    payload = [{'chunk_id': p.get('chunk_id'), 'source': p.get('source'),
                'page': p.get('page'), 'text': p.get('text')} for p in passages]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def question_digest(question):
    return hashlib.sha256(question.strip().encode()).hexdigest()


def assess_sufficiency(question, passages, adjudication=None):
    tokens = set(re.findall(r'\b[a-z]{4,}\b', normalize_text(question))) - STOP
    available = normalize_text(' '.join(p.get('text') or '' for p in passages))
    matched = sorted(t for t in tokens if re.search(r'\b' + re.escape(t) + r'\b', available))
    coverage = len(matched) / len(tokens) if tokens else 0.0
    # No inferimos ausencia de evidencia de una mera diferencia ES/EN o sinónimos.
    status = 'unknown' if available else 'related_but_insufficient'
    reason = 'La coincidencia léxica no demuestra cobertura semántica ni conservación de condiciones.'
    if not available:
        reason = 'No hay texto documental.'
    verified = bool(adjudication and adjudication.get('human_verified') is True
                    and adjudication.get('reviewer') and adjudication.get('reviewed_at')
                    and adjudication.get('question_sha256') == question_digest(question)
                    and adjudication.get('evidence_sha256') == evidence_digest(passages)
                    and adjudication.get('status') in CATEGORIES
                    and adjudication.get('rationale'))
    if verified:
        status, reason = adjudication['status'], adjudication['rationale']
    return {'status': status, 'reason': reason, 'human_adjudicated': verified,
            'lexical_coverage_diagnostic': coverage, 'matched_terms': matched,
            'essential_components': tokens and sorted(tokens) or [],
            'method': 'human_adjudication_or_unknown_v1',
            'evidence_sha256': evidence_digest(passages), 'question_sha256': question_digest(question)}
