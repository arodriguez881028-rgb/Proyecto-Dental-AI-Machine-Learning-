"""Validación extractiva estricta; no presume entailment de paráfrasis."""
import re

PATTERN = r'\[(F\d+),\s*p\.\s*(\d+)\]'


def validate_citations(answer, approved):
    by_ref = {p['ref']: p for p in approved}
    errors = []
    if len(by_ref) != len(approved):
        errors.append('Referencias de evidencia duplicadas')
    claims = [line.strip() for line in answer.splitlines() if line.strip()]
    if not claims:
        errors.append('Respuesta vacía')
    for line in claims:
        citations = re.findall(PATTERN, line)
        if not citations:
            errors.append('Afirmación sin cita')
            continue
        content = re.sub(PATTERN, '', line).strip().strip('«»"').strip()
        matched = False
        for ref, page in citations:
            passage = by_ref.get(ref)
            if not passage or passage['page'] != int(page):
                errors.append('Referencia o página no autorizada')
            elif content and ' '.join(content.split()) == ' '.join(passage['text'].split()):
                matched = True
        if not matched:
            errors.append('Afirmación no verificada como fragmento literal completo; no se permiten omisiones')
    return {'valid': not errors, 'errors': errors, 'claims': len(claims),
            'method': 'strict_verbatim_lines_v1', 'semantic_paraphrase_validation': 'not_implemented'}


def validate_citations_semantic(answer, approved, engine):
    """Auditoría experimental de paráfrasis. No autoriza publicar respuestas.

    Conserva comprobaciones de referencia y usa NLI premisa->afirmación. Una
    coincidencia de NLI no prueba seguridad clínica ni integridad de condiciones.
    """
    by_ref = {p['ref']: p for p in approved}
    errors, details = [], []
    if len(by_ref) != len(approved): errors.append('Referencias duplicadas')
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    if not lines: errors.append('Respuesta vacía')
    for line in lines:
        refs = re.findall(PATTERN, line)
        content = re.sub(PATTERN, '', line).strip().strip('«»"').strip()
        if not refs or not content:
            errors.append('Afirmación vacía o sin cita');continue
        # Invariantes conservadores de polaridad y alcance, no un clasificador
        # clínico por listas de patrones. Se reportan también sus rechazos.
        supported = False
        for ref, page in refs:
            p = by_ref.get(ref)
            if not p or p['page'] != int(page):
                errors.append('Referencia o página no autorizada');continue
            premise = p['text']
            if content and ' '.join(content.split()) == ' '.join(premise.split()):
                supported = True;details.append({'ref':ref,'method':'literal','supported':True});continue
            from query_utils import normalize_text
            a,b = normalize_text(premise),normalize_text(content)
            negative = r'\b(?:no|nunca|sin|not|never|without)\b'
            conditional = r'\b(?:si|salvo|excepto|unless|if|except)\b'
            polarity_risk = bool(re.search(negative,a)) != bool(re.search(negative,b))
            scope_risk = bool(re.search(conditional,a)) and not bool(re.search(conditional,b))
            try:
                scores = engine.relation(premise,content)
                ok = bool(scores['entailment']>=.90 and scores['contradiction']<=.05 and not polarity_risk and not scope_risk)
                details.append({'ref':ref,'method':'nli_experimental','scores':scores,'supported':ok,
                                'polarity_risk':polarity_risk,'scope_risk':scope_risk})
                supported = supported or ok
            except (OSError,ValueError,KeyError,RuntimeError) as exc:
                details.append({'ref':ref,'supported':False,'error':type(exc).__name__})
        if not supported:errors.append('Paráfrasis no respaldada o alcance no conservado')
    return {'valid_experimental':not errors,'errors':errors,'details':details,
            'generation_allowed':False,'method':'nli_with_scope_invariants_v1',
            'limitations':'Scores no calibrados; posibles falsos entailments; no habilita respuestas clínicas.'}
