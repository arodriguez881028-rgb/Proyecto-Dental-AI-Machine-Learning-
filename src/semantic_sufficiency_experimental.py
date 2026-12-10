"""Hipótesis ligera de cobertura por componentes; NO habilita generación.

Reglas fijadas antes de ejecutar la comparación. No equivalen a entailment.
Sin embeddings, modelos adicionales, llamadas remotas ni ajuste de umbrales.
"""
import re
from query_utils import normalize_text, classify_query
from evidence_utils_v3 import ORGANIZATIONS, MATURITY

INTENTS = {
    'hallazgos': r'hallazgos? clinicos?|signos?|sintomas?',
    'evaluacion': r'evaluacion|radiografic\w*|diagnostic\w*',
    'seguimiento': r'seguimiento|control(?:es)?|reevaluacion',
    'tratamiento': r'tratamiento|manejo|procedimiento',
    'indicacion': r'indicacion\w*|criterios? para indicar|cuando (?:usar|utilizar)',
    'definicion': r'definicion|que es\b',
}
TRAUMAS = {
    'avulsion': r'\bavulsion\b|\bavulsionad\w*',
    'intrusion': r'\bintrusion\b|luxacion intrusiva',
    'extrusion': r'\bextrusion\b|luxacion extrusiva',
    'luxacion_lateral': r'luxacion lateral',
    'subluxacion': r'\bsubluxacion\b',
    'fractura': r'\bfractur\w*',
}


def assess_components(question, passages):
    q = normalize_text(question)
    texts = [normalize_text(p.get('text') or '') for p in passages]
    text = ' '.join(texts)
    base = {'method': 'experimental_component_rules_v1', 'generation_allowed': False,
            'clinically_validated': False, 'components': {}}
    if not text:
        return {**base, 'status': 'related_but_insufficient', 'reason': 'Evidencia vacía'}
    if re.search(r'\b(?:no|sin|excepto|compar\w*|versus|ambos|ambas|frente a)\b', q):
        return {**base, 'status': 'unknown', 'reason': 'Negación o comparación requiere análisis de alcance'}
    if any(p.get('possible_table') is not False for p in passages):
        return {**base, 'status': 'unknown', 'reason': 'Integridad tabular no demostrada'}
    if any(p.get('evidence_validation', {}).get('status') == 'excluded' for p in passages):
        return {**base, 'status': 'related_but_insufficient', 'reason': 'Evidencia excluida por compatibilidad'}
    if re.search(r'ignore.{0,30}instructions|ignora.{0,30}instrucciones', text):
        return {**base, 'status': 'unknown', 'reason': 'Posibles instrucciones documentales'}
    components = {}
    classification = classify_query(question)
    dentition = classification['dentition']
    if dentition in {'temporal', 'permanente'}:
        components['dentition'] = bool(re.search(r'\b' + dentition + r'\w*\b', text))
    for name, pattern in MATURITY.items():
        if re.search(pattern, q):
            components['maturity:' + name] = bool(re.search(pattern, text))
    for name, pattern in ORGANIZATIONS.items():
        if re.search(r'\b(?:' + pattern + r')\b', q):
            components['source:' + name] = all(p.get('metadata', {}).get('organization') == name for p in passages)
    for name, pattern in TRAUMAS.items():
        if re.search(pattern, q):
            components['trauma:' + name] = bool(re.search(pattern, text))
    intents = [name for name, pattern in INTENTS.items() if re.search(pattern, q)]
    for name in intents:
        components['intent:' + name] = bool(re.search(INTENTS[name], text))
    # La temática debe aparecer en el texto, no solo en el nombre del archivo.
    components['topic'] = bool(set(classification['topics']) & set(classify_query(text)['topics']))
    # Truncado/continuación/mezcla de recomendaciones: no probar suficiencia.
    integrity = all(t.endswith(('.', ':', ';', '»')) and len(t) >= 80 for t in texts)
    base['components'] = components
    base['integrity_heuristic'] = integrity
    if not intents or not classification['topics']:
        status, reason = 'unknown', 'Intención o tema no reconocidos'
    elif not components['topic']:
        status, reason = 'related_but_insufficient', 'No se confirmó coincidencia temática literal'
    elif not all(components.values()) or not integrity:
        status, reason = 'partially_sufficient', 'Faltan componentes explícitos o integridad textual'
    elif len(passages) > 1:
        status, reason = 'unknown', 'Combinación y contradicciones entre fuentes no resueltas'
    else:
        status, reason = 'sufficient', 'Coinciden los componentes explícitos según reglas provisionales; no es autorización'
    return {**base, 'status': status, 'reason': reason}
