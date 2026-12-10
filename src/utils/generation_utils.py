"""Generación simulada para integración. Bedrock real desactivado por diseño."""
from generation_guard import decide_generation
from citation_utils import validate_citations


class GenerationDisabled(RuntimeError):
    pass


def generate_answer(question, passages, *, reviews=None, adjudication=None, backend='disabled', remote_config=None, client_factory=None):
    guard = decide_generation(question, passages, reviews=reviews, adjudication=adjudication)
    if not guard['generation_allowed']:
        raise GenerationDisabled(guard['reason'])
    if backend == 'bedrock':
        from bedrock_adapter import generate_remote, RemoteGenerationError
        try:
            return generate_remote(question, passages, reviews=reviews, adjudication=adjudication, config=remote_config, client_factory=client_factory)
        except RemoteGenerationError as exc:
            raise GenerationDisabled(str(exc)) from exc
    if backend != 'mock':
        raise GenerationDisabled('Bedrock real pendiente de autorización económica y validación de integración')
    # Simulador extractivo determinista, nunca se anuncia como respuesta clínica.
    text = '\n'.join(f'{" ".join(p["text"].split())} [{p["ref"]}, p. {p["page"]}]' for p in passages)
    validation = validate_citations(text, passages)
    if not validation['valid']:
        raise GenerationDisabled('El simulador no pudo producir citas verificables')
    return {'answer': text, 'backend': 'mock', 'clinical_use': False, 'citation_validation': validation}
