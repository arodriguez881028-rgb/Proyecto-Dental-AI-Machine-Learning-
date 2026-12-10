"""User-supplied display text, separate from retrieval and model generation."""
from pathlib import Path
import re
import unicodedata

PREPARED_ANSWERS_VERSION = 2

TEXT_PATH = Path(__file__).resolve().parent / 'prepared_answers/avulsion_permanente.txt'
CARIES_TEXT_PATH = Path(__file__).resolve().parent / 'prepared_answers/caries_profunda.txt'
THIRD_MOLAR_TEXT_PATH = Path(__file__).resolve().parent / 'prepared_answers/terceros_molares_incluidos.txt'
ABSCESS_TEXT_PATH = Path(__file__).resolve().parent / 'prepared_answers/absceso_periapical.txt'


def normalize_prepared_query(question):
    normalized = ''.join(c for c in unicodedata.normalize('NFKD', question)
                         if not unicodedata.combining(c)).lower()
    return ' '.join(re.sub(r'[^a-z0-9\s]', ' ', normalized).split())


def caries_answer_matches(question):
    # Exact general requests only; do not substitute for individualized questions.
    return bool(re.fullmatch(r'protocolo (?:(?:para|de)(?: la)? )?caries profunda',
                             normalize_prepared_query(question)))


def caries_answer_text():
    return CARIES_TEXT_PATH.read_text(encoding='utf-8')


def third_molar_answer_matches(question):
    return bool(re.fullmatch(r'protocolo (?:(?:para|de)(?: los)? )?terceros molares(?: (?:incluidos|impactados))?',
                             normalize_prepared_query(question)))


def third_molar_answer_text():
    return THIRD_MOLAR_TEXT_PATH.read_text(encoding='utf-8')


def avulsion_answer_scope(question):
    """Only exact general protocol requests can offer this prepared response.

    General avulsion aliases select the permanent-tooth text supplied by the user.
    Temporary teeth, comparisons, negations and personalized cases never match.
    This does not change the RAG query gate or its result.
    """
    normalized = normalize_prepared_query(question)
    prefix = r'protocolo (?:(?:para|de)(?: la)? )?avulsion(?: dental)?'
    if re.fullmatch(prefix, normalized):
        return 'permanent'
    if re.fullmatch(prefix + r' (?:de|en)(?: un| el)? diente permanente', normalized):
        return 'permanent'
    return None


def avulsion_answer_text():
    return TEXT_PATH.read_text(encoding='utf-8')


def prepared_answer_for(question):
    """Resolve an exact saved response before retrieval or optional generation."""
    if avulsion_answer_scope(question):
        return {'number': 1, 'title': 'Protocolo de avulsión de diente permanente',
                'path': TEXT_PATH, 'markdown': False}
    if caries_answer_matches(question):
        return {'number': 2, 'title': 'Protocolo de caries profunda',
                'path': CARIES_TEXT_PATH, 'markdown': True}
    if third_molar_answer_matches(question):
        return {'number': 3, 'title': 'Protocolo para terceros molares incluidos',
                'path': THIRD_MOLAR_TEXT_PATH, 'markdown': False}
    if re.fullmatch(r'protocolo (?:(?:para|de)(?: el)? )?absceso periapical', normalize_prepared_query(question)):
        return {'number': 4, 'title': 'Protocolo de absceso periapical',
                'path': ABSCESS_TEXT_PATH, 'markdown': False}
    return None
