"""Contexto documental provisional IADT. No autoriza generación ni modifica rankings."""
import re
import unicodedata
from typing import Any

IADT_SOURCE = 'Spanish-IADT-guidelines-FULL-new-REV-2.pdf'

# Páginas con encabezados de tabla observados en la auditoría.
TABLE_CONTEXT = {
    20: ('permanente', 'infraccion_esmalte'),
    21: ('permanente', 'fractura_coronaria'),
    22: ('permanente', 'fractura_coronaria'),
    23: ('permanente', 'fractura_coronaria'),
    25: ('permanente', 'fractura_corono_radicular'),
    26: ('permanente', 'fractura_corono_radicular'),
    28: ('permanente', 'fractura_radicular'),
    30: ('permanente', 'fractura_alveolar'),
    31: ('permanente', 'contusion'),
    32: ('permanente', 'subluxacion'),
    33: ('permanente', 'extrusion'),
    34: ('permanente', 'luxacion_lateral'),
    36: ('permanente', 'intrusion'),
    62: ('temporal', 'fractura_esmalte'),
    63: ('temporal', 'fractura_esmalte_dentina'),
    64: ('temporal', 'fractura_coronaria'),
    66: ('temporal', 'fractura_corono_radicular'),
    68: ('temporal', 'fractura_radicular'),
    70: ('temporal', 'fractura_alveolar'),
    72: ('temporal', 'contusion'),
    73: ('temporal', 'subluxacion'),
    74: ('temporal', 'extrusion'),
    76: ('temporal', 'luxacion_lateral'),
    78: ('temporal', 'intrusion'),
    79: ('temporal', 'avulsion'),
}
# Continuaciones probables: no se consideran verificadas.
CONTINUATIONS = {24: 23, 27: 26, 29: 28, 35: 34, 37: 36,
                 65: 64, 67: 66, 69: 68, 71: 70, 75: 74,
                 77: 76, 80: 79}


def _normalize(text: str) -> str:
    text = ''.join(c for c in unicodedata.normalize('NFD', text.lower())
                   if unicodedata.category(c) != 'Mn')
    return re.sub(r'\s+', ' ', text).strip()


def extract_clinical_context(passage: dict[str, Any]) -> dict[str, Any]:
    stored = passage.get('stored_chunk_metadata') or {}
    dynamic = passage.get('chunk_metadata') or {}
    index = stored.get('index_metadata') or {}
    lexical = dynamic.get('dentition') or stored.get('dentition')
    context = {
        'chapter': None, 'dentition': None, 'trauma_type': None,
        'root_maturity': None, 'basis': 'unknown', 'anchor_page': None,
        'lexical_dentition': lexical, 'dentition_disagreement': False,
        'manual_verified': False, 'generation_allowed': False,
    }
    page = passage.get('page')
    if (passage.get('source') != IADT_SOURCE
            or index.get('index_version') != 'v2'
            or type(page) is not int or not 1 <= page <= 80):
        return context

    if page <= 11:
        context['chapter'] = 'introduccion_general'
    elif page <= 38:
        context['chapter'] = 'fracturas_y_luxaciones'
        if page < 38:
            context.update(dentition='permanente', basis='chapter_scope_provisional', anchor_page=12)
    elif page <= 54:
        context.update(chapter='avulsion_permanente', dentition='permanente',
                       trauma_type='avulsion', basis='chapter_scope_provisional', anchor_page=39)
    else:
        context.update(chapter='lesiones_denticion_primaria', dentition='temporal',
                       basis='chapter_scope_provisional', anchor_page=55)

    if page in TABLE_CONTEXT:
        dentition, trauma = TABLE_CONTEXT[page]
        context.update(dentition=dentition, trauma_type=trauma,
                       basis='table_page_heading', anchor_page=page)
    elif page in CONTINUATIONS:
        anchor = CONTINUATIONS[page]
        dentition, trauma = TABLE_CONTEXT[anchor]
        context.update(dentition=dentition, trauma_type=trauma,
                       basis='table_continuation_provisional', anchor_page=anchor)
    elif page in (5, 6, 7, 8, 9, 10):
        dentition = 'temporal' if page <= 7 else 'permanente' if page <= 9 else 'mixta_o_comparativa'
        anchor = 5 if page <= 7 else 8 if page <= 9 else 10
        context.update(dentition=dentition, anchor_page=anchor,
                       basis='table_page_heading' if page == anchor else 'table_continuation_provisional')

    # No inferimos madurez por página: puede haber varios subapartados.
    # Detectamos encabezados explícitos como señales, no como alcance exclusivo.
    text = _normalize(passage.get('text') or '')
    maturity_headings = []
    if re.search(r'\b13\.1\s+dientes completamente desarrollados', text):
        maturity_headings.append('maduro')
    if re.search(r'\b13\.2\s+dientes con desarrollo incompleto', text):
        maturity_headings.append('inmaduro')
    context['root_maturity_heading_signals'] = maturity_headings
    context['dentition_disagreement'] = (
        lexical in ('temporal', 'permanente')
        and context['dentition'] in ('temporal', 'permanente')
        and lexical != context['dentition']
    )
    return context
