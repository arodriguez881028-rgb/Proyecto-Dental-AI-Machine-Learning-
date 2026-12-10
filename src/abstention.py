MESSAGES = {
    'requiere_aclaracion': 'Especifica el contexto documental y la dentición temporal o permanente cuando corresponda.',
    'fuera_de_dominio': 'No he podido identificar una consulta del ámbito odontológico cubierto.',
    'evidencia_insuficiente': 'No he encontrado evidencia documental suficiente y compatible para responder con seguridad a esta consulta.',
    'evidencia_incompatible': 'Los fragmentos recuperados presentan incompatibilidades o necesitan revisión contextual.',
    'fuente_no_disponible': 'No se ha podido confirmar evidencia compatible con la organización solicitada.',
    'documentacion_no_verificada': 'La documentación recuperada está pendiente de verificación. Puedes inspeccionar los fragmentos originales.',
    'conflicto_documental': 'La evidencia presenta un conflicto pendiente de resolución.',
    'consulta_farmacologica_personalizada': 'Este prototipo no calcula pautas farmacológicas personalizadas. Formula una consulta documental general.',
    'error_tecnico': 'La consulta no se ha podido completar por un error técnico.',
    'generacion_desactivada': 'La generación real está desactivada. Se muestran únicamente fragmentos documentales.',
}


def abstain(reason, details=None):
    if reason not in MESSAGES:
        reason = 'error_tecnico'
    return {'status': 'abstention', 'reason': reason, 'message': MESSAGES[reason],
            'details': details or [], 'generation_allowed': False}
