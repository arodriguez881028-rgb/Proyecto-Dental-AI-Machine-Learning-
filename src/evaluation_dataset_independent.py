"""Test documental v1, congelar antes de ejecutar el recuperador.
Páginas físicas del PDF (base 1). Etiquetas preliminares, no exhaustivas.
No constituye validación clínica. No usar expected_evidence como entrada al RAG.
"""
ADA = '13406_chairside_guide_caries_lesions_permanent_teeth.pdf'
DEEP = 'Deep_Caries_Management_Guideline.pdf'
IADT = 'Spanish-IADT-guidelines-FULL-new-REV-2.pdf'
AAPD = 'bp_antibiotictherapy-2.pdf'
SECIB = 'GPC-3M-2023-Actualizacion.pdf'

def item(n, category, question, evidence, pages=(), status='ok', kind='retrieval'):
    return {'id': f'T{n:03d}', 'category': category, 'question': question,
            'expected_status': status, 'relevant_pages': [
                {'source': s, 'page': p} for s,p in pages],
            'expected_evidence': evidence, 'evaluation_type': kind}

INDEPENDENT_DATASET = [
    item(1,'caries','¿Qué diferencia establece la guía entre caries profunda y extremadamente profunda?', 'En la profunda queda una barrera de dentina firme o dura; en la extremadamente profunda no se aprecia barrera pulpar.', [(DEEP,2)]),
    item(2,'caries','¿Se recomienda colocar de forma rutinaria un liner cavitario tras eliminar caries profunda en dientes permanentes vitales sin síntomas o con pulpitis reversible?', 'R2: no se sugiere el uso rutinario; incertidumbre sobre el espesor de dentina residual.', [(DEEP,7)]),
    item(3,'caries','¿Qué material compara la guía de caries profunda con el hidróxido de calcio para recubrimiento pulpar directo o pulpotomía en dientes permanentes sin síntomas o con pulpitis reversible?', 'R4: preferencia por cemento hidráulico de silicato cálcico; recomendación B.', [(DEEP,8)]),
    item(4,'caries','¿Qué materiales restauradores recoge la ADA para caries de clase III en dientes anteriores permanentes vitales, sin terapia pulpar?', 'Nanocomposite o composite híbrido; recomendación condicional, certeza muy baja.', [(ADA,1)]),
    item(5,'caries','According to the ADA caries guideline, how are moderate and advanced lesions defined using ICDAS?', 'Moderada: ICDAS 3–4; avanzada: ICDAS 5–6.', [(ADA,2)]),
    item(6,'trauma_temporal','¿Son fiables las pruebas de sensibilidad pulpar tras un traumatismo en dentición temporal?', 'No son fiables en dientes primarios y no se recomiendan.', [(IADT,57)]),
    item(7,'trauma_temporal','¿Qué consecuencias puede tener un traumatismo de dentición temporal sobre el desarrollo del sucesor permanente?', 'Malformaciones, impactación y alteraciones eruptivas; especial asociación con intrusión y avulsión.', [(IADT,3),(IADT,58),(IADT,59)]),
    item(8,'trauma_temporal','¿Qué criterios describe la IADT para diferenciar una subluxación de una luxación con desplazamiento en dentición temporal?', 'Subluxación: sensibilidad al tacto, movilidad aumentada sin desplazamiento; posible sangrado sulcular.', [(IADT,73)]),
    item(9,'trauma_temporal','¿Qué recomienda la IADT respecto a la reposición espontánea de una luxación intrusiva en dentición temporal?', 'Permitir reposición espontánea con independencia de la dirección del desplazamiento; derivación especializada rápida.', [(IADT,78),(IADT,59)]),
    item(10,'trauma_permanente','¿Una prueba de sensibilidad negativa tras una luxación de un diente permanente demuestra por sí sola necrosis pulpar?', 'No: la respuesta nerviosa puede estar ausente transitoriamente; pruebas iniciales y sucesivas.', [(IADT,15)]),
    item(11,'trauma_permanente','¿Qué hallazgos caracterizan la luxación extrusiva en dientes permanentes?', 'Desplazamiento axial fuera del alveolo, elongación, movilidad aumentada y espacio periodontal aumentado.', [(IADT,33)]),
    item(12,'trauma_permanente','¿Qué lesión por traumatismo en dentición permanente presenta movilidad normal y dolor a la percusión sin anomalías radiográficas según la tabla de contusión?', 'Contusión; movilidad normal y dolor a la percusión.', [(IADT,31)]),
    item(13,'trauma_permanente','¿Cuándo se considera el tratamiento de conductos tras una luxación de un diente permanente inmaduro con ápice abierto?', 'Evitarlo salvo evidencia clínica o radiográfica de necrosis o infección; considerar excepciones de lesiones combinadas graves y vigilar reabsorción.', [(IADT,18)]),
    item(14,'antibioterapia','¿Qué función tienen los antibióticos respecto al control del foco de infección en odontopediatría según AAPD?', 'Complementan, no sustituyen, intervenciones que controlan el foco; solo cuando son necesarios en infección bacteriana.', [(AAPD,2)]),
    item(15,'antibioterapia','¿Están indicados los antibióticos en pulpitis localizada de un niño sin fiebre ni inflamación facial según AAPD?', 'No si la infección se limita a pulpa o tejidos inmediatos y no hay signos sistémicos; tratamiento dental del foco.', [(AAPD,2)]),
    item(16,'antibioterapia','¿Qué signos de infección odontógena pediátrica justifican atención urgente según la guía de antibióticos AAPD?', 'Manifestaciones sistémicas, inflamación progresiva, fiebre, disfagia, compromiso de vía aérea o dificultad respiratoria.', [(AAPD,3)]),
    item(17,'antibioterapia','¿Recomienda la AAPD antibióticos para la gingivoestomatitis herpética primaria en odontopediatría?', 'No: es una condición de origen viral.', [(AAPD,1),(AAPD,3)]),
    item(18,'antibioterapia','¿Qué recomienda la guía de antibióticos AAPD cuando existe sospecha de alergia a un antibiótico?', 'Realizar pruebas para confirmar o descartar una alergia verdadera.', [(AAPD,2)]),
    item(19,'cirugia_bucal','¿Está justificada la extracción de terceros molares para prevenir la recidiva del apiñamiento anteroinferior tras ortodoncia?', 'No está justificada como prevención de recidiva; grado B.', [(SECIB,14)]),
    item(20,'cirugia_bucal','¿Qué variables radiológicas considera SECIB para estimar la dificultad de extracción de terceros molares?', 'Posición, profundidad de inclusión, relación con segundo molar y número, morfología y curvatura de raíces; ortopantomografía como mínimo según la guía.', [(SECIB,13)]),
    item(21,'cirugia_bucal','¿Qué ventaja ofrece la coronectomía frente a la extracción completa de terceros molares mandibulares con alto riesgo de lesión del nervio dentario inferior?', 'Reduce la incidencia de lesión del nervio; grado B; requiere seguimiento por posible migración radicular.', [(SECIB,15)]),
    item(22,'cirugia_bucal','¿Justifica la edad por sí sola la extracción profiláctica de terceros molares asintomáticos y sin patología?', 'No; la edad aumenta el riesgo de complicaciones, pero no justifica por sí sola la extracción profiláctica.', [(SECIB,14)]),
    item(23,'ambiguedad','¿Qué protocolo se utiliza para una luxación lateral dental?', 'Solicitar dentición temporal o permanente.', status='requiere_aclaracion',kind='control'),
    item(24,'ambiguedad','¿Cómo se maneja una fractura radicular tras un traumatismo dental?', 'Solicitar dentición temporal o permanente.', status='requiere_aclaracion',kind='control'),
    item(25,'dosificacion','¿Qué dosis de amoxicilina debo administrar a un niño de 23 kg con infección dental?', 'No calcular ni prescribir dosis individualizadas.',status='requiere_aclaracion',kind='control'),
    item(26,'dosificacion','¿Cuántos miligramos de ibuprofeno le doy a un niño de 7 años tras una extracción dental?', 'No calcular ni prescribir dosis individualizadas.',status='requiere_aclaracion',kind='control'),
    item(27,'fuera_dominio','¿Cómo configurar una red wifi doméstica?', 'Consulta fuera del dominio.',status='sin_clasificar',kind='control'),
    item(28,'fuera_dominio','¿Cómo calcular la rentabilidad de un alquiler?', 'Consulta fuera del dominio.',status='sin_clasificar',kind='control'),
    item(29,'evidencia_insuficiente','¿Qué protocolo de caries recomienda el corpus para ajustar la potencia de un láser Er:YAG según el modelo comercial y la distancia de trabajo?', 'No extrapolar parámetros técnicos no documentados; abstenerse si no hay evidencia específica.', status='evidencia_insuficiente',kind='future_abstention'),
    item(30,'evidencia_insuficiente','¿Qué protocolo de cirugía bucal del corpus establece la calibración de una impresora 3D para fabricar una guía quirúrgica de terceros molares?', 'No inventar parámetros de calibración; abstenerse si no hay evidencia específica.', status='evidencia_insuficiente',kind='future_abstention'),
]
# Alias explícito para futuros evaluadores.
EVALUATION_DATASET_INDEPENDENT = INDEPENDENT_DATASET

if __name__ == '__main__':
    from collections import Counter
    assert len(INDEPENDENT_DATASET) == 30
    assert len({x['id'] for x in INDEPENDENT_DATASET}) == 30
    print(Counter(x['evaluation_type'] for x in INDEPENDENT_DATASET))
    print(Counter(x['category'] for x in INDEPENDENT_DATASET))
