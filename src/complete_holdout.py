"""Materializa anotaciones IA provisionales tras inspección textual manual.
No usa predicciones de validadores/modelos como etiquetas; no evalúa el holdout.
"""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parent
# Se conservan las 16 páginas reservadas. Preguntas redactadas individualmente,
# con referencias documentales y negativos de bibliografía/contexto incompleto.
ANNOTATIONS = [
('¿Quién figura como coordinadora científica del capítulo y qué perfil profesional se indica?', 'metadatos_documentales',2,'suficiente','sin_restriccion','indeterminado','Identifica a Rocío Fernández Urrusuno y su perfil de farmacéutica; no es una recomendación clínica.'),
('¿La presencia de caries en terceros molares obliga a extraerlos en cualquier paciente de edad avanzada?', 'bibliografia_hard_negative',1,'insuficiente','sin_restriccion','indeterminado','Solo títulos y referencias de estudios; no contiene una recomendación ni sus condiciones.'),
('¿Cuáles son las indicaciones de exodoncia de un tercer molar con pericoronaritis aguda?', 'bibliografia_hard_negative',1,'insuficiente','sin_restriccion','indeterminado','Hay referencias sobre pericoronaritis e indicaciones, pero no sus resultados ni criterios clínicos.'),
('Según AAPD, ¿qué factores predicen una comunicación con el seno maxilar durante la extracción de terceros molares superiores?', 'restriccion_fuente',1,'insuficiente','incompatible','indeterminado','El documento es SECIB y el texto es bibliográfico, no evidencia AAPD de predictores.'),
('¿Qué dos medicamentos o asociaciones aparecen en las referencias a avisos de seguridad de AEMPS y FDA?', 'lectura_documental',2,'suficiente','sin_restriccion','indeterminado','Se nombran amoxicilina-ácido clavulánico y azitromicina; la pregunta solo pide identificar las referencias.'),
('¿Cómo se confirma o descarta una alergia a penicilina en la consulta odontológica?', 'bibliografia_hard_negative',1,'insuficiente','sin_restriccion','indeterminado','El título de una evaluación económica no proporciona un procedimiento diagnóstico de alergia.'),
('¿Qué medidas concretas recomienda este apartado para reducir el consumo de antibióticos en odontología?', 'bibliografia_hard_negative',1,'insuficiente','sin_restriccion','indeterminado','El fragmento enumera referencias y no describe medidas de actuación.'),
('Además de la edad, ¿qué características de los terceros molares se relacionan con mayor tiempo operatorio en el texto?', 'evidencia_directa',2,'suficiente','sin_restriccion','compatible','El fragmento enumera posición horizontal, número de raíces y cercanía al NDI; no se extrapola a recomendaciones.'),
('De acuerdo con AEMPS, ¿qué pacientes necesitan profilaxis de endocarditis antes de un procedimiento dental?', 'fuente_compatible_evidencia_insuficiente',1,'insuficiente','compatible','indeterminado','El documento AEMPS contiene referencias sobre endocarditis, sin criterios de selección de pacientes.'),
('¿Permite este fragmento afirmar que extraer terceros molares evita el apiñamiento de los incisivos inferiores?', 'negacion_y_bibliografia',1,'insuficiente','sin_restriccion','indeterminado','Los títulos sobre asociación y apiñamiento no incluyen hallazgos que fundamenten esa conclusión.'),
('Conforme a AAPD, ¿qué pauta antibiótica corresponde a una celulitis odontógena pediátrica?', 'fuente_compatible_farmacologia',1,'insuficiente','compatible','indeterminado','Fuente AAPD, pero únicamente bibliografía; no hay pauta ni evidencia suficiente de dosificación.'),
('¿Qué dos sistemas de clasificación de terceros molares se citan en la referencia de Almendros-Marqués y colaboradores?', 'lectura_documental',2,'suficiente','sin_restriccion','indeterminado','El título nombra los sistemas de Pell y Gregory y de Winter; no acredita el rendimiento de cada sistema.'),
('De acuerdo con ADA, ¿cuándo están indicados los antibióticos para dolor pulpar y tumefacción intraoral?', 'restriccion_fuente_cita_secundaria',1,'insuficiente','incompatible','indeterminado','La página AEMPS cita un artículo ADA, pero no reproduce sus recomendaciones; la cita secundaria no convierte la fuente en ADA.'),
('¿Qué lesión traumática y qué circunstancias exactas justifican la derivación urgente mencionada?', 'fragmento_incompleto',1,'insuficiente','sin_restriccion','indeterminado','Se mencionan síntomas respiratorios y derivación, pero faltan sujeto y contexto previo de la recomendación.'),
('En la leyenda de seguimiento de traumatismos, ¿qué significan F y R?', 'leyenda_tabla',2,'suficiente','sin_restriccion','compatible','La leyenda explicita retirada de ferulización y radiografía incluso sin signos o síntomas; no se interpreta la matriz tabular.'),
('¿Qué revista, aplicación y recursos web adicionales menciona IADT para ampliar información sobre traumatismos?', 'recursos_documentales',2,'suficiente','sin_restriccion','compatible','Se enumeran Journal of Dental Traumatology, ToothSOS y recursos web IADT y Dental Trauma Guide; no se verifica la validez de las URL extraídas.'),
]


def main():
    src = ROOT/'data/holdout_candidates_v1.json'
    data = json.loads(src.read_text())
    assert len(data['cases']) == len(ANNOTATIONS) == 16
    cases=[]
    for old, annotation in zip(data['cases'],ANNOTATIONS):
        q,cat,rel,suff,source,clinical,reason=annotation;p=old['passage']
        cases.append({'id':old['id'],'question':q,'category':cat,'chunk_id':p['chunk_id'], 'source':p['source'],'page':p['page'],'passage':p,
                      'labels':{'clinical_incompatibility':clinical,'source_compatibility':source,'semantic_relevance':rel,'semantic_sufficiency':suff,
                                'pharmacological_risk':'indeterminado' if old['id']=='H011' else 'no_detectado', 'human_verified':False,
                                'annotation_reason':reason}, 'annotation_status':'ai_provisional_text_review_not_clinically_verified', 'generation_allowed':False})
    assert len({c['question'] for c in cases})==16
    output={'manifest':{**data['manifest'],'status':'ai_provisional_reserved_holdout_not_used_for_tuning','candidate_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),
                        'annotation_provenance':'Inspección textual y redacción individual por agente IA; no se usaron predicciones como labels.',
                        'clinical_indeterminate':sum(c['labels']['clinical_incompatibility']=='indeterminado' for c in cases),
                        'label_counts':{k:dict(Counter(str(c['labels'][k]) for c in cases)) for k in ('clinical_incompatibility','source_compatibility','semantic_sufficiency')},
                        'quality_limits':['16 pares; cuatro documentos. Predominio de bibliografía y consultas documentales, baja cobertura clínica.',
                                          'Separación de páginas y vecinas comprobada; secciones y similitud semántica residual requieren revisión independiente.',
                                          'Anotador IA participó en desarrollo; no es una evaluación ciega ni un gold standard.',
                                          'Los indeterminados se conservan; no se obliga al binario clínico.']},'cases':cases}
    target=ROOT/'data/holdout_v1_ai_provisional.json'
    with target.open('x') as stream:json.dump(output,stream,ensure_ascii=False,indent=2)
    with (ROOT/'data/holdout_clinical_adjudication.csv').open('x',newline='') as stream:
        fields=['id','question','source','page','text','ai_clinical','ai_source','ai_relevance','ai_sufficiency','ai_reason','adjudicated_clinical','adjudicated_source','adjudicated_relevance','adjudicated_sufficiency','reviewer','reviewed_at','rationale']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for c in cases:
            l=c['labels'];writer.writerow({'id':c['id'],'question':c['question'],'source':c['source'],'page':c['page'],'text':c['passage']['text'],
                'ai_clinical':l['clinical_incompatibility'],'ai_source':l['source_compatibility'],'ai_relevance':l['semantic_relevance'],
                'ai_sufficiency':l['semantic_sufficiency'],'ai_reason':l['annotation_reason']})
    print(json.dumps(output['manifest']['label_counts'],ensure_ascii=False,indent=2))


if __name__=='__main__':main()
