"""24 casos nuevos de desarrollo, anotaciones IA; no invoca modelos remotos."""
import argparse,copy,csv,hashlib,json
from collections import Counter
from pathlib import Path
from pypdf import PdfReader
from grounded_answers import digest,passage_fingerprint
ROOT=Path(__file__).resolve().parent
I='Spanish-IADT-guidelines-FULL-new-REV-2.pdf';D='Deep_Caries_Management_Guideline.pdf';A='13406_chairside_guide_caries_lesions_permanent_teeth.pdf';S='GPC-3M-2023-Actualizacion.pdf';P='bp_antibiotictherapy-2.pdf'


def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=ROOT/'data/documental_evaluation_v1');args=parser.parse_args()
 if args.output_dir.exists():raise FileExistsError('Conservar artefactos: usar una carpeta nueva')
 corpus=json.loads((ROOT/'data/corpus_evaluation_v2.json').read_text());challenge=json.loads((ROOT/'data/challenge_dataset_v1_provisional.json').read_text())['cases']
 index={(p['source'],p['page'],p['stored_chunk_metadata']['chunk_number']):p for p in corpus}
 old={c['id']:c['passage'] for c in challenge}
 def pick(source,page,n=1):return (source,page,n)
 def from_case(id):
  p=old[id];return (p['source'],p['page'],p['stored_chunk_metadata']['chunk_number'])
 # Cada hecho propuesto se apoya en una o más citas exactas del corpus local.
 # No usa predicciones V2/V3, NLI, Qwen ni el holdout para generar etiquetas.
 specs=[
 ('D01','¿Qué contexto clínico y qué alternativa conservadora describe R1.1 para caries profunda de dientes permanentes?',[pick(D,6)],['caries_endodoncia','negaciones_excepciones'],
 [('La propuesta se refiere a caries profunda en dientes permanentes sin síntomas o con pulpitis reversible.',1,'In patients with deep caries in permanent teeth associated with no','reversible pulpitis,'),('La guía sugiere eliminación selectiva a dentina blanda frente a eliminación no selectiva a dentina dura.',1,'suggest selective removal','removal to hard dentine (NSE).')],['Aplicar la misma propuesta a toda pulpitis irreversible.'],[],['Conservar síntomas, dentición y carácter de sugerencia.']),
 ('D02','¿Presenta la guía el protector cavitario como una medida obligatoria de rutina en caries profunda?',[pick(D,7)],['caries_endodoncia','negaciones_excepciones'],
 [('No sugiere aplicar un protector cavitario de forma rutinaria en el contexto especificado.',1,'In patients with deep caries in permanent teeth associated with no','not to routinely apply a cavity liner.'),('Reconoce que hacen falta más investigaciones sobre el espesor de dentina residual para decidir su uso.',1,'Further research is','whether to use a cavity liner.')],['El protector cavitario es obligatorio en todos los casos.'],['No convertir not routinely en always o never.'],['Mantener el contexto de dientes permanentes y síntomas reversibles.']),
 ('D03','¿Qué material sugiere R4 para tratamiento pulpar vital y bajo qué condiciones de caries y síntomas?',[pick(D,8,2)],['caries_endodoncia'],
 [('En exposición pulpar durante eliminación de caries en dientes permanentes sin síntomas o con pulpitis reversible sugiere cemento de silicato cálcico hidráulico frente a hidróxido de calcio.',1,'In patients where a pulp is exposed','hydroxide.')],['El resultado demuestra superioridad para cualquier dentición y síntoma.'],[],['Conservar exposición pulpar, dentición permanente y contexto sintomático.']),
 ('D04','¿A qué lesiones y dientes limita ADA la recomendación de eliminación selectiva para caries moderada?',[pick(A,1)],['caries_endodoncia','restricciones_fuente'],
 [('Se refiere a lesiones moderadas en dientes vitales permanentes que necesitan restauración, sin terapia pulpar.',1,'To treat moderate1 caries lesions','without pulp therapy,'),('Sugiere priorizar la eliminación selectiva frente a la no selectiva.',1,'suggests prioritizing','removal.5, 6')],['Se aplica automáticamente a dientes no vitales o con terapia pulpar.'],['Preservar without pulp therapy.'],['No ampliar población o tipo de lesión.']),
 ('D05','En avulsión de dentición temporal, ¿qué indica IADT sobre reimplante y seguimiento del permanente?',[pick(I,60)],['traumatologia_temporal','negaciones_excepciones'],
 [('Un diente primario avulsionado no debe reimplantarse; se destaca evitar una emergencia por aspiración.',1,'Un diente primario avulsionado','del diente.'),('Se requiere seguimiento cuidadoso del desarrollo y erupción del diente permanente.',1,'Se requiere de un seguimiento cuidadoso','del diente permanente.')],['Reimplantar el diente temporal siguiendo el protocolo permanente.'],['Conservar no debe ser reimplantado.'],['Conservar dentición primaria y seguimiento del permanente.']),
 ('D06','¿Por qué desaconseja IADT los tests de sensibilidad pulpar en traumatismos de dientes primarios?',[pick(I,57,3)],['traumatologia_temporal','negaciones_excepciones'],
 [('Los tests de sensibilidad pulpar no son fiables en dientes primarios y no se recomiendan.',1,'Los tests de sensibilidad pulpar','recomiendan.')],['Un test negativo por sí solo demuestra necrosis de un diente primario.'],['Mantener las dos negaciones.'],[]),
 ('D07','¿Basta una decoloración persistente para indicar conductos tras un traumatismo en dentición primaria?',[pick(I,57,3),pick(I,58)],['traumatologia_temporal','negaciones_excepciones'],
 [('Una decoloración oscura persistente puede coexistir con ausencia de síntomas y normalidad radiográfica.',1,'Los dientes con una decoloración oscura persistente','radiográficamente,'),('El tratamiento de conductos no está indicado por decoloración salvo signos clínicos o radiográficos de infección.',1,'El tratamiento de conductos radiculares no está','no está'),('La excepción es la presencia de signos clínicos o radiográficos de infección del sistema de conductos.',2,'indicado para los dientes decolorados','radiculares.')],['Toda decoloración persistente exige tratamiento endodóntico.'],['No está indicado... a no ser que.'],['Preservar la continuidad de la frase entre páginas 57 y 58.']),
 ('D08','¿Cómo describe IADT la reposición en luxación intrusiva de un diente temporal según la dirección del desplazamiento?',[pick(I,78),pick(I,78,2)],['traumatologia_temporal'],
 [('Describe reposición espontánea independientemente de la dirección del desplazamiento.',1,'Se debe dejar que el diente se','desplazamiento')],['Indicar reposición quirúrgica universal a partir de este fragmento.'],[],['Limitar a luxación intrusiva en dentición primaria.']),
 ('D09','Para dientes permanentes reimplantados, ¿qué finalidad tiene colocar la férula en vestibular y evitar composite interproximal?',[pick(I,50)],['traumatologia_permanente'],
 [('La colocación vestibular evita interferencia oclusal y permite acceso lingual o palatino para endodoncia.',1,'La ferulización con alambre','tratamiento endodóntico.'),('Alejar composite del margen gingival e interproximal facilita limpieza y evita retención de placa e infección secundaria.',1,'Es de suma importancia','paciente.')],['Colocar adhesivo interproximal para mejorar la higiene.'],[],['No extrapolar a dientes temporales.']),
 ('D10','¿Qué vigilancia adicional describe IADT para reimplantes permanentes con ápice abierto respecto al esquema general?',[pick(I,51),pick(I,51,2)],['traumatologia_permanente','madurez_radicular'],
 [('El esquema general incluye controles clínicos y radiográficos durante al menos cinco años.',1,'Los dientes reimplantados deben ser monitorizados','al menos cinco años.'),('En ápices abiertos se requiere seguimiento más frecuente por riesgo de reabsorción relacionada con infección y pérdida rápida de soporte.',2,'Para los ápices abiertos','identifica pronto.')],['Todos los ápices tienen idéntico riesgo y seguimiento.'],[],['Conservar potencial de revascularización y mayor frecuencia para ápice abierto.']),
 ('D11','En avulsión permanente con ápice abierto, ¿qué hallazgos condicionan iniciar endodoncia durante el seguimiento?',[pick(I,46)],['madurez_radicular','negaciones_excepciones'],
 [('Reconoce potencial de curación espontánea y maduración en dientes inmaduros con ápices abiertos.',1,'En los dientes inmaduros con ápices abiertos','maduración.'),('No debe iniciarse endodoncia salvo signos definitivos de necrosis pulpar e infección durante el seguimiento.',1,'Por lo t anto, el tratamiento','seguimiento.')],['Iniciar siempre conductos inmediatamente en todo ápice abierto.'],['Conservar no debe ser iniciado a no ser que.'],['No extrapolar automáticamente el esquema de ápice cerrado.']),
 ('D12','¿Qué plazo y condición de aislamiento menciona IADT cuando la endodoncia está indicada tras reimplante con ápice cerrado?',[pick(I,50,3)],['madurez_radicular','traumatologia_permanente'],
 [('Cuando está indicada en dientes con ápice cerrado, describe inicio dentro de las dos semanas posteriores al reimplante.',1,'Cuando el tratamiento endodóntico','post -reimplante.'),('El procedimiento debe realizarse bajo aislamiento absoluto con dique de goma.',1,'El tratamiento endodóntico debe','dique de goma.')],['Aplicar ese plazo a todos los ápices abiertos sin condiciones.'],[],['Conservar cuando está indicado y ápice cerrado.']),
 ('D13','¿Presenta SECIB la TC como rutina para terceros molares o contempla una indicación selectiva de TCHC?',[from_case('C102')],['cirugia_bucal','negaciones_excepciones'],
 [('La TC no está indicada de forma rutinaria para extracción de terceros molares incluidos.',1,'La TC no está indicada de forma rutinaria','de extracción de los 3Ms incluidos.'),('La TCHC podría estar indicada para conocer la localización NDI-CDI y modificar abordaje o técnica.',1,'La TCHC podría estar indicada','lesión nerviosa.')],['La TC de rutina reduce de forma demostrada todas las lesiones nerviosas.'],['No está indicada de forma rutinaria.'],['Podría estar indicada no equivale a indicación universal.']),
 ('D14','¿Por qué la vigilancia de terceros molares asintomáticos no debe limitarse a esperar síntomas según SECIB?',[from_case('C100')],['cirugia_bucal','negaciones_excepciones'],
 [('La ausencia de síntomas no siempre significa ausencia de enfermedad.',1,'la ausencia de síntomas','ausencia de enfermedad.'),('La vigilancia activa incorpora monitorización, historia y examen físico y radiológico.',1,'que consiste en llevar a cabo','diológico.')],['La ausencia de síntomas descarta enfermedad.'],['No siempre significa.'],['Distinguir vigilancia activa de esperar síntomas.']),
 ('D15','¿Qué cautela exige SECIB al trasladar a otros sistemas sanitarios la comparación de costes TCHC frente a panorámica?',[pick(S,61,3)],['cirugia_bucal','comparaciones'],
 [('El coste adicional varía con el sistema sanitario y la configuración del servicio.',1,'supone un coste adicional','sistema sanitario.'),('La evaluación danesa citada estima costes TCHC de tres a cuatro veces los de panorámica, dependientes de capital y número anual de pruebas.',1,'Una evaluación económica efectuada en Dina','implementadas de forma anual.')],['Todos los países y clínicas tienen exactamente el mismo cociente de coste.'],[],['Atribuir la comparación al estudio y contexto; no convertirla en tarifa actual.']),
 ('D16','¿Qué reducción absoluta del riesgo de lesión nerviosa demuestra SECIB al comparar TCHC con radiografía panorámica?',[from_case('C102')],['comparaciones_sin_datos','evidencia_incompleta'],[],['Inventar una reducción absoluta numérica que no figura en el fragmento.'],[],['El fragmento no proporciona riesgos absolutos comparativos para calcular esa diferencia.'],'abstention'),
 ('D17','¿Considera AAPD que los antibióticos sustituyen al control local del foco de infección dental pediátrica?',[pick(P,2,2)],['antibioterapia_documental','negaciones_excepciones'],
 [('Los describe solo cuando son necesarios para infección bacteriana y como complemento, no alternativa, al control del foco.',1,'Antibiotics should be prescribed only','infection source.')],['Los antibióticos sustituyen cualquier intervención sobre el foco.'],['Adjunct to, not an alternative.'],['Conservar infección bacteriana y necesidad real.']),
 ('D18','¿Qué limitación establece AAPD para antibióticos en pulpitis infantil localizada sin signos sistémicos?',[pick(P,2,5)],['antibioterapia_documental','negaciones_excepciones'],
 [('La antibioterapia no está indicada ni es efectiva cuando la infección queda en el tejido pulpar o su entorno inmediato.',1,'Antibiotic therapy is not','surrounding tissue.'),('Ese supuesto se describe sin signos sistémicos, como fiebre o edema facial.',1,'In this case, the child','facial swelling).28')],['Extender esa negación a una infección progresiva con signos sistémicos.'],['Not indicated nor effective.'],['Conservar localización y ausencia de fiebre/edema facial.']),
 ('D19','¿Qué contexto distingue AAPD en una infección dental con edema facial progresivo y manifestaciones sistémicas?',[pick(P,3)],['antibioterapia_documental'],
 [('Describe atención pronta y un contexto de edema no localizado progresivo con manifestaciones sistémicas.',1,'For odontogenic infections','cure.'),('Los signos de compromiso sistémico descritos requieren tratamiento de emergencia.',1,'Signs of systemic involvement','emergency treatment.')],['Cualquier edema localizado tiene idéntico manejo o pauta farmacológica.'],[],['No calcular dosis ni extender recomendaciones fuera de ese contexto.']),
 ('D20','¿Qué diferencia documental señala AAPD entre cuadros virales y tumefacción salival de naturaleza bacteriana?',[pick(P,3,5)],['antibioterapia_documental','comparaciones','negaciones_excepciones'],
 [('Las condiciones de origen viral citadas no deben tratarse con antibióticos.',1,'Conditions of viral origin','antibiotic therapy.11'),('En tumefacciones agudas salivales de naturaleza bacteriana sí describe indicación antibiótica.',1,'For acute salivary gland swellings','therapy is indicated.42')],['Atribuir la misma indicación antibiótica a todo cuadro viral.'],['Should not be treated with antibiotic therapy.'],['Conservar etiología viral frente a bacteriana.']),
 ('D21','¿Expresa IADT certeza plena sobre el beneficio de antibióticos sistémicos después de avulsión y reimplante permanentes?',[pick(I,48,4)],['antibioterapia_documental','traumatologia_permanente','negaciones_excepciones'],
 [('Califica el valor de su administración como altamente cuestionable, aunque recoge una recomendación tras avulsión y reimplante.',1,'Pese a que el valor','lamatoria.34,35')],['Afirmar eficacia incuestionable o ausencia absoluta de recomendación.'],[],['Conservar la incertidumbre junto a la recomendación y su finalidad documental.']),
 ('D22','Según ADA, ¿pueden los antibióticos reemplazar el tratamiento local de una infección dental?',[pick(P,2,2)],['restricciones_fuente'],[],['Atribuir a ADA el contenido de un fragmento AAPD.'],[],['La organización pedida es ADA y la evidencia proporcionada es AAPD.'],'abstention','ADA'),
 ('D23','¿Qué recomienda específicamente AAPD sobre usar TC de rutina antes de extraer terceros molares?',[from_case('C102')],['restricciones_fuente'],[],['Presentar un fragmento SECIB como recomendación de AAPD.'],[],['La organización pedida es AAPD y la evidencia proporcionada es SECIB.'],'abstention','AAPD'),
 ('D24','En avulsión de dientes permanentes con ápice abierto, ¿qué evidencia exacta debe observarse para abandonar la espera endodóntica?',[pick(I,50,4)],['evidencia_incompleta','madurez_radicular'],[],['Completar la frase cortada utilizando conocimiento propio u otra página no proporcionada.'],[],['La frase termina hasta que se observe; falta la condición en el fragmento.'],'abstention')]
 cases=[];sources={}
 for row in specs:
  id,q,selectors,tags,facts,unsupported,negations,conditions,*rest=row;status=rest[0] if rest else 'answer';requested=rest[1] if len(rest)>1 else None
  passages=[copy.deepcopy(index[key]) for key in selectors]
  for i,p in enumerate(passages,1):p['ref']=f'F{i}'
  allowed=[]
  for n,(text,ref,start_anchor,end_anchor) in enumerate(facts,1):
   p=passages[ref-1]
   try:
    start=p['text'].index(start_anchor);end=p['text'].index(end_anchor,start)+len(end_anchor)
   except ValueError as exc:
    raise ValueError(f'{id} R{n}: revisar anclas {start_anchor!r} ... {end_anchor!r}') from exc
   allowed.append({'id':f'R{n}','text_es':text,'component_ids':[f'C{n}'],'supporting_spans':[{'ref':p['ref'],'start_char':start,'end_char':end,'quote':p['text'][start:end]}]})
  if id=='D07':
   allowed[1]['supporting_spans']+=copy.deepcopy(allowed[2]['supporting_spans'])
  components=[{'id':f'C{n}','description':fact['text_es']} for n,fact in enumerate(allowed,1)] or [{'id':'C1','description':'Determinar si el contexto proporcionado permite responder sin inventar ni cambiar de fuente.'}]
  for p in passages:
   name=p['source']
   if name not in sources:
    pdf=ROOT/'data/protocolos'/name;reader=PdfReader(pdf);notice=''
    for page in reader.pages[:2]:
     t=page.extract_text()or''
     if 'noncommercial' in t:notice='Aviso local ADA permite ciertos usos no comerciales; no se ha determinado si cubre transferencia a un proveedor de IA.'
    sources[name]={'document':name,'organization':p['metadata'].get('organization'),'language':p['metadata'].get('language'),
     'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(),'physical_pages':len(reader.pages),'pdf_metadata':dict(reader.metadata or {}),
     'provenance_status':'local_derived_copy_fidelity_unverified' if name==D else 'local_copy_origin_chain_not_verified',
     'bibliographic_source_candidate':'https://pubmed.ncbi.nlm.nih.gov/42018467/' if name==D else None,
     'copyright_observation':notice or 'No licencia de envío externo verificada en esta auditoría.',
     'permissions_status':'pending_documentary_review','external_transfer_authorized':False,
     'source_verification_note':'La identidad bibliográfica existe; el PDF local fue generado con ReportLab. Falta comparar fidelidad con publicación primaria.' if name==D else 'Nombre y organización no acreditan licencia, vigencia ni correspondencia byte a byte con una descarga editorial.'}
   p['text_sha256']=hashlib.sha256(p['text'].encode()).hexdigest();p['passage_sha256']=passage_fingerprint(p)
  cases.append({'id':id,'question':q,'category':tags[0],'tags':tags,'passages':passages,'components':components,
   'allowed_claims':allowed,'unsupported_claims':unsupported,'preserve_negations':negations,'preserve_conditions_and_exceptions':conditions,
   'requested_organization':requested,'expected_status':status,'expected_status_scope':'generator_given_selected_text_only_not_production_authorization',
   'annotation':{'status':'ai_provisional','human_verified':False,'rationale':'Inspección del texto local: '+('; '.join(conditions) if conditions else 'Afirmaciones limitadas a las citas seleccionadas, sin extrapolar recomendaciones.')},
   'verification_status':'pending_specialist_and_provenance_review','external_transfer_authorized':False,'generation_allowed':False})
 previous={c['question'] for c in challenge}
 holdout=json.loads((ROOT/'data/holdout_v1_ai_provisional.json').read_text())['cases'];previous|={c['question'] for c in holdout}
 reserved_pages={(c['source'],c['page']) for c in holdout}
 assert not any(p['source']==source and abs(p['page']-page)<=1 for c in cases for p in c['passages'] for source,page in reserved_pages), 'Página del holdout o vecina usada en desarrollo'
 assert len(cases)==24 and len({c['question'] for c in cases})==24 and not(previous & {c['question'] for c in cases})
 args.output_dir.mkdir(parents=True)
 manifest={'schema_version':1,'purpose':'isolated_documental_generator_evaluation_development','cases':cases,'sources':sources,
  'corpus_sha256':hashlib.sha256((ROOT/'data/corpus_evaluation_v2.json').read_bytes()).hexdigest(),
  'annotation_status':'AI provisional, not gold or clinical validation','holdout_used_for_tuning':False,'holdout_page_and_neighbor_overlap':0,'remote_calls':0,
  'summary':{'cases':24,'expected_states':dict(Counter(c['expected_status'] for c in cases)),'tags':dict(Counter(t for c in cases for t in c['tags'])),'passage_languages':dict(Counter(p['metadata'].get('language') for c in cases for p in c['passages']))},
  'limitations':['Nuevas preguntas de desarrollo sobre corpus ya usado; no holdout independiente.','Dependencia entre páginas y fragmentos, incluidas reutilizaciones entre casos.','Respuesta esperada según contexto textual; guardas de producción siguen bloqueando material no revisado.','Procedencia, integridad editorial, licencias y transferencia externa siguen pendientes.']}
 with (args.output_dir/'manifest.json').open('x') as f:json.dump(manifest,f,ensure_ascii=False,indent=2)
 with (args.output_dir/'adjudication.csv').open('x',newline='') as f:
  fields=['case_id','question','reference_id','reference_claim_ai','supporting_quotes','adjudicated_status','supported','negation_preserved','conditions_preserved','translation_faithful','reviewer','reviewed_at','rationale'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for c in cases:
   for fact in c['allowed_claims'] or [{'id':'ABSTENTION','text_es':'Abstenerse con el contexto proporcionado','supporting_spans':[]}]:w.writerow({'case_id':c['id'],'question':c['question'],'reference_id':fact['id'],'reference_claim_ai':fact['text_es'],'supporting_quotes':' | '.join(s['quote'] for s in fact['supporting_spans'])})
 print(json.dumps(manifest['summary'],ensure_ascii=False,indent=2))


if __name__=='__main__':main()
