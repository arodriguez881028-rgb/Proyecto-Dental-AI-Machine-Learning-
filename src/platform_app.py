"""Dental AI: independent local Knowledge and Vision pipelines, shared interface."""
from pathlib import Path
from io import BytesIO
import json,os,base64,time,hashlib
import streamlit as st
import pandas as pd
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Dental AI · Knowledge & Vision',page_icon='🦷',layout='wide',initial_sidebar_state='expanded')
os.environ['OLLAMA_BASE_URL']='http://127.0.0.1:11434'

st.markdown('''<style>
.stApp{background:#f5f8fc;color:#17283f} [data-testid="stHeader"]{background:#f5f8fc;color:#17283f} [data-testid="stWidgetLabel"] p{color:#17283f} [data-testid="stSidebar"]{background:#10233f} [data-testid="stSidebar"] *{color:#e6edf7}
.block-container{max-width:1320px;padding-top:4.5rem;padding-bottom:3rem} h1,h2,h3{color:#10233f;letter-spacing:-.02em}
.hero{padding:32px 38px;background:#10233f;color:#fff;border-radius:20px;margin:6px 0 25px}.hero h1{color:#fff;font-size:3.3rem;margin:0}.hero p{color:#c8d6e8;font-size:1.13rem;max-width:800px}
.eyebrow{font-size:.77rem;letter-spacing:.16em;font-weight:700;color:#5eead4}.module{padding:28px;background:white;border:1px solid #dfe7f1;border-radius:16px;min-height:230px;margin-bottom:12px}.module h2{margin-top:5px}.module.knowledge{border-top:5px solid #0c8b87}.module.vision{border-top:5px solid #7c5cce}
.muted{color:#586c84;font-size:.95rem}.status{font-size:.83rem;font-weight:600}.status.knowledge{color:#087e7a}.status.vision{color:#7650b6}
[data-testid="stMetric"]{background:#fff;border:1px solid #dfe7f1;border-radius:12px;padding:14px}
.stButton>button{background:white;color:#17283f;border:1px solid #dfe7f1;border-radius:9px}.stButton>button[kind="primary"]{background:#087e7a;color:white;border:0}[data-testid="stMetric"] *{color:#17283f !important}.stAlert{border-radius:10px}
</style>''',unsafe_allow_html=True)
PAGES=['Inicio','Dental AI Knowledge','Dental AI Vision','Model Evaluation Dashboard','Arquitectura y metodología']
with st.sidebar:
    st.markdown('## 🦷 Dental AI')
    st.caption('NLP y Computer Vision')
    page=st.radio('Navegación',PAGES,key='platform_page')
    st.divider()
    st.caption('Prototipo educativo y experimental')
    st.caption('Procesamiento local. Generación clínica desactivada.')
    st.caption('Defensa · 10 diciembre 2026')

def read_json(path):
    try:return json.loads((ROOT/path).read_text())
    except (OSError,ValueError):return None

def go(name):st.session_state.platform_page=name

def title(name,description):
    st.title(name);st.markdown(f'<p class="muted">{description}</p>',unsafe_allow_html=True)

def home():
    st.markdown('''<div class="hero"><div class="eyebrow">INTELIGENCIA ARTIFICIAL APLICADA A LA ODONTOLOGÍA</div><h1>Dental AI</h1><p>Explora evidencia documental y resultados experimentales de visión artificial desde una plataforma local.</p></div>''',unsafe_allow_html=True)
    a,b=st.columns(2,gap='large')
    with a:
        st.markdown('''<div class="module knowledge"><div class="status knowledge">KNOWLEDGE · RECUPERACIÓN LOCAL</div><h2>Consulta las fuentes</h2><p>Busca fragmentos odontológicos y revisa su documento, página y procedencia.</p><p class="muted">MVP extractivo. La generación clínica permanece desactivada.</p></div>''',unsafe_allow_html=True)
        st.button('Abrir Knowledge',on_click=go,args=('Dental AI Knowledge',),width='stretch',type='primary')
    with b:
        # Lightweight existence checks only. No torch, Ultralytics or Ollama import.
        from vision_adapter import availability
        state=availability();label='Preparado para inferencia local' if state['available'] else 'Requiere pesos o entorno local'
        st.markdown(f'''<div class="module vision"><div class="status vision">VISION · DETECTOR EXPERIMENTAL</div><h2>Explora las predicciones</h2><p>Analiza panorámicas compatibles y revisa las cajas y puntuaciones que produce el modelo.</p><p class="muted">{label}. Modelos experimentales de patología y numeración FDI.</p></div>''',unsafe_allow_html=True)
        st.button('Abrir Vision',on_click=go,args=('Dental AI Vision',),width='stretch')
    st.write('')
    a,b,c=st.columns(3)
    a.metric('Módulos independientes','2');b.metric('Entrenamientos Vision localizados','20');c.metric('Generación clínica','Desactivada')
    st.button('Consultar evaluación y limitaciones',on_click=go,args=('Model Evaluation Dashboard',))
    st.info('Software educativo y experimental. Las salidas no constituyen diagnósticos ni recomendaciones de tratamiento.')

def show_passages(passages):
    for i,p in enumerate(passages):
        source=p.get('source','Fuente no identificada');page=p.get('page');location=f'página {page}' if page else p.get('metadata',{}).get('section','sección no registrada')
        with st.expander(f"{i+1}. [{p.get('ref','')}] {source} · {location}",expanded=i==0):
            st.text(p.get('text',''))
            st.caption('Fragmento original recuperado. Su pertinencia no equivale a suficiencia clínica.')
            v=p.get('evidence_validation',{})
            if v.get('status')=='excluded':st.warning('El validador ha marcado incompatibilidades en este fragmento.')
            from source_quality import notice_for
            notice=notice_for(source)
            if notice:
                st.warning(notice['message'])
                if notice.get('current_source_url'):st.link_button('Consultar procedencia editorial',notice['current_source_url'])
            scores={k:p[k] for k in ['score','rrf_score','rerank_score','vector_rank','lexical_rank','retrieval_method'] if k in p}
            if scores:
                st.caption('Puntuaciones de recuperación, sin interpretación como probabilidades clínicas.');st.json(scores,expanded=False)
            pdf=ROOT/'data/protocolos'/source
            if Path(source).name==source and pdf.is_file():st.download_button('Abrir documento original',pdf.read_bytes(),file_name=source,mime='application/pdf',key=f'doc-{i}')

def cancel_local_draft(clear=True):
    job=st.session_state.pop('knowledge_draft_job',None)
    if job is not None:job.cancel()
    if clear:
        st.session_state.pop('knowledge_draft',None);st.session_state.pop('knowledge_draft_error',None)

def on_local_generator_toggle():
    st.session_state.knowledge_generation_enabled=bool(st.session_state.get('knowledge_gen_toggle'))
    cancel_local_draft()

def start_local_draft(record):
    from local_documentary_draft import LocalDraftJob,prepare_request,LocalDraftError
    cancel_local_draft()
    if not st.session_state.get('knowledge_generation_enabled'):return
    if record.get('archived') or record['result'].get('status')!='retrieved':
        st.session_state.knowledge_draft_error='Primero realiza una búsqueda local con fragmentos compatibles.';return
    try:st.session_state.knowledge_draft_job=LocalDraftJob(prepare_request(record['query'],record['result'].get('passages',[])))
    except (LocalDraftError,OSError) as exc:st.session_state.knowledge_draft_error=str(exc)

@st.fragment(run_every='1s')
def local_draft_panel():
    if not st.session_state.get('knowledge_generation_enabled'):return
    if job:=st.session_state.get('knowledge_draft_job'):
        if job.poll():
            if job.error:st.session_state.knowledge_draft_error=job.error
            elif job.result:st.session_state.knowledge_draft={'payload':job.result,'sources':job.request['passages'],'query':job.request['question']}
            st.session_state.pop('knowledge_draft_job',None)
        else:
            st.info(f'Generando borrador local con qwen3:1.7b… {time.monotonic()-job.started:.0f} s. Puedes apagar el interruptor para cancelarlo.')
    if error:=st.session_state.get('knowledge_draft_error'):st.warning(error)
    if draft:=st.session_state.get('knowledge_draft'):
        st.subheader('Borrador generado localmente')
        st.warning('EXPERIMENTAL · Puede omitir condiciones o introducir afirmaciones sin respaldo, aunque las referencias existan. Comprueba el contenido frente a los fragmentos originales.')
        payload=draft['payload'];lookup={p['ref']:p for p in draft['sources']}
        from html import escape
        def plain(text):st.markdown('<div style="white-space:pre-wrap;line-height:1.6;margin:0.6rem 0">'+escape(text).replace('\n','<br>')+'</div>',unsafe_allow_html=True)
        if payload['status']=='insufficient':plain(payload['limitation'] or 'Los fragmentos no bastan para redactar el borrador.')
        else:
            for paragraph in payload['paragraphs']:
                plain(paragraph['text'])
                st.caption(' · '.join(f"[{ref}] {lookup[ref]['source']} · página {lookup[ref]['page']}" for ref in paragraph['refs']))
            if payload['limitation']:plain('Límite indicado por el modelo: '+payload['limitation'])
        st.caption('Se verifica que los IDs citados existan entre los fragmentos enviados; eso no demuestra que la paráfrasis esté respaldada semánticamente. Modelo local: '+payload['model'])

def use_third_molar_example():
    st.session_state.knowledge_query_input='Protocolo para terceros molares incluidos'

def get_prepared_answer(question):
    import prepared_answers
    # A running Streamlit session can retain the module from before this API
    # was added. Refresh that older module instead of failing at a new import.
    if (getattr(prepared_answers,'PREPARED_ANSWERS_VERSION',None)!=2
            or not callable(getattr(prepared_answers,'prepared_answer_for',None))):
        import importlib
        importlib.invalidate_caches()
        prepared_answers=importlib.reload(prepared_answers)
    return prepared_answers.prepared_answer_for(question)

def prepared_answer_panel(record):
    if record.get('archived'):return False
    answer=get_prepared_answer(record['query'])
    if not answer:return False
    cancel_local_draft()
    st.subheader(f"Respuesta {answer['number']} · {answer['title']}")
    try:text=answer['path'].read_text(encoding='utf-8')
    except OSError:
        st.error('No se puede leer el archivo de la respuesta.');return True
    if answer['markdown']:
        st.markdown(text,unsafe_allow_html=False)
    else:
        from html import escape
        st.markdown('<div style="white-space:pre-wrap;line-height:1.6;margin:1rem 0">'+escape(text)+'</div>',unsafe_allow_html=True)
    return True

def knowledge():
    title('Dental AI Knowledge','Recuperación híbrida local con embeddings, FTS5, RRF y reranking. Evidencias originales del corpus congelado.')
    enabled=st.toggle('Activar generativo local (experimental)',value=st.session_state.get('knowledge_generation_enabled',False),key='knowledge_gen_toggle',on_change=on_local_generator_toggle)
    st.session_state.knowledge_generation_enabled=enabled
    with st.expander('Preguntas de ejemplo y documento para descargar'):
        st.write('Respuesta preparada 1 · Protocolo de avulsión de diente permanente')
        st.code('Protocolo avulsión',language=None)
        st.caption('Salida directa del texto guardado.')
        st.write('Respuesta preparada 2 · Protocolo de caries profunda')
        st.code('Protocolo caries profunda',language=None)
        st.caption('Salida directa del texto guardado.')
        st.write('Respuesta preparada 3 · Protocolo para terceros molares incluidos')
        st.code('Protocolo para terceros molares incluidos',language=None)
        st.caption('Salida directa del texto guardado. También admite «Protocolo para terceros molares».')
        st.write('Respuesta preparada 4 · Protocolo de absceso periapical')
        st.code('Protocolo absceso periapical',language=None)
        st.caption('Salida directa del texto guardado.')
        st.write('No hay una lista cerrada. Estas consultas se han comprobado con el corpus actual:')
        for q in ['Protocolo caries profunda','Protocolo para terceros molares incluidos','Protocolo para diente incluido','Protocolo de avulsión de diente permanente']:
            st.code(q,language=None)
        guide=ROOT/'PREGUNTAS_DENTAL_AI.txt'
        if guide.is_file():st.download_button('Descargar lista de preguntas',guide.read_bytes(),file_name='Preguntas_Dental_AI_Knowledge.txt',mime='text/plain')
    with st.form('knowledge_query'):
        query=st.text_input('Consulta documental',placeholder='Protocolo caries profunda',max_chars=1200,key='knowledge_query_input')
        submit=st.form_submit_button('Buscar y generar borrador local' if enabled else 'Buscar evidencias',type='primary')
    if submit:
        if not query.strip():st.warning('Escribe una consulta para buscar.');return
        cancel_local_draft()
        if answer:=get_prepared_answer(query):
            st.session_state.knowledge_result=dict(
                result={'status':'prepared','generation_allowed':False,'passages':[],
                        'origin':'user_supplied_text','prepared_answer_number':answer['number']},
                seconds=0.,query=query,archived=False)
        else:
            from rag_app import run_query
            start=time.perf_counter()
            with st.spinner('Recuperando evidencia desde el índice local…'):
                result=run_query(query,ROOT/'data/indice_v2.sqlite3',mode='retrieval',review_store=None)
            if result.get('generation_allowed') or result.get('status')=='answer':st.error('El resultado no corresponde al modo extractivo permitido.');return
            st.session_state.knowledge_result=dict(result=result,seconds=time.perf_counter()-start,query=query,archived=False)
            if enabled and result.get('status')=='retrieved':start_local_draft(st.session_state.knowledge_result)
    if record:=st.session_state.get('knowledge_result'):
        if prepared_answer_panel(record):return
    if st.button('Ver ejemplo documental offline archivado'):
        cancel_local_draft()
        example=read_json('platform/checkpoints/offline_documentary_example.json')
        if example:st.session_state.knowledge_result={**example,'archived':True}
        else:st.warning('No está disponible el ejemplo archivado. Puedes utilizar la búsqueda local.')
    if record:=st.session_state.get('knowledge_result'):
        if record['archived']:st.warning('REPRODUCCIÓN ARCHIVADA. Esta acción no realiza una búsqueda en directo.')
        st.caption('Consulta: '+record['query']);r=record['result'];st.write(r.get('message','Sin resultados'))
        a,b,c=st.columns(3);a.metric('Fragmentos',len(r.get('passages',[])));b.metric('Tiempo local registrado',f"{record['seconds']:.3f} s");c.metric('Generativo local','Activado' if enabled else 'Apagado')
        if r.get('status')=='abstention' or not r.get('passages'):st.info('La consulta requiere aclaración, no tiene evidencia disponible o el servicio local no está operativo.')
        if r.get('reason')=='error_tecnico':
            from local_services import ollama_status,ensure_ollama
            service=ollama_status(timeout=1)
            if not service['available']:
                st.error('Ollama local no está activo. La búsqueda necesita el modelo de embeddings para consultar el índice.')
                if st.button('Iniciar Ollama local'):
                    with st.spinner('Iniciando Ollama local…'):recovered=ensure_ollama()
                    if recovered['available']:st.success('Ollama ya está activo. Vuelve a pulsar Buscar evidencias o Buscar y generar borrador local.')
                    else:st.warning(recovered.get('error','No se pudo iniciar Ollama. Ejecuta ollama serve en otra terminal.'))
                st.code('ollama serve',language='bash')
            elif not service['embedding_installed']:
                st.error('Ollama está activo, pero falta el modelo de embeddings qwen3-embedding:0.6b. No se descargan modelos automáticamente.')
                st.code('ollama pull qwen3-embedding:0.6b',language='bash')
            else:st.warning('Ollama responde y el modelo de embeddings está instalado. El error requiere revisar el índice o el registro local. Detalle técnico: '+', '.join(r.get('details',[])))

        if r.get('reason')=='fuera_de_dominio' and 'impactad' in record['query'].lower():
            st.info('El clasificador actual no reconoce «diente impactado». Prueba «Protocolo para diente incluido». La guía quirúrgica disponible trata terceros molares; comprueba que ese alcance corresponde a tu consulta.')
            st.button('Usar consulta de terceros molares incluidos',on_click=use_third_molar_example)
        show_passages(r.get('passages',[]))
        if enabled and not record['archived'] and r.get('status')=='retrieved':
            if st.button('Generar borrador con estos fragmentos',disabled='knowledge_draft_job' in st.session_state):start_local_draft(record)
    if enabled:local_draft_panel()
    with st.expander('Estado y fuentes locales'):
        try:
            from rag_app import list_sources
            st.write(list_sources(ROOT/'data/indice_v2.sqlite3'))
        except Exception:st.warning('No se puede consultar el índice. Vision sigue disponible de forma independiente.')

def vision():
    from vision_adapter import availability,validate_image,synthetic_demo,public_demo,analyze_image,VisionError
    title('Dental AI Vision','Modelos experimentales de patología y numeración dental. Inferencia local con pesos auditados y carga bajo demanda.')
    state=availability();m=state.get('model')
    if not m:st.warning('No hay un modelo auditado configurado. Knowledge sigue disponible.');return
    from vision_location_adapter import analyze_with_location,location_model
    training=read_json('training/quadrant_pathology/runs/quad16_mps_full_01/progress.json')
    if training and not training.get('completed'):
        st.info(f"Entrenando el nuevo modelo con cuadrantes directos · época {training.get('current_epoch',1)}/{training['max_epochs']}. Todavía no es un resultado final ni está listo para analizar imágenes.")
        st.button('Actualizar estado del entrenamiento')
    choices=['Modelo 06 last: patologías (mejor mAP exploratorio, sin cuadrantes)',
        'Modelo 05: solo patologías (sin pieza ni cuadrante)',
        'Modelo 20: pieza FDI y patología conjuntamente (experimental)',
        'Modelo 02: solo numeración FDI (sin detección de caries)']
    trained=read_json('training/quadrant_pathology/trained_model.json')
    if trained and trained.get('ready_for_experimental_demo'):
        new_label='Nuevo modelo: patología y cuadrante directo (experimental, sin FDI)'
        if trained.get('demo_quality_checks_all_pass',False):choices.insert(0,new_label)
        else:choices.append(new_label)
    mode_label=st.selectbox('Modelo para localizar caries y cuadrante',choices)
    location_mode='direct' if mode_label.startswith('Nuevo modelo') else 'pathology_alt' if mode_label.startswith('Modelo 06') else 'joint' if mode_label.startswith('Modelo 20') else 'fdi' if mode_label.startswith('Modelo 02') else 'pathology'
    try:localizer=location_model(location_mode)
    except (OSError,ValueError,StopIteration):st.warning('Falta el modelo FDI auditado.');return
    m=localizer
    state['available']=Path(m['path']).is_file() and state.get('runtime_present',False)
    st.caption('Modelo activo: '+localizer['model_id']+'. '+('Patología y cuadrante predichos directamente; sin FDI.' if location_mode=='direct' else 'El cuadrante procede del número FDI predicho, sin guías geométricas.' if location_mode not in ('pathology','pathology_alt') else 'Este modelo solo predice patologías.'))
    a,b,c=st.columns(3);a.metric('Modelo',m.get('architecture_name','YOLO · modelo '+m['model_id'][:2]));b.metric('Clases',m['class_count']);c.metric('Pesos',f"{m['size_MiB']:.2f} MiB")
    if location_mode=='direct' and not trained.get('demo_quality_checks_all_pass',False):st.warning('El modelo devuelve cuadrantes directos, pero todavía no cumple todas las comprobaciones de calidad de validación. Revisa sus métricas antes de interpretar las salidas.')
    st.caption('Candidato provisional para demostración técnica. No se ha demostrado que sea el mejor en una evaluación independiente.')
    if location_mode=='direct':
        metrics=read_json('training/quadrant_pathology/validation_metrics.json')
        if metrics:
            a=metrics['joint_16']['aggregate']
            st.info(f"Validación experimental de patología y cuadrante: precision {a['precision']:.1%}, recall {a['recall']:.1%} · {a['N_images']} imágenes / {a['GT_objects']} cajas. Datos públicos con posible exposición previa; sin validación clínica independiente.")
            st.caption('Añade cuadrantes directos, pero en esta validación detectó menos patologías que el modelo base 06. El tercer cuadrante presenta menor recall de caries. Las métricas completas están en el dashboard.')

    st.write('**Modalidad:** '+m['modality'])
    with st.expander('Clases reales del modelo'):
        st.write(', '.join(m['classes'].values()))
    source=st.radio('Entrada',['Imagen local desidentificada','Panorámica pública DENTEX','Control técnico sintético'],horizontal=True,key='vision_source')
    data=None;eligible=False
    if source=='Control técnico sintético':
        data=synthetic_demo();eligible=True
        st.warning('Control geométrico generado localmente. NO es una radiografía y no permite medir rendimiento odontológico. El modelo puede emitir detecciones espurias.')
    elif source=='Panorámica pública DENTEX':
        try:data=public_demo();eligible=True
        except (VisionError,OSError,ValueError) as e:st.warning('La demo pública no está disponible en su ruta local.')
        st.caption('DENTEX Challenge 2023, Sezgin Er y colaboradores. CC BY 4.0. Validation pública sin etiquetas, sin evaluación de calidad.')
        st.link_button('Fuente y atribución de la imagen','https://zenodo.org/records/7812323')
    else:
        upload=st.file_uploader('PNG o JPEG · máximo 10 MB y 16 megapíxeles',type=['png','jpg','jpeg'],key='vision_upload')
        modality=st.selectbox('Modalidad de la imagen',['Seleccionar','Panorámica completa','Otra modalidad'])
        eligible=modality=='Panorámica completa'
        if modality=='Otra modalidad':st.info('Esta modalidad no está documentada para el modelo seleccionado.')
        if upload:data=upload.getvalue()
    confidence=st.slider('Umbral de puntuación de detección',min_value=.05,max_value=.90,value=.25,step=.05)
    st.caption('La puntuación del detector no es una probabilidad clínica calibrada. No se guardan automáticamente las imágenes.')
    image=None
    if data:
        try:image=validate_image(data)
        except VisionError as e:st.error(str(e));data=None
    from vision_presentation import QUADRANTS,describe_detections,render_detections
    st.markdown('**Colores de las cajas según puntuación del modelo**')
    st.markdown('<span style="color:#15803d">● Verde ≥80 %</span> &nbsp; '
                '<span style="color:#8a6500">● Amarillo 70–&lt;80 %</span> &nbsp; '
                '<span style="color:#b91c1c">● Rojo &lt;65 %</span> &nbsp; '
                '<span style="color:#64748b">● Gris 65–&lt;70 %</span>',unsafe_allow_html=True)
    st.caption('Estos porcentajes son scores por detección, no Accuracy ni métricas de evaluación del modelo. El color no indica gravedad ni certeza de que haya caries. El umbral superior filtra qué cajas se muestran.')
    if image is not None:st.image(image,caption='Vista previa local',width='stretch')
    st.caption('El modelo nuevo utiliza clases explícitas Q1–Q4 y patología. El modelo 20 predice pieza y patología conjuntamente. El 02 solo numera dientes; el 05 y el 06 last solo detectan patologías. Sus salidas se mantienen separadas, sin asociar ni fusionar predicciones. La puntuación conjunta no garantiza que pieza y patología sean correctas.')
    fingerprint=hashlib.sha256(data+b'location_schema_v3_no_guides'+m['sha256'].encode()+str(confidence).encode()+location_mode.encode()+localizer['sha256'].encode()).hexdigest() if data else None
    if fingerprint!=st.session_state.get('vision_fingerprint'):
        st.session_state.pop('vision_result',None);st.session_state.vision_fingerprint=fingerprint
    if not state['available']:st.warning('Los pesos o el entorno Vision no están disponibles. El resto de la plataforma permanece accesible.')
    if st.button('Analizar experimentalmente',disabled=not (data and eligible and state['available']),type='primary'):
        try:
            with st.spinner('Cargando un modelo y analizando localmente…'):
                r=analyze_with_location(data,confidence=confidence,device='cpu',mode=location_mode)
            st.session_state.vision_result=r
        except VisionError as e:st.error(str(e))
    if r:=st.session_state.get('vision_result'):
        a,b,c=st.columns(3);a.metric('Cajas emitidas',len(r['detections']));b.metric('Inferencia',f"{r['inference_seconds']:.3f} s");c.metric('Dispositivo',r['device'].upper())
        st.caption(f"Carga del modelo: {r['model_load_seconds']:.3f} s. Proceso completo: {r['total_worker_seconds']:.3f} s. El proceso termina y libera sus recursos.")
        if source=='Control técnico sintético':
            detections=[{**d,'quadrant_id':None,'tooth_fdi':None,'quadrant_status':'Control no anatómico: sin cuadrante'} for d in r['detections']]
        else:detections=r['detections']
        rows=describe_detections(detections,image.size)
        st.image(render_detections(image,rows,guides=False),caption='Cajas reales coloreadas por score; pieza y cuadrante procedentes de predicciones FDI',width='stretch')
        if r.get('localization',{}).get('inference_seconds') is not None:st.caption(f"Inferencia adicional FDI: {r['localization']['inference_seconds']:.3f} s. Los modelos se cargan y liberan secuencialmente.")
        caries=[row for row in rows if row['class_name'] in ('Caries','Deep_Caries')]
        if caries:
            st.subheader('Posibles caries y cuadrante predicho')
            for row in caries:
                q=row['quadrant_id'];location=(f"cuadrante {q} ({QUADRANTS[q]})"+(f" · pieza FDI {row['tooth_fdi']}" if row.get('tooth_fdi') else "")) if q else row['quadrant_status']
                color={'verde':'🟢','amarillo':'🟡','rojo':'🔴','gris':'⚪'}[row['score_band']]
                st.write(f"{color} Detección #{row['detection_id']} · posible {'caries profunda' if row['class_name']=='Deep_Caries' else 'caries'} · {location} · score {row['score']:.1%}")
        if rows:
            table=pd.DataFrame([{'Detección':row['detection_id'],'Clase':row['class_name'],'Score (%)':round(row['score']*100,2),'Color':row['score_band'],
                'Cuadrante predicho':f"Q{row['quadrant_id']} · {QUADRANTS[row['quadrant_id']]}" if row['quadrant_id'] else 'Sin asignar','Pieza FDI':row.get('tooth_fdi'),'Score FDI (%)':round(row['fdi_score']*100,2) if row.get('fdi_score') is not None else None,'Localización':row['quadrant_status'],'Caja (px)':row['xyxy']} for row in rows])
            if not any(row.get('tooth_fdi') for row in rows):table=table.drop(columns=['Pieza FDI','Score FDI (%)'],errors='ignore')
            st.dataframe(table,hide_index=True,width='stretch')
        else:st.info('No se emitieron cajas con este umbral. Este resultado no confirma ausencia de patología.')
        if source=='Control técnico sintético':st.caption('Cualquier caja en este control sigue siendo una salida del modelo sobre una imagen fuera del dominio radiográfico.')
    if st.button('Borrar resultados de la sesión'):
        st.session_state.pop('vision_result',None);st.session_state.pop('vision_fingerprint',None);st.rerun()
    with st.expander('Información del modelo y limitaciones'):
        st.write(m['preprocessing']);st.caption('Training público evaluado de forma exploratoria: pudo verse al entrenar. No se recuperaron las particiones originales ni se verificó independencia por paciente. La validation pública no tiene etiquetas.');st.json({'sha256':m['sha256'],'selección':m['selection_status'],'tarea':'detección de objetos'})

def dashboard():
    title('Model Evaluation Dashboard','Resultados guardados y referencias explícitas. Abrir este panel no ejecuta modelos ni recalcula experimentos.')
    tabs=st.tabs(['Dental AI Knowledge','Dental AI Vision'])
    with tabs[0]:
        p=ROOT/'evaluation/evaluation_metrics.csv'
        if not p.is_file():st.warning('Falta el artefacto de métricas Knowledge.')
        else:
            df=pd.read_csv(p,keep_default_na=False,na_values=['NA']);a,b,c,d=st.columns(4)
            a.metric('Hit@3 final','8/8');b.metric('MRR final','0,9375');c.metric('Contrato Retrieved','6/12');d.metric('Positivos utilizables','1/9')
            st.caption('Ocho positivos originales para retrieval. Retrieved tiene nueve contextos respondibles. Juicios de contenido IA, sin revisión humana de outputs.')
            ds=st.selectbox('Dataset Knowledge',list(dict.fromkeys(df.dataset)))
            columns=['model','metric','value','numerator','denominator','sample_size','unit','reference_type','ci95_low','ci95_high','missing','excluded','limitation']
            st.dataframe(df[df.dataset==ds][columns],hide_index=True,width='stretch')
            chart=st.selectbox('Gráfico Knowledge',['10_oracle_vs_retrieved','12_citation_quality','01_confusion_sufficiency','09_independent_retrieval','17_latency'])
            st.image(str(ROOT/'evaluation/figures'/f'{chart}.png'),width='stretch')
            st.download_button('Descargar informe de métricas',(ROOT/'evaluation/METRICS_REPORT.md').read_bytes(),file_name='METRICS_REPORT.md')
    with tabs[1]:
        records=read_json('evaluation/vision/models_comparison.json')
        if not records:st.warning('Falta el inventario Vision.');return
        frame=pd.DataFrame(records);st.warning('Métricas históricas de validación durante entrenamiento. Sin conjunto local independiente y sin ganador demostrado.')
        group=st.selectbox('Tarea Vision',list(dict.fromkeys(frame.group)))
        cols=['model_id','class_count','input_size','size_MiB','checkpoint_precision','checkpoint_recall','checkpoint_mAP50','checkpoint_mAP50_95','last_epoch_mAP50','epochs_recorded','dataset_declared']
        st.dataframe(frame[frame.group==group][cols],hide_index=True,width='stretch')
        st.caption('Los checkpoints y la última época pueden tener cifras diferentes. Igual ruta declarada de dataset no demuestra idéntica partición ni independencia.')
        selection=read_json('evaluation/vision/selected_model.json');st.write('**Candidato patología4 (comparación previa):** '+selection['model_id']);st.write(selection['selection_reason'])
        exploration=read_json('evaluation/vision/exploratory_metrics.json')
        if exploration:
            st.subheader('Comparación exploratoria con etiquetas públicas')
            st.caption('50 imágenes de entrenamiento público, 262 cajas. Potencial exposición durante entrenamiento previo. No es un test independiente ni prueba de generalización. 05/06 comparten pesos y predicciones.')
            ef=pd.DataFrame([{'modelo':r['model_id'],**r['aggregate'],'mediana_s':r['performance']['inference_median_seconds']} for r in exploration['models']])
            st.dataframe(ef,hide_index=True,width='stretch')
            for name in ['exploratory_mAP.png','selected_precision_recall_by_class.png','selected_confusion.png']:
                figure=ROOT/'evaluation/vision/figures'/name
                if figure.is_file():st.image(str(figure),width='stretch')
        if exploration:
            chosen=next(r for r in exploration['models'] if r['model_id']==selection['model_id'])
            with st.expander('Métricas por clase y recursos del candidato'):
                st.dataframe(pd.DataFrame(chosen['per_class']),hide_index=True,width='stretch')
                st.json(chosen['performance'])
                st.caption('Latency: inferencia por imagen, N=50. Primer caso incluye inicialización; importaciones/carga aparte. RSS solo worker, excluye resto del equipo. No se midió MPS.')
                for name in ['selected_PR.png','selected_IoU.png','exploratory_latency.png']:
                    st.image(str(ROOT/'evaluation/vision/figures'/name),width='stretch')
            st.download_button('Descargar resultados exploratorios',(ROOT/'evaluation/vision/exploratory_metrics.csv').read_bytes(),file_name='exploratory_metrics.csv')
        direct_metrics=read_json('training/quadrant_pathology/validation_metrics.json')
        if direct_metrics:
            with st.expander('Nuevo modelo entrenado: cuadrante y patología directos, sin FDI'):
                st.caption('Validación del ajuste: 141 imágenes / 704 referencias; posible exposición en preentrenamiento. Comparar por separado la tarea conjunta de 16 clases y la patología reducida a cuatro.')
                st.dataframe(pd.read_csv(ROOT/'training/quadrant_pathology/validation_metrics.csv'),hide_index=True,width='stretch')
                st.dataframe(pd.read_csv(ROOT/'training/quadrant_pathology/caries_by_quadrant.csv'),hide_index=True,width='stretch')
                for name in ['training_curves.png','same_validation_pathology.png','caries_by_quadrant.png']:
                    st.image(str(ROOT/'training/quadrant_pathology/figures'/name),width='stretch')
        all_checks=read_json('evaluation/vision/all_checkpoint_comparison.json')
        if all_checks and all_checks.get('complete'):
            with st.expander('Comparación completa: 36 checkpoints distintos, best y last'):
                st.caption('39 archivos de 20 entrenamientos, 36 hashes distintos. Referencias y tamaños por tarea separados. Training público potencialmente visto; no validación independiente. No hay un clasificador directo de cuadrantes entre estos pesos.')
                task=st.selectbox('Tarea de la comparación completa',list(dict.fromkeys(r['group'] for r in all_checks['models'])))
                st.dataframe(pd.DataFrame([{'checkpoint':r['model_id'],'input':r['input_size'],**r['aggregate']} for r in all_checks['models'] if r['group']==task]),hide_index=True,width='stretch')
                st.download_button('Descargar comparación completa',(ROOT/'evaluation/vision/all_checkpoint_comparison.csv').read_bytes(),file_name='all_checkpoint_comparison.csv')
        locations=read_json('evaluation/vision/location_model_comparison.json')
        if locations:
            with st.expander('Pruebas adicionales: numeración FDI y modelo conjunto 20'):
                st.caption('FDI32: seis modelos sobre 20 imágenes públicas de enumeración. Tarea distinta de patología4. Training potencialmente visto, sin validación independiente.')
                st.dataframe(pd.DataFrame([{'modelo':r['model_id'],**r['metrics']['aggregate']} for r in locations['models']]),hide_index=True,width='stretch')
                joint=read_json('evaluation/vision/joint_model_evaluation.json')
                if joint:
                    st.write('Modelo20: pieza y patología conjuntamente. Se redujeron las clases a cuatro patologías solo para esta comparación con 50 imágenes/262 referencias. No es mAP97.')
                    st.json(joint['pathology_collapsed_metrics']['aggregate'])
                conditional=read_json('evaluation/vision/joint_location_conditional_metrics.json')
                if conditional:st.caption(f"Cuadrante correcto en {conditional['correct_quadrant_among_matched']}/{conditional['matched_pathology_boxes']} cajas emparejadas por patología/IoU. Resultado condicionado; excluye FP y FN, no es accuracy global.")
        metrics=read_json('evaluation/vision/vision_metrics.json');st.dataframe(pd.DataFrame(metrics['metrics']),hide_index=True,width='stretch')
        for name in ['historical_training_selected.png','historical_checkpoint_vs_last.png','models_size_by_task.png']:
            p=ROOT/'evaluation/vision/figures'/name
            if p.is_file():st.image(str(p),width='stretch')
        smoke=read_json('evaluation/vision/local_smoke_prediction.json')
        if smoke:
            st.caption('Modelo inicial Nano, control técnico sintético archivado, N=1. No es rendimiento clínico ni evaluación de radiografías.')
            st.json({k:smoke[k] for k in ['device','model_load_seconds','inference_seconds','total_worker_seconds','rss_worker_bytes']})

def architecture():
    title('Arquitectura y metodología','Una interfaz compartida. Pipelines, pesos, datasets y referencias independientes.')
    diagram=ROOT/'presentation/architecture.svg'
    if diagram.is_file():st.image(str(diagram),width='stretch')
    a,b=st.columns(2)
    with a:
        st.subheader('Knowledge');st.write('Consulta, clasificación local, embeddings Ollama, FTS5, RRF, reranking y evidencia original. Índices SQLite en lectura.');st.caption('Generación clínica desactivada. Sin nuevas llamadas Bedrock.')
    with b:
        st.subheader('Vision');st.write('Validación de imagen, preprocesamiento original, carga segura del checkpoint y detecciones YOLO. Proceso CPU aislado bajo demanda.');st.caption('Sin persistencia automática de radiografías y sin transmisión externa.')
    st.subheader('Evaluación y límites');st.write('Knowledge usa resultados congelados. Vision separa registros históricos, comparación exploratoria sobre training público etiquetado y validación independiente pendiente. No se declara un ganador clínico.')
    st.write('Trabajo futuro: recuperar procedencia y particiones del dataset, comprobar solapamientos por paciente y evaluar candidatos compatibles sobre validación común. Mantener el test final reservado.')

if page!='Dental AI Knowledge' and 'knowledge_draft_job' in st.session_state:cancel_local_draft()

{'Inicio':home,'Dental AI Knowledge':knowledge,'Dental AI Vision':vision,'Model Evaluation Dashboard':dashboard,'Arquitectura y metodología':architecture}[page]()
st.divider();st.caption('Dental AI · Prototipo educativo y experimental · Knowledge y Vision conservan evaluaciones independientes')
