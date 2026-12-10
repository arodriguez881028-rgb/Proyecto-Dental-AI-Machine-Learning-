"""Produce Vision audit figures and report using historical records, without inference."""
from pathlib import Path
import sys,json,hashlib
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent

def run():
    records=json.loads((OUT/'models_comparison.json').read_text());df=pd.DataFrame(records);s=json.loads((OUT/'selected_model.json').read_text());p=Path(s['path']).parent/'results.csv';history=pd.read_csv(p);history.columns=history.columns.str.strip()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#f5f8fc','savefig.facecolor':'#f5f8fc','svg.fonttype':'none'})
    def save(fig,name):
        fig.savefig(OUT/'figures'/f'{name}.png',dpi=300,bbox_inches='tight');fig.savefig(OUT/'figures'/f'{name}.svg',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    for key,label,color in [('metrics/precision(B)','Precision','#0c8b87'),('metrics/recall(B)','Recall','#7952b3'),('metrics/mAP50(B)','mAP@50','#143455'),('metrics/mAP50-95(B)','mAP@50:95','#c18b1a')]:ax.plot(history.epoch,history[key],label=label,color=color)
    ax.set(title=s['architecture_name']+' patología: registros históricos de validación',xlabel='Época registrada',ylabel='Valor archivado');ax.legend();ax.text(0,-.2,str(len(history))+' épocas. N y partición original no verificables. Valores históricos.',transform=ax.transAxes,fontsize=8);save(fig,'historical_training_selected')
    fig,ax=plt.subplots(figsize=(9,5));labels=['Precision','Recall','mAP@50','mAP@50:95'];keys=['precision','recall','mAP50','mAP50_95'];xx=np.arange(4)
    for i,(tag,label,color) in enumerate([('checkpoint','Checkpoint guardado','#7952b3'),('last_epoch','Última época','#0c8b87')]):
        values=[s[tag+'_'+k] for k in keys];ax.bar(xx+(i-.5)*.33,values,.33,label=label,color=color)
        for x,v in zip(xx+(i-.5)*.33,values):ax.text(x,v+.015,f'{v:.4f}',ha='center',fontsize=8)
    ax.set_xticks(xx,labels);ax.set_ylim(0,1.08);ax.set_title('Checkpoint y última época son observaciones distintas');ax.legend();ax.text(0,-.18,'Mismo entrenamiento. No demuestra generalización ni superioridad frente a otros modelos.',transform=ax.transAxes,fontsize=8);save(fig,'historical_checkpoint_vs_last')
    fig,ax=plt.subplots(figsize=(12,7));colors={'FDI_32':'#263e60','patologia_4':'#7952b3','morfologia_4':'#0c8b87','FDI_patologia_97':'#c18b1a','no_verificado':'#6b7280'}
    ax.barh(df.model_id,df.size_MiB,color=[colors[v] for v in df.group]);ax.set(title='Tamaño de los 20 entrenamientos localizados',xlabel='MiB de best.pt');ax.tick_params(axis='y',labelsize=8);ax.text(0,-.12,'Color por tarea. El tamaño es comparable como recurso, no como calidad entre tareas diferentes.',transform=ax.transAxes,fontsize=8);save(fig,'models_size_by_task')
    (ROOT/'presentation/architecture.svg').write_text('''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="590" viewBox="0 0 1200 590"><rect width="1200" height="590" fill="#f5f8fc"/><g font-family="Arial" text-anchor="middle"><rect x="360" y="30" width="480" height="90" rx="16" fill="#10233f"/><text x="600" y="69" font-size="30" fill="white">Dental AI</text><text x="600" y="99" font-size="18" fill="#c8d6e8">Frontend Streamlit local</text><path d="M600 120 V155 H280 V190 M600 155 H920 V190" fill="none" stroke="#60748c" stroke-width="3"/><rect x="40" y="190" width="480" height="190" rx="16" fill="#e2f5f1" stroke="#0c8b87"/><text x="280" y="230" font-size="25" fill="#087e7a">Knowledge</text><text x="280" y="270" font-size="18" fill="#17283f">Consulta y embeddings Ollama</text><text x="280" y="305" font-size="18" fill="#17283f">FTS5 / RRF / reranking</text><text x="280" y="340" font-size="18" fill="#17283f">SQLite y fragmentos originales</text><rect x="680" y="190" width="480" height="190" rx="16" fill="#eee9fb" stroke="#7952b3"/><text x="920" y="230" font-size="25" fill="#7952b3">Vision</text><text x="920" y="270" font-size="18" fill="#17283f">PNG/JPEG local en memoria</text><text x="920" y="305" font-size="18" fill="#17283f">Proceso aislado y YOLOv8s</text><text x="920" y="340" font-size="18" fill="#17283f">Cajas reales y scores experimentales</text><path d="M280 380 V435 H920 V380 M600 435 V465" fill="none" stroke="#60748c" stroke-width="3"/><rect x="250" y="465" width="700" height="85" rx="12" fill="#10233f"/><text x="600" y="500" font-size="23" fill="white">Dashboard de evaluación</text><text x="600" y="530" font-size="17" fill="#c8d6e8">Artefactos separados y referencias explícitas</text><text x="600" y="580" font-size="16" fill="#586c84">Sin fusión de pesos o datasets. Sin generación clínica. Sin imágenes a servicios externos.</text></g></svg>''')
    from enrich_artifacts import run as enrich
    enrich(records,s)
    print('Historical and exploratory artifacts regenerated from saved predictions')
if __name__=='__main__':run()
