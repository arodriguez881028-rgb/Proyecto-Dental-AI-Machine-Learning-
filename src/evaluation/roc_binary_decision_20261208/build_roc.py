"""ROC of archived binary answer/abstain decisions; not a continuous-score ROC."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / 'evaluation_metrics.json'
original = SOURCE.read_bytes()
data = json.loads(original)
matches = [r for r in data['confusion_matrices']
           if r['dataset'] == 'final12_retrieved' and r['model'] == 'Haiku4.5_native_JSON']
assert len(matches) == 1
matrix = matches[0]
tp, fn, fp, tn = [matrix[k] for k in ('tp', 'fn', 'fp', 'tn')]
assert tp + fn > 0 and fp + tn > 0
tpr, fpr = tp / (tp + fn), fp / (fp + tn)
points = [(0., 0.), (fpr, tpr), (1., 1.)]
auc = sum((x1-x0)*(y1+y0)/2 for (x0,y0),(x1,y1) in zip(points,points[1:]))
balanced_accuracy = (tpr + tn/(tn+fp)) / 2
assert abs(auc-balanced_accuracy) < 1e-12
assert (tp, fn, fp, tn) == (8, 1, 0, 3)

summary = {
    'source': str(SOURCE.relative_to(OUT.parents[1])),
    'source_sha256': hashlib.sha256(original).hexdigest(),
    'dataset': matrix['dataset'], 'model': matrix['model'],
    'scope': 'Archived binary answer/abstain decision, not answer correctness or clinical accuracy',
    'positive_reference': 'Question answerable from its supplied context',
    'positive_prediction': 'Generator chooses answer rather than abstention',
    'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn,
    'n': tp+fn+fp+tn, 'tpr': tpr, 'fpr': fpr,
    'specificity': tn/(tn+fp), 'accuracy': (tp+tn)/(tp+fn+fp+tn),
    'roc_points_from_binary_output': points,
    'auc_binary_decisions': auc,
    'auc_continuous_scores': None,
    'calculation': 'Trapezoidal area through (0,0), (FPR,TPR), (1,1); equals balanced accuracy for a binary score.',
    'limitations': [
        'One observed operating point; no continuous confidence scores or threshold sweep.',
        'Only 12 development queries and provisional AI reference labels; no human clinical validation.',
        'Historical Haiku 4.5 experiment, not the current local generator or saved demo answers.',
        'Existing historical reports and metrics are unchanged.'
    ]
}
(OUT/'roc_binary_metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,
                     'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
fig = plt.figure(figsize=(14,8),facecolor='white')
fig.text(.065,.935,'RAG · ROC de la decisión binaria',fontsize=25,weight='bold',color='#10233f')
fig.text(.065,.887,'Responder o abstenerse · Haiku 4.5 · 12 consultas históricas',fontsize=14,color='#586c84')
ax=fig.add_axes([.09,.22,.46,.58])
ax.plot([0,1],[0,1],color='#a5afbb',linestyle=':',label='Referencia aleatoria')
ax.plot(*zip(*points),color='#0c8b87',linewidth=2,linestyle='--',
        label='Interpolación de salidas binarias')
ax.scatter([fpr],[tpr],color='#0c8b87',s=110,zorder=4,clip_on=False)
ax.annotate('Punto observado\nFPR = 0 · TPR = 0,889',xy=(fpr,tpr),xytext=(.11,.69),
            arrowprops={'arrowstyle':'->','color':'#0c8b87'},color='#10233f',fontsize=12)
ax.set(xlim=(0,1),ylim=(0,1.025),xlabel='Tasa de falsos positivos (FPR)',
       ylabel='Sensibilidad / recall (TPR)')
ax.grid(alpha=.15)
ax.legend(loc='lower right',frameon=False,fontsize=10)
fig.text(.62,.77,'AUC sobre salidas binarias',fontsize=15,color='#586c84')
fig.text(.62,.683,f'{auc:.4f}'.replace('.',','),fontsize=47,weight='bold',color='#0c8b87')
fig.text(.62,.62,'Un único punto operativo observado.',fontsize=12,color='#586c84')
fig.text(.62,.55,'Matriz de decisión',fontsize=15,weight='bold',color='#10233f')
tax=fig.add_axes([.59,.345,.36,.15]);tax.axis('off')
table=tax.table(cellText=[[str(tp),str(fn)],[str(fp),str(tn)]],
                rowLabels=['Respondible','No respondible'],
                colLabels=['Responde','Se abstiene'],cellLoc='center',loc='center',
                colWidths=[.25,.25])
table.auto_set_font_size(False);table.set_fontsize(11);table.scale(1,1.7)
for (r,c),cell in table.get_celld().items():
    cell.set_edgecolor('#dfe7f1')
    if r==0:cell.set_facecolor('#e9f4f3')
fig.text(.62,.245,'Recall: 88,89 %   ·   Especificidad: 100 %',fontsize=12,color='#10233f')
fig.text(.065,.116,'AUC calculada con decisiones binarias; no es una ROC con puntuaciones continuas ni mide la corrección del contenido.',
         fontsize=10.4,color='#586c84')
fig.text(.065,.077,'Muestra de desarrollo pequeña · Referencias provisionales IA · Sin validación clínica humana',
         fontsize=10.4,color='#586c84')
fig.savefig(OUT/'ROC_RAG_decision_binaria.png',dpi=180,facecolor='white')
fig.savefig(OUT/'ROC_RAG_decision_binaria.svg',facecolor='white')
plt.close(fig)
assert SOURCE.read_bytes() == original
print(json.dumps({'binary_auc':auc,'TPR':tpr,'FPR':fpr,'files':str(OUT)},ensure_ascii=False))
