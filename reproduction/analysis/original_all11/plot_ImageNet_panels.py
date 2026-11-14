"""ImageNet-only descriptive panels from the complete three-seed summary, no inference."""
from pathlib import Path
import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent/'main_classification'
rows=list(csv.DictReader((D/'ImageNet_summary.csv').open(encoding='utf-8-sig')))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
methods=['LP','TipA','TipA-f','CrossModal','TaskRes_regular','LP++','CLAP','BA','LA'];colors=['#999999','#56B4E9','#009E73','#CC79A7','#E69F00','#8C564B','#0072B2','#D55E00','#111111']
catalog=json.loads((D/'figure_catalog.json').read_text(encoding='utf-8'))
for i,condition in enumerate(['T1','P2','P3'],7):
 fig,axes=plt.subplots(2,3,figsize=(13,7.1))
 for j,bone in enumerate(['RN50','ViT-B/16']):
  for k,(metric,label)in enumerate([('accuracy_percent','Accuracy (%)'),('ece_percent','ECE10 (%)'),('nll','NLL (nats)')]):
   ax=axes[j,k]
   for m,color in zip(methods,colors):
    r=sorted([x for x in rows if x['backbone']==bone and x['condition']==condition and x['method']==m],key=lambda x:int(x['shot']))
    ax.plot([int(x['shot'])for x in r],[float(x[metric+'_mean'])for x in r],label='BA (logit mean)'if m=='BA'else'TaskRes'if m=='TaskRes_regular'else m,color=color,lw=2.5 if m=='LA'else 1.5,marker='o'if m=='LA'else'.',ms=3)
   ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8,16,32]);ax.set_xticklabels(['1','2','4','8','16','32']);ax.set_xlabel('Shot per class');ax.set_ylabel(label);ax.set_title(bone+' - '+label);ax.grid(alpha=.18)
 fig.suptitle('ImageNet only - '+condition,fontsize=13)
 handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.025),ncol=5,frameon=False);fig.tight_layout(rect=[0,.04,1,.96])
 identity='F%02d_ImageNet_%s_ACC_ECE_NLL'%(i,condition);paths={}
 for ext in['png','pdf','svg']:
  p=D/(identity+'.'+ext);fig.savefig(str(p),dpi=300,bbox_inches='tight',facecolor='white');paths[ext.upper()]=str(p)
 plt.close(fig)
 catalog['figures'].append(dict(ID=identity,title='ImageNet only: '+condition,caption='All ImageNet classes and 50,000 test images. Each point is the mean of three original training/support seeds; sample SD is available in ImageNet_summary.csv. All six shots and nine methods are retained. T1 is fixed at1; P2 shares the user-specified RN50 historical temperature0.9, with fixed RN50-to-ViT transfer; P3 selects each primary method temperature using only its original training support. Temperature conditions reuse the fitted model and LA posterior. No new training or test-temperature selection was performed during aggregation.',paths=paths,support_source_CSV=[str(D/'ImageNet_summary.csv')]))
catalog['figure_count']=len(catalog['figures']);(D/'figure_catalog.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(ImageNet_figures=3,main_figures=catalog['figure_count'])))
