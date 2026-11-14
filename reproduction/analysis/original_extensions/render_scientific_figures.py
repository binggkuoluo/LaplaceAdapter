"""Render precomputed CSV summaries only. No statistical estimation in this runtime."""
from pathlib import Path
import csv,json,math,copy,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

O=Path(__file__).resolve().parent
def load(n):
 with (O/n).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
S=load('condition_seed_summary.csv');B=load('OOD_six_set_bundle_summary.csv');C=load('W11_cost_conditions.csv');R=load('W13_severity_summary.csv')
COL={'LA':'#21885e','BA_logit_mean':'#3274a1','BA':'#3274a1','CLAP':'#d98a27','deterministic_same_LA_center':'#686868',
 'BA_probability_mean':'#8f63aa','A_nonlinear_center':'#686868','B_linearized_center':'#c48632','C_nonlinear_posterior':'#4779ac','D_linearized_posterior':'#21885e'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8,
 'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'pdf.fonttype':42,'svg.fonttype':'none'})
CAT=json.loads((O/'figure_catalog.json').read_text());EXTRA=[]
def number(x):
 try:return float(x)
 except (TypeError,ValueError):return float('nan')
def choose(rows,**kw):return [r for r in rows if all(str(r.get(k,''))==str(v)for k,v in kw.items())]
def one(rows,**kw):
 a=choose(rows,**kw)
 if len(a)>1:raise AssertionError((kw,len(a)))
 return a[0]if a else{}
def save(fig,stem,title,caption):
 fig.suptitle(title,fontsize=13,fontweight='bold',y=.99)
 fig.text(.01,.012,caption,fontsize=8,va='bottom')
 fig.tight_layout(rect=[0,.06,1,.96])
 for ext in('png','pdf','svg'):fig.savefig(O/(stem+'.'+ext),dpi=220,bbox_inches='tight')
 plt.close(fig)
 entry=next((r for r in CAT if Path(r['png']).stem==stem),None)
 if entry is None:
  entry=dict(id=stem.split('_')[0],title=title,png=str(O/(stem+'.png')),pdf=str(O/(stem+'.pdf')),svg=str(O/(stem+'.svg')),source_tables=[],statistical_unit='training_seed_K3',limitations='Supportive analyses; no significance stars.');EXTRA.append(entry)
 entry.update(status='rendered',caption=caption,title=title)
def line(ax,x,y,e=None,label='',color=None,style='-'):
 ax.errorbar(x,y,yerr=e,marker='o',markersize=3,linewidth=1.35,capsize=2,label=label,color=color,linestyle=style)
def val(r):return number(r.get('mean'))
def sd(r):return number(r.get('sample_SD'))

def f10():
 fig,axes=plt.subplots(2,3,figsize=(12,6.7));preds=['A_nonlinear_center','B_linearized_center','C_nonlinear_posterior','D_linearized_posterior'];labels=['nonlinear center','linear center','nonlinear posterior','linear posterior']
 for j,ds in enumerate(['eurosat','caltech101','sun397']):
  for i,metric in enumerate(['accuracy_percent','ece_percent']):
   ax=axes[i,j]
   for k,(pred,label)in enumerate(zip(preds,labels)):
    rr=[one(S,experiment='W01_W02',dataset=ds,shot=shot,predictor=pred,metric=metric)for shot in(1,16)]
    xx=np.arange(2)+(k-1.5)*.19;ax.bar(xx,[val(r)for r in rr],.18,yerr=[sd(r)for r in rr],capsize=2,color=COL[pred],label=label)
   ax.set_xticks([0,1]);ax.set_xticklabels(['1-shot','16-shot']);ax.set_title(ds+' / RN50');ax.set_ylabel('Accuracy (%)'if i==0 else'ECE (%)')
   if i==0:ax.set_ylim(bottom=max(0,min(val(r)for r in choose(S,experiment='W01_W02',dataset=ds,metric=metric))-6))
 axes[0,0].legend(ncol=2,fontsize=7,loc='lower right')
 save(fig,'F10_components','Predictive components at the same trained LA center','Bars: three-seed mean; error bars: sample SD. A/B use the center, C/D the same posterior. All T=1, MC=1000. No refitting between predictors.')

def f11():
 fig,a=plt.subplots(2,3,figsize=(12,7))
 for j,(exp,ds,conds)in enumerate([('W03','eurosat',['W03_diag','W03_classblock','W03_top3_cap_FP64','W03_full']),('DTD_W03','dtd',['diag','classblock'])]):
  ax=a[0,j]
  for k,shot in enumerate((1,16)):
   rr=[one(S,experiment=exp,dataset=ds,shot=shot,condition=c,metric='ece_percent')for c in conds]
   ax.bar(np.arange(len(conds))+(k-.5)*.35,[val(r)for r in rr],.33,yerr=[sd(r)for r in rr],capsize=2,label=str(shot)+'-shot',color=['#527ca1','#21885e'][k])
  ax.set_xticks(range(len(conds)));ax.set_xticklabels([c.replace('W03_','').replace('top3_cap_FP64','top3-cap')for c in conds],rotation=22);ax.set_title(ds+' ID curvature');ax.set_ylabel('ECE (%)');ax.legend()
 rr=[one(B,experiment='W03W05_OOD',condition='W03_'+c,predictor='LA',score='msp',metric='auroc')for c in('diag','classblock')]
 a[0,2].bar([0,1],[val(r)*100 for r in rr],yerr=[sd(r)*100 for r in rr],capsize=3,color=['#527ca1','#21885e']);a[0,2].set_xticks([0,1]);a[0,2].set_xticklabels(['diag','class block']);a[0,2].set_ylabel('MSP AUROC (%)');a[0,2].set_title('CIFAR-10 full-ID / six-set macro')
 lam=[100,1000,10000,100000,1000000]
 for shot in(1,16):
  rr=[one(S,experiment='W05',shot=shot,condition='lambda_'+str(float(l)),metric='ece_percent')for l in lam]
  line(a[1,0],lam,[val(r)for r in rr],[sd(r)for r in rr],str(shot)+'-shot')
 a[1,0].set_title('EuroSAT: legacy clipped posterior');a[1,0].set_ylabel('ECE (%)');a[1,0].legend()
 for j,metric in enumerate(['auroc','fpr95'],1):
  rr=[one(B,experiment='new_OOD_original_baseline'if l==10000 else'W03W05_OOD',condition='original_lambda10000'if l==10000 else'W05_'+str(float(l)),predictor='LA',score='msp',metric=metric)for l in lam]
  line(a[1,j],lam,[val(r)*100 for r in rr],[sd(r)*100 for r in rr],color=COL['LA'])
  a[1,j].set_title('CIFAR-10: legacy clipped posterior');a[1,j].set_ylabel('MSP '+metric.upper()+' (%)')
 for ax in a[1]:ax.set_xscale('log');ax.set_xlabel('Posterior prior precision')
 save(fig,'F11_curvature_lambda','Curvature quality and posterior prior sensitivity','Mean +/- sample SD over three training seeds. FP64 all-class diag/block is distinct from legacy clipped curvature. Six OOD sets stay bundled per seed. T=1, L=1000.')

def f12():
 fig,a=plt.subplots(2,3,figsize=(12,7.3))
 cond=['original_text_L2on_baseline','W04_text_L2_0.0','W04_random_normmatched_L2_1.0','W04_random_normmatched_L2_0.0'];lab=['text/L2 on','text/L2 off','random/L2 on','random/L2 off']
 for k,shot in enumerate((1,16)):
  rr=[one(S,experiment='W04',condition=c,shot=shot,predictor='LA',metric='ece_percent')for c in cond]
  a[0,0].bar(np.arange(4)+(k-.5)*.33,[val(r)for r in rr],.31,yerr=[sd(r)for r in rr],capsize=2,label=str(shot)+'-shot')
 a[0,0].set_xticks(range(4));a[0,0].set_xticklabels(lab,rotation=25,ha='right');a[0,0].set_title('EuroSAT: initialization / regularization');a[0,0].set_ylabel('ECE (%)');a[0,0].legend()
 for j,metric in enumerate(['auroc','fpr95'],1):
  rr=[one(B,experiment='new_OOD_original_baseline'if c=='text_L2on'else'W04_OOD',condition='original_lambda10000'if c=='text_L2on'else c,predictor='LA',score='msp',metric=metric)for c in ['text_L2on','text_L2off','random_L2on','random_L2off']]
  a[0,j].bar(range(4),[val(r)*100 for r in rr],yerr=[sd(r)*100 for r in rr],capsize=2,color=['#21885e','#527ca1','#d98a27','#8f63aa']);a[0,j].set_xticks(range(4));a[0,j].set_xticklabels(lab,rotation=25,ha='right');a[0,j].set_title('CIFAR-10 full-ID: six-set OOD');a[0,j].set_ylabel('MSP '+metric.upper()+' (%)')
 for shot in(1,16):
  rr=[one(S,experiment='W07a',condition='W07_train_A'+str(x)+('_baseline'if x==20 else''),shot=shot,predictor='LA',metric='ece_percent')for x in(1,5,10,20)]
  line(a[1,0],[1,5,10,20],[val(r)for r in rr],[sd(r)for r in rr],str(shot)+'-shot')
 a[1,0].set_title('Training augmentation views');a[1,0].set_xlabel('Views per original image');a[1,0].set_ylabel('ECE (%)');a[1,0].legend()
 for weight in('sum','per_original_mean'):
  rr=[one(S,experiment='W07bc',condition='Acurvature_'+str(x)+'_'+weight,shot=16,metric='ece_percent')for x in(1,5,10,20)]
  line(a[1,1],[1,5,10,20],[val(r)for r in rr],[sd(r)for r in rr],weight)
 a[1,1].set_title('Curvature view weighting / 16-shot');a[1,1].set_xlabel('Curvature views');a[1,1].set_ylabel('ECE (%)');a[1,1].legend(fontsize=7)
 for shot in(1,16):
  rr=[one(S,experiment='W07bc',condition='epoch_'+str(x),shot=shot,metric='ece_percent')for x in(100,200,300)]
  line(a[1,2],[100,200,300],[val(r)for r in rr],[sd(r)for r in rr],str(shot)+'-shot')
 a[1,2].set_title('Training duration');a[1,2].set_xlabel('Epoch');a[1,2].set_ylabel('ECE (%)');a[1,2].legend()
 save(fig,'F12_prior_augmentation','Prior, augmentation and duration sensitivity','Mean +/- sample SD over three seeds. T=1, L=1000; original settings retained. W04 OOD variants have their own trained centers and posteriors. All comparisons are supportive.')

def f13():
 fig,a=plt.subplots(2,2,figsize=(10.5,7.5));ls=[1,5,10,20,50,100,200,500,1000]
 for method in('BA','LA'):
  for shot in(1,16):
   rr=[one(S,experiment='W06',method=method,predictor='BA_logit_mean'if method=='BA'else'LA',shot=shot,condition='L'+str(l),metric='ece_percent')for l in ls]
   line(a[0,0],ls,[val(r)for r in rr],[sd(r)for r in rr],method+' / '+str(shot)+'-shot',COL[method],'-'if shot==16 else'--')
 a[0,0].set_title('EuroSAT ID');a[0,0].set_ylabel('ECE (%)')
 for pred in('BA_logit_mean','BA_probability_mean','LA'):
  for ax,metric in((a[0,1],'auroc'),(a[1,0],'fpr95')):
   rr=[one(B,experiment='OOD_MCprefix',predictor=pred,condition='L'+str(l),score='msp',metric=metric)for l in ls]
   line(ax,ls,[val(r)*100 for r in rr],[sd(r)*100 for r in rr],pred,COL[pred]);ax.set_title('CIFAR-10 six-set OOD');ax.set_ylabel('MSP '+metric.upper()+' (%)')
  rr=[one(S,experiment='OOD_MCprefix',predictor=pred,condition='L'+str(l),metric='MC_error/mean_probability_TV_to_Lmax')for l in ls]
  line(a[1,1],ls,[val(r)for r in rr],[sd(r)for r in rr],pred,COL[pred])
 a[1,1].set_title('Finite-L prefix error on CIFAR test');a[1,1].set_ylabel('Mean probability TV to L=1000')
 for ax in a.flat:ax.set_xscale('log');ax.set_xlabel('Monte Carlo samples L');ax.legend(fontsize=7)
 save(fig,'F13_MC_convergence','Monte Carlo quality convergence','Error bars: SD across three trained seeds after averaging three MC streams within seed. Prefixes share samples; L=1000 is a finite reference, not the exact integral. Curves are not independent-L timing results.')

def f14():
 fig,a=plt.subplots(2,3,figsize=(13,7.6));methods=['LP','LP++','TipA','TipA-f','CrossModal','TaskRes_regular','CLAP','BA','LA'];preds=[m if m!='BA'else'BA_logit_mean'for m in methods]
 for j,metric in enumerate(['auroc','fpr95']):
  rr=[one(B,experiment='main_OOD',method=m,predictor=p,condition='T1',score='msp',metric=metric)for m,p in zip(methods,preds)]
  rr += [one(B,experiment='OOD_ensemble3',predictor='CLAP_ensemble3',score='msp',metric=metric)]
  a[0,j].bar(range(10),[val(r)*100 for r in rr],yerr=[sd(r)*100 for r in rr],capsize=2,color=['#9aa5af']*6+[COL['CLAP'],COL['BA'],COL['LA'],'#8f63aa']);a[0,j].set_xticks(range(10));a[0,j].set_xticklabels([m.replace('_regular','')for m in methods]+['CLAP ens3'],rotation=62,ha='right');a[0,j].set_ylabel('MSP '+metric.upper()+' (%)');a[0,j].set_title('CIFAR-10 / six-set OOD macro')
 scores=['msp','negative_predictive_entropy','negative_expected_entropy','negative_mutual_information','negative_total_probability_variance']
 mat=[]
 for m,p in zip(methods,preds):mat.append([val(one(B,experiment='main_OOD',method=m,predictor=p,score=s,metric='auroc'))*100 for s in scores])
 ma=np.ma.masked_invalid(np.array(mat));cm=copy.copy(plt.cm.viridis);cm.set_bad('#dddddd');im=a[0,2].imshow(ma,aspect='auto',vmin=50,vmax=95,cmap=cm)
 a[0,2].set_yticks(range(9));a[0,2].set_yticklabels([m.replace('_regular','')for m in methods]);a[0,2].set_xticks(range(5));a[0,2].set_xticklabels(['MSP','-H[p]','-E[H]','-MI','-Var'],rotation=35);a[0,2].set_title('Score AUROC (%) / gray = undefined');fig.colorbar(im,ax=a[0,2],shrink=.8)
 for j,metric in enumerate(['ece_percent','auroc']):
  ax=a[1,j]
  for k,condition in enumerate(['T1','heldout_output_TS']):
   rr=[one(S if j==0 else B,experiment='OOD_posthoc',domain='ID'if j==0 else'OOD',method=m,predictor=p,condition=condition,metric=metric,**({'score':'msp'}if j else{}))for m,p in zip(['CLAP','BA','LA'],['CLAP','BA_logit_mean','LA'])]
   ax.bar(np.arange(3)+(k-.5)*.33,[val(r)*(100 if j else 1)for r in rr],.31,yerr=[sd(r)*(100 if j else 1)for r in rr],capsize=2,label=condition)
  ax.set_xticks(range(3));ax.set_xticklabels(['CLAP','BA','LA']);ax.set_ylabel('ECE (%)'if j==0 else'MSP AUROC (%)');ax.set_title('Held-out ID-reserve output TS');ax.legend(fontsize=7)
 for k,bone in enumerate(['RN50','ViT-B/16']):
  rr=[one(B,experiment='OOD_four_predictors',backbone=bone,predictor=p,score='msp',metric='auroc')for p in['A_nonlinear_center','B_linearized_center','C_nonlinear_posterior','D_linearized_posterior']]
  a[1,2].bar(np.arange(4)+(k-.5)*.33,[val(r)*100 for r in rr],.31,yerr=[sd(r)*100 for r in rr],capsize=2,label=bone)
 a[1,2].set_xticks(range(4));a[1,2].set_xticklabels(['A','B','C','D']);a[1,2].set_ylabel('MSP AUROC (%)');a[1,2].set_title('Same-posterior components');a[1,2].legend(fontsize=7)
 save(fig,'F14_OOD_calibration','OOD detection, held-out temperature scaling and controls','Mean +/- sample SD of three training-seed bundles; each bundle contains six OOD sets. Undefined deterministic uncertainty scores are NA. Output TS uses held-out ID calibration, distinct from support-ECE P3.')

def f15():
 fig,a=plt.subplots(2,3,figsize=(12,7.6));methods=['CLAP','BA','LA','deterministic_same_LA_center'];labels=['CLAP','BA','LA','LA center']
 for j,(dataset,bone,mode,gpu)in enumerate([('eurosat','RN50','feature_calls','6656a641'),('eurosat','RN50','image_tensor_calls','6656a641'),('eurosat','ViT-B/16','image_tensor_calls','a98c679f')]):
  rr=[one(C,operation='benchmark',dataset=dataset,backbone=bone,method=m,mode=mode,batch=1)for m in methods]
  gpu=rr[0].get('GPU_UUID','unknown')[:8]
  a[0,j].bar(range(4),[number(r.get('median_ms'))for r in rr],color=[COL[m]for m in methods]);a[0,j].set_yscale('log');a[0,j].set_xticks(range(4));a[0,j].set_xticklabels(labels,rotation=25);a[0,j].set_ylabel('Median latency (ms, log scale)');a[0,j].set_title('EuroSAT '+bone+' / B1\n'+('cached feature -> head'if mode=='feature_calls'else'preprocessed image -> encoder + head')+'\nGPU '+gpu+'...')
 rr=load('W11_plot_summary.csv');struct=['diag','classblock','full','top3_diag_cap','top3_diag_no_clip','full_marginal_diag']
 rows=choose(rr,operation='posterior_cost',dataset='eurosat',shot=16,seed=1)
 # Exact labels from measured contracts; no complexity aliases are substituted.
 ss=sorted(set(r['structure']for r in rows));r=[one(rows,structure=s)for s in ss]
 a[1,0].bar(range(len(ss)),[number(x.get('phase_wall_sum_s_mean'))for x in r],yerr=[number(x.get('phase_wall_sum_s_technical_SD'))for x in r],capsize=2,color='#527ca1');a[1,0].set_yscale('log');a[1,0].set_xticks(range(len(ss)));a[1,0].set_xticklabels(ss,rotation=50,ha='right',fontsize=7);a[1,0].set_ylabel('Posterior phase total (s, log)');a[1,0].set_title('EuroSAT RN50 16-shot seed1\n3 timing repeats / GPU 6656a641...')
 for m in methods:
  q=sorted(choose(C,operation='scale_cost',axis='L',method=m),key=lambda r:number(r['value']))
  line(a[1,1],[number(r['value'])for r in q],[number(r['median_ms'])for r in q],label=m.replace('deterministic_same_LA_center','LA center'),color=COL[m])
 a[1,1].set_xscale('log');a[1,1].set_yscale('log');a[1,1].set_title('Balanced synthetic scaling / GPU 6656a641...');a[1,1].set_xlabel('L');a[1,1].set_ylabel('Median latency (ms)');a[1,1].legend(fontsize=7)
 for j,bone in enumerate(['RN50','ViT-B/16']):
  q=[one(C,operation='full_session_cost',dataset='eurosat',backbone=bone,method=m)for m in methods]
  a[1,2].bar(np.arange(4)+(j-.5)*.33,[number(x.get('median_seconds'))for x in q],.31,label=bone)
 a[1,2].set_yscale('log');a[1,2].set_xticks(range(4));a[1,2].set_xticklabels(labels,rotation=25);a[1,2].set_ylabel('Full test-session median (s)');a[1,2].set_title('EuroSAT test N=8100 / 3 repeats\nGPU 6656a641...');a[1,2].legend(fontsize=7)
 save(fig,'F15_efficiency_costs','Controlled efficiency: preserve hardware and timing boundaries','534 cost conditions / 414 parent tasks. Calls: warmup20 + 100 timed calls; full sessions: 3 repeats. Repeats are not independent models. Different GPU UUIDs are separate groups; no cross-GPU speed ranking.')

def f16():
 fig,a=plt.subplots(2,3,figsize=(12,6.8));methods=['CLAP','BA','LA','deterministic_same_LA_center'];pred=['CLAP','BA_logit_mean','LA','deterministic_same_LA_center']
 for j,ds in enumerate(['caltech101','eurosat','dtd']):
  for i,metric in enumerate(['accuracy_percent','ece_percent']):
   ax=a[i,j]
   for k,(m,p)in enumerate(zip(methods,pred)):
    rr=[one(S,experiment='SigLIP',dataset=ds,method='LA'if m=='deterministic_same_LA_center'else m,predictor=p,shot=shot,metric=metric)for shot in(1,16)]
    ax.bar(np.arange(2)+(k-1.5)*.19,[val(r)for r in rr],.18,yerr=[sd(r)for r in rr],capsize=2,color=COL[m],label='LA center'if m.startswith('deterministic')else m)
   zs=one(S,experiment='SigLIP',dataset=ds,method='zero_shot',metric=metric)
   ax.axhline(val(zs),linestyle=':',color='#222222',linewidth=1.4,label='frozen zero-shot (no seed SD)')
   ax.set_xticks([0,1]);ax.set_xticklabels(['1-shot','16-shot']);ax.set_title(ds+' / SigLIP base224');ax.set_ylabel('Accuracy (%)'if i==0 else'ECE (%)')
 a[0,0].legend(fontsize=6.5,ncol=2)
 save(fig,'F16_SigLIP','SigLIP cross-VLM extension at T=1','54 formal evaluations; 18 separate LA-center controls and 3 descriptive zero-shot evaluations. Adapter bars: mean +/- sample SD over three support seeds. Categorical adapter softmax is distinct from native SigLIP sigmoid scores.')
 x=load('SigLIP_CLIP_matched_seed_summary.csv');fig,a=plt.subplots(2,3,figsize=(12,6.8));bones=['RN50','ViT-B/16','SigLIP-base224']
 for i,shot in enumerate((1,16)):
  for j,ds in enumerate(['caltech101','eurosat','dtd']):
   ax=a[i,j]
   for k,bone in enumerate(bones):
    q=[one(x,dataset=ds,shot=shot,backbone=bone,method=m,metric='ece_percent')for m in('CLAP','BA','LA')]
    ax.bar(np.arange(3)+(k-1)*.24,[val(r)for r in q],.23,yerr=[sd(r)for r in q],capsize=2,label=bone)
   ax.set_xticks(range(3));ax.set_xticklabels(['CLAP','BA','LA']);ax.set_title(ds+' / '+str(shot)+'-shot');ax.set_ylabel('ECE (%)')
 a[0,0].legend(fontsize=7)
 save(fig,'F16b_matched_VLM_ECE','Matched-support T=1 calibration across encoders','Exact same dataset, shot, support seed and adapter method; frozen pretrained encoders differ. Mean +/- sample SD, K=3. These six matched tasks do not establish a universal VLM ranking.')

def f17():
 for shot in(1,2):
  fig,a=plt.subplots(2,3,figsize=(12,6.8))
  for i,ds in enumerate(['caltech101','eurosat']):
   for j,metric in enumerate(['accuracy_percent','ece_percent','nll']):
    ax=a[i,j]
    for m,p in [('CLAP','CLAP'),('BA','BA_logit_mean'),('LA','LA'),('LA','deterministic_same_LA_center')]:
     q=[one(R,dataset=ds,shot=shot,method=m,predictor=p,severity=sev,metric=metric)for sev in(0,1,2,3)]
     line(ax,[0,1,2,3],[val(r)for r in q],[sd(r)for r in q],'LA center'if p.startswith('deterministic')else m,COL[p],style='--'if p.startswith('deterministic')else'-')
    ax.set_title(ds+' / '+str(shot)+'-shot');ax.set_xlabel('Corruption severity (0 = clean)');ax.set_xticks([0,1,2,3]);ax.set_ylabel({'accuracy_percent':'Accuracy (%)','ece_percent':'ECE (%)','nll':'NLL'}[metric]);ax.legend(fontsize=7)
  save(fig,'F17_corruptions'if shot==1 else'F17b_corruptions_2shot','Paired corruption robustness / '+str(shot)+'-shot','Mean +/- seed SD after averaging brightness, blur and Gaussian noise within each seed/severity. Clean model and MC draws are shared across conditions. K=3; no adversarial-robustness or corruption-tuned claims.')

if __name__=='__main__':
 for f in(f10,f11,f12,f13,f14,f15,f16,f17):
  if len(sys.argv)>1 and f.__name__ not in sys.argv[1:]:continue
  f();print(f.__name__,flush=True)
 CAT+=EXTRA
 for entry in CAT:
  if all(Path(entry[k]).is_file()for k in('png','pdf','svg')):entry['status']='rendered'
 (O/'figure_catalog.json').write_text(json.dumps(CAT,indent=2)+'\n');print('rendered',len(CAT))
