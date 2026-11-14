"""Scientific plots from verified real result artifacts only.

No demonstration quality figures. Synthetic/diagnostic inputs are rejected
before a figure/output directory is created. Seed bands are descriptive sample
SD, not independent-image confidence intervals or Gaussian-validity evidence.
"""
import json
from pathlib import Path
import re

import numpy as np

from .data import canonical_hash, file_sha256


def _scientific(collection):
    if (collection.get('status')!='complete' or collection.get('scientific_results') is not True
            or collection.get('synthetic_engineering_not_scientific')
            or collection.get('source_kind')!='validated_completed_run_artifacts'
            or collection.get('verified_file_hashes') is not True):
        raise ValueError('Scientific plots require completed verified real results; synthetic/diagnostic illustration is forbidden')
    for row in collection['records']:
        if file_sha256(row['report_path']) != row['report_sha256']:
            raise ValueError('A plotted source report changed after collection')
        report=json.loads(Path(row['report_path']).read_text(encoding='utf-8'))
        if (report.get('status')!='evaluation_complete' or report.get('formal_results') is not True
                or report.get('diagnostic_only') or report.get('bank_metadata',{}).get('synthetic_fixture')):
            raise ValueError('Underlying run provenance is diagnostic/synthetic; a collection flag cannot promote it')
        if file_sha256(Path(row['evaluation_dir'])/'probabilities.pt') != row['probabilities_sha256']:
            raise ValueError('A plotted source probability artifact changed after collection')


def _rows(collection, dataset, shot, backbone, view):
    _scientific(collection)
    method='BA' if view in ('BA_logit_mean','BA_probability_mean') else view
    rows=sorted([r for r in collection['records'] if r['dataset']==dataset and r['shot']==shot
                 and r['backbone']==backbone and r['method']==method],key=lambda r:r['seed'])
    if [r['seed'] for r in rows] != [1,2,3]:
        raise ValueError('Exactly the three prespecified actual seed results are required')
    if any(view not in r['metrics'] for r in rows):
        raise ValueError('Requested aggregation output is missing')
    return rows


def _figure(output):
    path=Path(output)
    if path.exists() or path.with_suffix(path.suffix+'.provenance.json').exists():
        raise FileExistsError(path)
    if path.suffix.lower() not in ('.png','.pdf','.svg'):
        raise ValueError('Use PNG/PDF/SVG for a standalone scientific figure')
    import matplotlib
    matplotlib.use('Agg',force=True)
    from matplotlib import pyplot as plt
    path.parent.mkdir(parents=True,exist_ok=True)
    return path,plt


def _save(fig,path,plt,provenance):
    fig.tight_layout(); fig.savefig(path,dpi=220,bbox_inches='tight'); plt.close(fig)
    provenance.update(figure_sha256=file_sha256(path),scientific_results=True,
                      seed_band='sample_SD_ddof1_descriptive_not_CI',no_demonstration_values=True)
    path.with_suffix(path.suffix+'.provenance.json').write_text(
        json.dumps(provenance,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return str(path.resolve())


def plot_reliability(collection, *, dataset, shot, backbone, view, output):
    rows=_rows(collection,dataset,shot,backbone,view)
    bins=[r['metrics'][view]['ece_bins'] for r in rows]
    boundaries=[[(b['lower'],b['upper']) for b in values] for values in bins]
    if any(item != boundaries[0] for item in boundaries[1:]):
        raise ValueError('Reliability seed curves use different fixed-width bin edges')
    x,y,sd,n=[],[],[],[]
    for index in range(len(bins[0])):
        occupied=[values[index] for values in bins if values[index]['count']]
        if not occupied: continue
        x.append(float(np.mean([item['mean_confidence'] for item in occupied])))
        accuracy=[item['accuracy'] for item in occupied]
        y.append(float(np.mean(accuracy))); sd.append(float(np.std(accuracy,ddof=1)) if len(accuracy)>1 else 0.)
        n.append(len(accuracy))
    path,plt=_figure(output); fig,ax=plt.subplots(figsize=(5.2,4.4))
    ax.plot([0,1],[0,1],color='.6',linestyle='--',linewidth=1)
    ax.errorbar(x,y,yerr=sd,fmt='o-',capsize=3,label='Seed bin means ± sample SD')
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean seed bin confidence',ylabel='Mean seed bin accuracy')
    ax.legend(fontsize=8)
    return _save(fig,path,plt,{'plot':'reliability_seed_variation','dataset':dataset,'shot':shot,'backbone':backbone,
        'view':view,'occupied_seed_counts_per_drawn_bin':n,'empty_seed_bins_excluded_not_zero_filled':True,
        'source_report_sha256':[r['report_sha256'] for r in rows]})


def plot_risk_coverage(collection, *, dataset, shot, backbone, view, output):
    rows=_rows(collection,dataset,shot,backbone,view)
    curves=[r['metrics'][view]['risk_coverage'] for r in rows]
    coverage=np.asarray(curves[0]['coverage'],dtype=float)
    if any(not np.array_equal(coverage,np.asarray(curve['coverage'])) for curve in curves):
        raise ValueError('Risk curves use different prefix coverage grids; no silent interpolation')
    risk=np.asarray([curve['risk'] for curve in curves],dtype=float)
    if not np.isfinite(risk).all(): raise ValueError('Nonfinite saved risk curve')
    mean,sd=risk.mean(0),risk.std(0,ddof=1)
    path,plt=_figure(output);fig,ax=plt.subplots(figsize=(5.4,4.0))
    ax.plot(coverage,mean,label='Seed mean risk')
    ax.fill_between(coverage,np.maximum(0,mean-sd),np.minimum(1,mean+sd),alpha=.2,label='± sample SD')
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Selected coverage',ylabel='Selective risk');ax.legend(fontsize=8)
    return _save(fig,path,plt,{'plot':'risk_coverage','dataset':dataset,'shot':shot,'backbone':backbone,'view':view,
        'tie_rules':[curve['tie_rule'] for curve in curves],
        'source_report_sha256':[r['report_sha256'] for r in rows]})


def plot_class_selection_heatmap(collection, *, dataset, shot, backbone, view, output, threshold=.9):
    rows=_rows(collection,dataset,shot,backbone,view)
    values=[]
    for row in rows:
        rate=row['metrics'][view]['per_class']['thresholds'][str(float(threshold))]['true_class_selection_rate']
        values.append([np.nan if value is None else value for value in rate])
    values=np.asarray(values,dtype=float)
    if values.ndim!=2 or values.shape[1]<1 or np.isinf(values).any(): raise ValueError('Invalid class rates')
    path,plt=_figure(output);fig,ax=plt.subplots(figsize=(min(18,max(6,values.shape[1]/9)),3.1))
    image=ax.imshow(np.ma.masked_invalid(values),aspect='auto',vmin=0,vmax=1,interpolation='nearest',cmap='viridis')
    ax.set_yticks([0,1,2],labels=['Seed 1','Seed 2','Seed 3']);ax.set_xlabel('Actual true-class ID')
    stride=max(1,int(np.ceil(values.shape[1]/20)));ax.set_xticks(np.arange(0,values.shape[1],stride))
    fig.colorbar(image,ax=ax,label='High-confidence selected fraction within class')
    return _save(fig,path,plt,{'plot':'per_true_class_selection_heatmap','threshold':float(threshold),
        'strict_confidence_greater_than_threshold':True,'absent_test_classes_masked_not_zero':True,
        'dataset':dataset,'shot':shot,'backbone':backbone,'view':view,
        'source_report_sha256':[r['report_sha256'] for r in rows]})


def plot_mc_convergence(report_paths, *, series, metric, output):
    """True-prefix MC paths at one fixed fitted checkpoint, never a mock curve."""
    if series not in ('LA_linearized','BA_released','BA_probability_mean'):
        raise ValueError('Choose an explicitly named predictor/aggregation series')
    paths=[Path(path).resolve() for path in report_paths]
    if not paths: raise ValueError('Actual MC-prefix report paths are required')
    rows=[]
    for path in paths:
        row=json.loads(path.read_text(encoding='utf-8'))
        if (row.get('status')!='complete' or row.get('operation')!='MC_prefix'
                or row.get('scientific_results') is not True or row.get('diagnostic_only')
                or row.get('scope')!='authorized_mechanism_experiment'):
            raise ValueError('MC plotting requires completed gated real true-prefix results')
        if file_sha256(path.parent/'probabilities.pt') != row.get('probabilities_sha256'):
            raise ValueError('MC probability artifact hash mismatch')
        if file_sha256(path.parent/'rng_and_draws.pt') != row.get('RNG_artifact_sha256'):
            raise ValueError('MC true-prefix RNG artifact hash mismatch')
        config=json.loads((Path(row['run_dir'])/'config.json').read_text(encoding='utf-8'))
        if canonical_hash(config) != row.get('config_sha256'):
            raise ValueError('MC fitted configuration changed')
        curve={int(match.group(1)):entry[metric] for name,entry in row['metrics'].items()
               if (match:=re.fullmatch(re.escape(series)+r'_L(\d+)',name))}
        if not curve or any(value is None or not np.isfinite(value) for value in curve.values()):
            raise ValueError('No complete finite saved MC metric curve')
        rows.append((row,curve,file_sha256(path)))
    identity=lambda r:(r['config_sha256'],r['identity']['center_sha256'],r['temperature'],r['method'])
    if any(identity(row)!=identity(rows[0][0]) for row,_,_ in rows[1:]):
        raise ValueError('MC paths must share one exact fitted center/configuration/temperature')
    if len({row['MC_seed'] for row,_,_ in rows}) != len(rows):
        raise ValueError('Duplicate MC seeds cannot count as path variation')
    grid=sorted(rows[0][1])
    if any(sorted(curve)!=grid for _,curve,_ in rows):
        raise ValueError('MC paths have missing prefixes; no available-prefix deletion')
    values=np.asarray([[curve[k] for k in grid] for _,curve,_ in rows],dtype=float)
    mean=values.mean(0);sd=values.std(0,ddof=1) if len(rows)>1 else None
    path,plt=_figure(output);fig,ax=plt.subplots(figsize=(5.4,4.0));ax.plot(grid,mean,'o-',label='MC path mean')
    if sd is not None: ax.fill_between(grid,mean-sd,mean+sd,alpha=.2,label='± MC-path sample SD')
    ax.set_xscale('log');ax.set(xlabel='Actual shared-noise prefix length L',ylabel=metric);ax.legend(fontsize=8)
    return _save(fig,path,plt,{'plot':'true_MC_prefix_quality','series':series,'metric':metric,
        'MC_path_count':len(rows),'MC_variability_estimated':len(rows)>1,
        'one_fixed_fitted_model_not_training_seed_variability':True,
        'quality_curve_not_standalone_L_latency':True,'source_report_sha256':[digest for _,_,digest in rows]})
