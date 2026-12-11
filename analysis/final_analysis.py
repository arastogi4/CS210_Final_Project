"""Validate saved runs and summarize final experiments."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['lr','nb','rf','mlp','distilbert']
METRICS = ['accuracy','f1','false_negative_rate']
CORE = ['pooled','cross_ceas_to_enron','cross_enron_to_ceas','cross_ceas_enron_ling_nazario_nigerian_fraud_to_spamassassin']
SHORT = dict(zip(CORE,['Pooled near','CEAS → Enron','Enron → CEAS','Five → SpamAssassin']))
SHORT.update({'within_ceas':'Within CEAS','within_enron':'Within Enron','cross_enron_ling_nazario_nigerian_fraud_spamassassin_to_ceas':'Five → CEAS','cross_ceas_ling_nazario_nigerian_fraud_spamassassin_to_enron':'Five → Enron','cross_ceas_enron_nazario_nigerian_fraud_spamassassin_to_ling':'Five → Ling'})


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identity(frame, label):
    require(frame.email_id.notna().all() and frame.email_id.is_unique, 'Missing or duplicate email IDs')
    require(frame[label].isin([0,1]).all() and frame.source.notna().all(), 'Invalid labels/source')
    result = frame.set_index('email_id')[['source',label]].rename(columns={label:'label'}).sort_index()
    result = result.astype({'source': object, 'label': 'int64'})
    result.index = pd.Index(result.index, dtype=object, name='email_id')
    return result


def validate_cluster_identity(pred, cluster_identity, run_id):
    actual = identity(pred, 'actual_label')
    require(actual.index.isin(cluster_identity.index).all(), f'{run_id}: missing cluster email IDs')
    expected = cluster_identity.loc[actual.index]
    require(actual.equals(expected), f'{run_id}: cluster source/label mismatch')


def scores(v):
    tn,fp,fn,tp = np.moveaxis(np.asarray(v,dtype=float),-1,0)
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.stack([(tn+tp)/(tn+fp+fn+tp),2*tp/(2*tp+fp+fn),fn/(fn+tp)],axis=-1)


def counts(p):
    return np.bincount(2*p.actual_label.to_numpy(dtype=int)+p.predicted_label.to_numpy(dtype=int),minlength=4)


def condition(m):
    if m['model'] in ('mlp','distilbert'):
        return 'matched' if m['condition'] in ('size-matched','matched') else m['condition']
    e=m['experiment']
    if e.endswith('_representative_sensitivity'): return str(m['representative_policy'])
    if e.endswith('_deduplicated'): return 'deduplicated'
    if e.endswith('_size_matched'): return 'matched'
    if e.endswith('_features_only'): return 'structural_only'
    if m['balanced']: return 'oversampling'
    if m['preprocessing']=='minimal': return 'minimal'
    if m['engineered']: return 'structural_plus_tfidf'
    return 'original'


def base_name(e):
    for suffix in ['_representative_sensitivity','_deduplicated','_size_matched','_features_only']:
        if e.endswith(suffix): return e[:-len(suffix)]
    return e


def load(path, family):
    rows=[]; preds={}; compositions={}; validation={}; checks=[]; global_labels={}; base_cache={}; identity_cache={}
    with ZipFile(path) as z:
        names={n.replace('\\','/'):n for n in z.namelist() if not n.endswith(('/', '\\'))}
        def csv(n):
            with z.open(names[n]) as f: return pd.read_csv(f)
        def js(n): return json.loads(z.read(names[n]))
        if family=='classical':
            entries=[('',r) for _,r in csv('metrics.csv').iterrows()]
        else:
            suffix='/metrics_mlp.csv' if family=='mlp' else '/metrics_transformer.csv'
            entries=[]
            for name in sorted(names):
                if name.endswith(suffix):
                    t=csv(name); require(len(t)==1,name); entries.append((name.rsplit('/',1)[0]+'/',t.iloc[0]))
        for prefix,m in entries:
            rid=m.experiment_id; require(rid not in preds,rid)
            p=csv(prefix+f'predictions/{rid}.csv'); cfg=js(prefix+f'predictions/{rid}.json')
            require(p.experiment_id.eq(rid).all(),f'{rid}: prediction experiment ID')
            for key in ['experiment_id','split_id','model','strategy','experiment','preprocessing','engineered','sampling_seed','representative_policy']:
                if key in cfg and key in m and not pd.isna(m[key]): require(cfg[key]==m[key],f'{rid}: config {key}')
            require(p.predicted_label.isin([0,1]).all() and p.positive_probability.between(0,1).all(),f'{rid}: invalid predictions')
            pi=identity(p,'actual_label')
            member=prefix+f'splits/{rid}_membership.csv'; base=prefix+f'splits/{m.split_id}.csv'
            explicit=member in names; chosen=member if explicit else base
            require(chosen in names,f'{rid}: missing membership')
            if not explicit and chosen in base_cache: s=base_cache[chosen]
            else:
                s=csv(chosen)
                if not explicit: base_cache[chosen]=s
            require(s.email_id.notna().all() and s.email_id.is_unique and s.target.isin([0,1]).all() and s.source.notna().all(),f'{rid}: invalid membership')
            require(s.partition.isin(['train','test','validation']).all(),f'{rid}: partition')
            if explicit:
                require(s.experiment_id.eq(rid).all() and s.split_id.eq(m.split_id).all(),f'{rid}: membership metadata')
            if chosen not in identity_cache: identity_cache[chosen]=identity(s[s.partition=='test'],'target')
            require(pi.equals(identity_cache[chosen]),f'{rid}: test membership mismatch')
            if explicit: identity_cache.pop(chosen)
            for part,field in [('train','train_records'),('test','test_records'),('validation','validation_records')]:
                if field in m and pd.notna(m[field]): require((s.partition==part).sum()==m[field],f'{rid}: {part} count')
            if family=='classical' and explicit:
                shared=prefix+f'splits/{m.split_id}.csv'
                if shared not in base_cache: base_cache[shared]=csv(shared)
                bs=base_cache[shared]
                if shared not in identity_cache: identity_cache[shared]=identity(bs[bs.partition=='test'],'target')
                require(pi.equals(identity_cache[shared]),f'{rid}: shared test mismatch')
                train=identity(s[s.partition=='train'],'target'); train_key=shared+'-train'
                if train_key not in identity_cache: identity_cache[train_key]=identity(bs[bs.partition=='train'],'target')
                orig=identity_cache[train_key]
                require(train.equals(orig.reindex(train.index)),f'{rid}: train not subset of split')
            c=counts(p); require(np.array_equal(c,m[['tn','fp','fn','tp']].to_numpy(dtype=int)),f'{rid}: confusion counts')
            require(np.allclose(scores(c),m[METRICS].to_numpy(dtype=float),equal_nan=True),f'{rid}: metric mismatch')
            row=m.to_dict(); row['analysis_condition']=condition(m); row['base_experiment']=base_name(m.experiment); rows.append(row)
            preds[rid]=p[['email_id','source','actual_label','predicted_label']].sort_values('email_id').reset_index(drop=True)
            compositions[rid]=s[s.partition=='train'].groupby(['source','target']).size().sort_index()
            if family!='classical': validation[rid]=identity(s[s.partition=='validation'],'target')
            checks.append(dict(experiment_id=rid,model=m.model,split_id=m.split_id,test_records=len(p),membership='experiment' if explicit else 'shared split',validated=True))
    return rows,preds,compositions,validation,checks


def paired(a,b):
    require(identity(a,'actual_label').equals(identity(b,'actual_label')), 'Paired test IDs/labels/sources differ')


def cluster_intervals(frames, cluster_map, repetitions=2000, seed=42):
    """All conditions use the same sampled clusters; last frame is dedup."""
    a=frames[0]; ids=a.email_id
    cl=cluster_map.reindex(ids)
    require(cl.notna().all(),'Missing cluster IDs')
    _, group=np.unique(cl.to_numpy(),return_inverse=True)
    n=int(group.max())+1
    matrix=[]
    for p in frames:
        paired(a,p)
        p=p.set_index('email_id').loc[ids]
        code=2*p.actual_label.to_numpy(dtype=int)+p.predicted_label.to_numpy(dtype=int)
        matrix.append(np.bincount(4*group+code,minlength=n*4).reshape(n,4))
    arr=np.stack(matrix,axis=1).reshape(n,-1).astype(float)
    rng=np.random.default_rng(seed); sims=np.empty((repetitions,len(frames),3))
    for i in range(repetitions):
        weights=np.bincount(rng.integers(n,size=n),minlength=n)
        sims[i]=scores((weights@arr).reshape(len(frames),4))
    point=scores(arr.sum(axis=0).reshape(len(frames),4))
    contrasts=[(point[-1]-point[j],sims[:,-1]-sims[:,j]) for j in range(len(frames)-1)]
    contrasts.append((point[-1]-point[1:-1].mean(axis=0),sims[:,-1]-sims[:,1:-1].mean(axis=1)))
    out=[]
    for j,(p,d) in enumerate(contrasts):
        for k,metric in enumerate(METRICS):
            v=d[:,k]; v=v[np.isfinite(v)]; bounds=np.percentile(v,[2.5,97.5]) if len(v) else [np.nan,np.nan]
            out.append(dict(contrast_index=j,metric=metric,difference_pp=100*p[k],lower_pp=100*bounds[0],upper_pp=100*bounds[1],valid_replicates=len(v),skipped=repetitions-len(v),clusters=n))
    return out


def plot(table,title,ylabel,path):
    ax=table.plot.bar(figsize=(12,5),width=.82); ax.set_title(title); ax.set_ylabel(ylabel); ax.set_xlabel(''); ax.tick_params(axis='x',rotation=20); ax.legend(fontsize=8); ax.figure.tight_layout(); ax.figure.savefig(path,dpi=220); plt.close(ax.figure)



def control_plots(controls, errors, out):
    for metric in METRICS:
        t=controls[controls.metric==metric].pivot(index='experiment',columns='model',values='dedup_minus_mean_pp')
        pooled=t.reindex(index=CORE[:1],columns=MODELS).T
        pooled.columns=['Dedup minus matched mean']
        plot(pooled,'Pooled training reduction',metric.replace('_',' ').title()+' difference (pp)',out/f'final_control_{metric}.png')
        cross=t.reindex(index=CORE[1:],columns=MODELS[:3]); cross.index=[SHORT[x] for x in cross.index]
        plot(cross,'Cross-source training reduction',metric.replace('_',' ').title()+' difference (pp)',out/f'final_cross_control_{metric}.png')
    t=controls[(controls.metric=='accuracy')&(controls.experiment=='pooled')].set_index('model').reindex(MODELS)
    table=t[['original','deduplicated','matched_mean']]*100
    table.columns=['Original','Deduplicated','Matched mean']
    err=pd.DataFrame(0.,index=table.index,columns=table.columns); err['Matched mean']=t.sample_sd*100
    ax=table.plot.bar(yerr=err,figsize=(10,5),capsize=3); ax.set_ylim(0,105); ax.set_ylabel('Accuracy (%)'); ax.set_title('Pooled training reduction (matched error bars: sample SD)'); ax.tick_params(axis='x',rotation=0); ax.set_xlabel(''); ax.figure.tight_layout(); ax.figure.savefig(out/'final_pooled_controls_sd.png',dpi=220); plt.close(ax.figure)
    e=errors[(errors.experiment=='pooled')&(errors.strategy=='near')&(errors.condition.isin(['original','deduplicated']))]
    t=e.pivot(index=['source','model'],columns='condition',values='fnr'); delta=(t.deduplicated-t.original).unstack('model').reindex(columns=MODELS)*100
    plot(delta,'Pooled false-negative rate change by source','Dedup minus original FNR (pp)',out/'final_source_fnr_change.png')


def cluster_plot(out):
    t=pd.read_csv(out/'final_largest_cluster_errors.csv')
    t=t[(t.group=='largest')&(t.condition=='deduplicated')].set_index('model').reindex(MODELS)
    plot(t[['tp','fn']].rename(columns={'tp':'Correct positive','fn':'False negative'}),'Largest CEAS test cluster after training deduplication','Email count',out/'final_largest_cluster_errors.png')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('archive_dir',type=Path); ap.add_argument('--clusters',type=Path); ap.add_argument('--features',type=Path); ap.add_argument('--pairs',type=Path); ap.add_argument('--output',type=Path,default=ROOT/'results/figures'); args=ap.parse_args(); out=args.output; out.mkdir(parents=True,exist_ok=True)
    rows=[]; preds={}; comps={}; vals={}; checks=[]
    for family,name in [('classical','CS210_classical_results_159.zip'),('mlp','CS210_MLP_results.zip'),('distilbert','CS210_DistilBERT_results.zip')]:
        r,p,c,v,k=load(args.archive_dir/name,family); rows.extend(r); preds.update(p); comps.update(c); vals.update(v); checks.extend(k); print(f'{family}: {len(r)} runs, {sum(map(len,p.values())):,} predictions',flush=True)
    m=pd.DataFrame(rows); require(m.groupby('model').size().to_dict()==dict(lr=53,nb=53,rf=53,mlp=10,distilbert=10),'Inventory mismatch'); require(m.experiment_id.is_unique,'Duplicate experiment IDs')
    pd.DataFrame(checks).to_csv(out/'final_validation.csv',index=False)
    cols=['experiment_id','model','split_id','base_experiment','strategy','analysis_condition','sampling_seed','train_records','validation_records','test_records','test_positive_rate',*METRICS,'tn','fp','fn','tp']
    m[cols].to_csv(out/'final_metrics_summary.csv',index=False)
    errors=[]
    for r in m.itertuples():
        for source,p in preds[r.experiment_id].groupby('source'):
            tn,fp,fn,tp=counts(p); errors.append(dict(experiment_id=r.experiment_id,model=r.model,experiment=r.base_experiment,strategy=r.strategy,condition=r.analysis_condition,sampling_seed=r.sampling_seed,source=source,records=len(p),positives=fn+tp,positive_rate=(fn+tp)/len(p),tn=tn,fp=fp,fn=fn,tp=tp,fnr=fn/(fn+tp) if fn+tp else np.nan,fpr=fp/(fp+tn) if fp+tn else np.nan))
    errors=pd.DataFrame(errors); errors.to_csv(out/'final_source_errors.csv',index=False)
    clusters=None
    if args.clusters:
        cl=pd.read_parquet(args.clusters,columns=['email_id','source','label','duplicate_cluster_id','text_hash','cluster_size']); identity(cl,'label'); require(len(cl)==82486 and cl.duplicate_cluster_id.notna().all() and cl.duplicate_cluster_id.nunique()==72624,'Cluster inventory mismatch'); clusters=cl.set_index('email_id').duplicate_cluster_id
        ci=identity(cl,'label')
        for rid, p in preds.items(): validate_cluster_identity(p, ci, rid)
        group=cl.groupby('duplicate_cluster_id'); sizes=group.size(); require(cl.cluster_size.eq(cl.duplicate_cluster_id.map(sizes)).all(),'Cluster size mismatch')
        conflict=group.label.nunique().loc[lambda x:x>1].index; largest=sizes.idxmax(); require(len(conflict)==1,'Conflict count mismatch')
        special=cl[cl.duplicate_cluster_id.isin([largest,*conflict])].copy(); special['group']=np.where(special.duplicate_cluster_id.eq(largest),'largest','conflicting')
        special.groupby(['group','source','label']).agg(records=('email_id','size'),unique_exact_hashes=('text_hash','nunique')).reset_index().to_csv(out/'final_largest_cluster_composition.csv',index=False)
        if args.pairs:
            pairs=pd.read_parquet(args.pairs); require(len(pairs)==1464277 and pairs.similarity.between(.85,1).all(),'Pair inventory mismatch')
            ca=pairs.email_id_a.map(clusters); cb=pairs.email_id_b.map(clusters); require(ca.notna().all() and ca.eq(cb).all(),'Pair cluster mismatch')
            require(not pairs.email_id_a.eq(pairs.email_id_b).any() and not pairs[['email_id_a','email_id_b']].duplicated().any(),'Repeated or self pairs')
            require((pairs.source_a!=pairs.source_b).sum()==659,'Cross-source pair count mismatch')
            info=[]
            for name,cid in [('largest',largest),('conflicting',conflict[0])]:
                v=pairs.loc[ca.eq(cid),'similarity']; n=int(sizes[cid]); info.append(dict(group=name,records=n,verified_pairs=len(v),possible_pairs=n*(n-1)//2,minimum_similarity=v.min(),median_similarity=v.median(),maximum_similarity=v.max()))
            pd.DataFrame(info).to_csv(out/'final_cluster_pair_summary.csv',index=False)
        detail=[]
        for r in m[(m.base_experiment=='pooled')&(m.strategy=='near')&m.analysis_condition.isin(['original','deduplicated','matched'])].itertuples():
            p=preds[r.experiment_id]; mask=p.email_id.map(clusters).eq(largest)
            for name,q in [('largest',p[mask]),('other',p[~mask])]:
                tn,fp,fn,tp=counts(q); detail.append(dict(model=r.model,condition=r.analysis_condition,seed=r.sampling_seed,group=name,records=len(q),tn=tn,fp=fp,fn=fn,tp=tp))
        pd.DataFrame(detail).to_csv(out/'final_largest_cluster_errors.csv',index=False)
        cluster_plot(out)
    if args.features:
        require(clusters is not None,'Provide --clusters with --features'); f=pd.read_parquet(args.features); require(f.email_id.is_unique,'Duplicate feature IDs'); features=['character_count','word_count','subject_length','url_count','exclamation_count','digit_ratio','uppercase_ratio','suspicious_keyword_count']; j=cl[['email_id','source','label']].merge(f[['email_id',*features]],on='email_id',validate='one_to_one'); require(len(j)==len(cl)==len(f),'Feature coverage mismatch'); require(j[features].notna().all().all(),'Missing features'); j.groupby(['source','label'])[features].quantile([.25,.5,.75]).rename_axis(index=['source','label','quantile']).to_csv(out/'final_feature_quartiles.csv')
        detail=[]
        for r in m[(m.base_experiment.isin(CORE))&(m.strategy=='near')&m.analysis_condition.isin(['original','deduplicated'])].itertuples():
            p=preds[r.experiment_id]; q=p.merge(j[['email_id',*features]],on='email_id',validate='one_to_one'); require(len(q)==len(p),'Missing prediction features'); q=q[q.actual_label==1]
            for (source,pred),g in q.groupby(['source','predicted_label']):
                for feature in features:
                    v=g[feature].quantile([.25,.5,.75]); detail.append(dict(model=r.model,experiment=r.base_experiment,condition=r.analysis_condition,source=source,outcome='TP' if pred else 'FN',records=len(g),feature=feature,q1=v.iloc[0],median=v.iloc[1],q3=v.iloc[2]))
        pd.DataFrame(detail).to_csv(out/'final_error_feature_quartiles.csv',index=False)
    controls=[]; contrasts=[]; paired_errors=[]; intervals=[]; base=m[(m.analysis_condition=='original')&(m.strategy=='near')]
    for model in MODELS:
        for experiment in (CORE if model in MODELS[:3] else CORE[:1]):
            g=m[(m.model==model)&(m.base_experiment==experiment)&(m.strategy=='near')]; a=g[g.analysis_condition=='original']; b=g[g.analysis_condition=='deduplicated']; c=g[g.analysis_condition=='matched'].sort_values('sampling_seed'); require(len(a)==len(b)==1 and c.sampling_seed.tolist()==[42,43,44,45,46],f'{model} {experiment}: controls')
            a=a.iloc[0]; b=b.iloc[0]; refs=[a.experiment_id,*c.experiment_id]; dp=preds[b.experiment_id]
            for rid in refs:
                paired(preds[rid],dp)
                if model in MODELS[3:]: require(vals[rid].equals(vals[b.experiment_id]),'Validation membership mismatch')
            for rid in c.experiment_id: require(comps[rid].equals(comps[b.experiment_id]),'Matched training composition mismatch')
            for metric in METRICS:
                v=c[metric]; controls.append(dict(model=model,experiment=experiment,metric=metric,original=a[metric],deduplicated=b[metric],matched_mean=v.mean(),sample_sd=v.std(ddof=1),minimum=v.min(),maximum=v.max(),dedup_minus_mean_pp=(b[metric]-v.mean())*100))
                for label,value in [('original',a[metric]),*[(f'matched_{int(r.sampling_seed)}',getattr(r,metric)) for r in c.itertuples()],('matched_mean',v.mean())]: contrasts.append(dict(model=model,experiment=experiment,comparison=label,metric=metric,difference_pp=(b[metric]-value)*100))
            for label,rid in zip(['original',*[f'matched_{i}' for i in range(42,47)]],refs):
                p=preds[rid]; j=dp.merge(p,on=['email_id','source','actual_label'],suffixes=('_dedup','_ref'),validate='one_to_one')
                for (source,y),h in j.groupby(['source','actual_label']):
                    de=h.predicted_label_dedup.ne(y); re=h.predicted_label_ref.ne(y); paired_errors.append(dict(model=model,experiment=experiment,comparison=label,source=source,label=y,records=len(h),new_errors=int((de&~re).sum()),corrected_errors=int((~de&re).sum()),both_wrong=int((de&re).sum()),both_correct=int((~de&~re).sum())))
            if clusters is not None:
                for r in cluster_intervals([preds[rid] for rid in refs]+[dp],clusters):
                    r['comparison']=['original',*[f'matched_{i}' for i in range(42,47)],'matched_mean'][r.pop('contrast_index')]; intervals.append(dict(model=model,experiment=experiment,**r))
                print(f'Bootstrap: {model} / {experiment}',flush=True)
    controls=pd.DataFrame(controls); controls.to_csv(out/'final_control_statistics.csv',index=False); pd.DataFrame(contrasts).to_csv(out/'final_paired_point_differences.csv',index=False); pd.DataFrame(paired_errors).to_csv(out/'final_paired_source_errors.csv',index=False)
    if intervals:
        iv=pd.DataFrame(intervals); require(len(iv)==294,'Bootstrap contrast count'); iv.to_csv(out/'final_cluster_bootstrap.csv',index=False)
        for metric in METRICS:
            t=iv[(iv.comparison=='matched_mean')&(iv.metric==metric)].copy(); t['group']=t.experiment.map(SHORT)+' / '+t.model; y=np.arange(len(t)); fig,ax=plt.subplots(figsize=(10,7)); ax.hlines(y,t.lower_pp,t.upper_pp); ax.scatter(t.difference_pp,y); ax.axvline(0,color='gray',linestyle='--'); ax.set_yticks(y,t.group); ax.set_xlabel(metric.replace('_',' ').title()+' difference (pp)'); ax.set_title('Dedup vs matched mean: paired cluster-bootstrap 95% intervals'); fig.tight_layout(); fig.savefig(out/f'final_bootstrap_{metric}.png',dpi=220); plt.close(fig)
    else: print('Cluster bootstrap skipped: supply authoritative --clusters parquet.',flush=True)
    for e in CORE:
        ids=base[base.base_experiment==e].experiment_id.tolist(); require(len(ids)==5,e)
        for rid in ids[1:]: paired(preds[ids[0]],preds[rid])
    for metric in METRICS:
        t=base[base.base_experiment.isin(CORE)].pivot(index='base_experiment',columns='model',values=metric).reindex(index=CORE,columns=MODELS)*100; t.index=[SHORT[x] for x in t.index]; plot(t,'Five-model comparison',metric.replace('_',' ').title()+' (%)',out/f'final_model_{metric}.png')
    control_plots(controls,errors,out)
    ab=[]
    for r in m[(m.model.isin(MODELS[:3]))&(m.base_experiment.isin(CORE))&(m.analysis_condition.isin(['structural_only','structural_plus_tfidf','minimal','oversampling','longest_text_then_email_id','random_representative']))].itertuples():
        ref=base[(base.model==r.model)&(base.base_experiment==r.base_experiment)].iloc[0]
        if r.analysis_condition in ['longest_text_then_email_id','random_representative']:
            ref=m[(m.model==r.model)&(m.base_experiment==r.base_experiment)&(m.analysis_condition=='deduplicated')].iloc[0]
        paired(preds[ref.experiment_id],preds[r.experiment_id])
        for metric in METRICS: ab.append(dict(model=r.model,experiment=r.base_experiment,condition=r.analysis_condition,metric=metric,difference_pp=100*(getattr(r,metric)-ref[metric])))
    ab=pd.DataFrame(ab); ab.to_csv(out/'final_ablation_differences.csv',index=False)
    for metric in METRICS:
        t=ab[(ab.metric==metric)&~ab.condition.isin(['longest_text_then_email_id','random_representative'])].copy(); t['group']=t.experiment.map(SHORT)+' / '+t.model; plot(t.pivot(index='group',columns='condition',values='difference_pp'),'Ablations vs standard TF-IDF',metric.replace('_',' ').title()+' difference (pp)',out/f'final_ablation_{metric}.png')
    t=ab[(ab.metric=='accuracy')&ab.condition.isin(['longest_text_then_email_id','random_representative'])].pivot(index='model',columns='condition',values='difference_pp'); plot(t,'Representative selection vs original dedup policy','Accuracy difference (pp)',out/'final_representative_sensitivity.png')
    t=base[base.model.isin(MODELS[:3])].pivot(index='base_experiment',columns='model',values='accuracy')*100; t.index=[SHORT.get(x,x) for x in t.index]; plot(t,'Within-source and held-out source performance','Accuracy (%)',out/'final_source_generalization.png')
    print(f'Validated {len(m)} runs; {len(contrasts)} paired metric point contrasts; {len(intervals)} bootstrap intervals.',flush=True)

if __name__=='__main__': main()
