"""Control statistics and paired cluster bootstrap."""
import numpy as np
import pandas as pd
from .common import read, RESULTS, ROOT, FIGURES
from .visualize_results import baseline

def paired_counts(a,b,clusters):
    cols=['email_id','actual_label','predicted_label']
    for frame in [a,b]:
        if frame[cols].isna().any().any() or not frame.email_id.is_unique or not frame.actual_label.isin([0,1]).all() or not frame.predicted_label.isin([0,1]).all(): raise ValueError('Invalid prediction rows')
    if set(a.email_id)!=set(b.email_id): raise ValueError('Different test IDs')
    j=a[cols].merge(b[cols],on='email_id',suffixes=('_a','_b'),validate='one_to_one')
    if not j.actual_label_a.equals(j.actual_label_b): raise ValueError('Different test labels')
    j=j.merge(clusters[['email_id','duplicate_cluster_id']],on='email_id',how='left',validate='one_to_one')
    if j.duplicate_cluster_id.isna().any(): raise ValueError('Missing cluster IDs')
    for tag in ['a','b']:
        y=j.actual_label_a; p=j['predicted_label_'+tag]
        for name,mask in [('tn',(y==0)&(p==0)),('fp',(y==0)&(p==1)),('fn',(y==1)&(p==0)),('tp',(y==1)&(p==1))]: j[name+'_'+tag]=mask.astype(int)
    return j.groupby('duplicate_cluster_id')[[f'{n}_{t}' for t in ['a','b'] for n in ['tn','fp','fn','tp']]].sum().to_numpy()

def bootstrap(counts,repetitions=2000,seed=42):
    rng=np.random.default_rng(seed); values=[]
    def scores(v):
        tn,fp,fn,tp=v; den=2*tp+fp+fn
        return np.array([(tn+tp)/v.sum(),2*tp/den if den else np.nan])
    point=scores(counts.sum(axis=0)[4:])-scores(counts.sum(axis=0)[:4])
    for _ in range(repetitions):
        sample=counts[rng.integers(0,len(counts),size=len(counts))].sum(axis=0)
        values.append(scores(sample[4:])-scores(sample[:4]))
    values=np.array(values); out=[]
    for i,metric in enumerate(['accuracy','f1']):
        valid=values[np.isfinite(values[:,i]),i]; lo,hi=np.percentile(valid,[2.5,97.5]) if len(valid) else (np.nan,np.nan)
        out.append(dict(metric=metric,difference_pp=point[i]*100,lower_pp=lo*100,upper_pp=hi*100,valid_replicates=len(valid),skipped=repetitions-len(valid),clusters=len(counts)))
    return out

def main():
    m=read('metrics.csv'); control=read('size_matched_results.csv'); expected=read('controlled_training_comparison.csv'); sampling=read('size_matched_sampling_summary.csv')
    assert len(sampling)==5 and sampling.source_label_distribution_matched.eq(True).all()
    rows=[]
    for r in expected.itertuples():
        group=control[control.model==r.model]; assert len(group)==5 and group.sampling_seed.nunique()==5
        v=group[r.metric]; assert np.isclose(v.mean(),r.random_control_mean) and np.isclose(v.std(ddof=1),r.random_control_std)
        rows.append(dict(model=r.model,metric=r.metric,original=r.baseline,deduplicated=r.deduplicated,mean=v.mean(),sample_sd=v.std(ddof=1),minimum=v.min(),maximum=v.max(),dedup_minus_mean=r.deduplicated-v.mean(),n=len(v)))
    summary=pd.DataFrame(rows); summary.to_csv(FIGURES/'control_statistics.csv',index=False)
    print(summary[summary.metric=='accuracy'].to_string(index=False))
    cluster_path=ROOT/'data/processed/emails_clustered.parquet'
    if not cluster_path.exists():
        print('Aggregate statistics complete; bootstrap skipped (missing clustered parquet).'); return
    clusters=pd.read_parquet(cluster_path,columns=['email_id','duplicate_cluster_id']); out=[]
    for model in ['lr','nb','rf']:
        a=baseline(m).query('experiment == "pooled" and strategy == "near" and model == @model').iloc[0]
        b=m.query('experiment == "pooled_deduplicated" and model == @model'); assert len(b)==1; b=b.iloc[0]
        assert a.split_id==b.split_id
        paths=[RESULTS/'predictions'/f'{r.experiment_id}.csv' for r in [a,b]]
        split=RESULTS/'splits'/f'{a.split_id}.csv'
        if not all(p.exists() for p in [*paths,split]): print('SKIPPED',model,': missing prediction/split files'); continue
        pa,pb=[pd.read_csv(p) for p in paths]; membership=pd.read_csv(split); test=membership[membership.partition=='test']; assert test.email_id.is_unique
        for pred,r in [(pa,a),(pb,b)]:
            assert pred.experiment_id.eq(r.experiment_id).all() and len(pred)==r.test_records
            assert set(pred.email_id)==set(test.email_id)
            assert pred.set_index('email_id').actual_label.sort_index().equals(test.set_index('email_id').target.sort_index())
        for row in bootstrap(paired_counts(pa,pb,clusters)):
            out.append(dict(model=model,baseline_id=a.experiment_id,dedup_id=b.experiment_id,**row))
    if out: pd.DataFrame(out).to_csv(FIGURES/'paired_bootstrap.csv',index=False)

if __name__ == '__main__': main()
