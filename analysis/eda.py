"""Dataset audit plots and summaries."""
import numpy as np
import pandas as pd
from .common import read, save, bars, plt, NAMES, FIGURES

def main():
    a = read('dataset_audit.csv').set_index('source')
    total = read('audit_summary.csv').iloc[0]
    assert a.records.sum() == total.total_records
    assert (a.label_0 + a.label_1 + a.missing_labels).equals(a.records)
    d = read('duplicate_source_summary.csv').set_index('source')
    assert d.records.equals(a.records)
    c = read('duplicate_clusters.csv')
    s = read('duplicate_summary.csv').iloc[0]
    assert c.records.sum() == total.total_records and len(c) == s.total_clusters
    a.index = a.index.map(NAMES)
    d.index = d.index.map(NAMES)
    bars(a[['label_0','label_1']].rename(columns={'label_0':'Negative','label_1':'Positive'}), 'Supplied labels by source', 'Email count', 'class_counts', True)
    bars(a[['label_0','label_1']].div(a.records,axis=0)*100, 'Class composition by source', 'Percent of source records', 'class_balance', True)
    bars(a[['missing_subjects','missing_bodies']].div(a.records,axis=0)*100, 'Missing text fields', 'Percent of source records', 'missingness')
    bars(d[['exact_duplicate_records','near_duplicate_cluster_records']].div(d.records,axis=0)*100, 'Records belonging to exact / near duplicate groups (may overlap)', 'Percent of source records', 'duplicate_rates')
    sizes = c.records.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8,5)); ax.scatter(sizes.index,sizes.values,s=18); ax.set(xscale='log',yscale='log',xlabel='Emails per cluster',ylabel='Number of clusters',title='Duplicate cluster size distribution'); save(fig,'cluster_sizes')
    pairs = read('cross_source_near_duplicates.csv')
    assert len(pairs) == s.cross_source_near_duplicate_pairs
    matrix = pd.DataFrame(0,index=list(NAMES),columns=list(NAMES))
    for row in pairs.itertuples():
        matrix.loc[row.source_a,row.source_b] += 1
        matrix.loc[row.source_b,row.source_a] += 1
    matrix = matrix.rename(index=NAMES,columns=NAMES)
    fig, ax = plt.subplots(figsize=(9,7)); im=ax.imshow(matrix,cmap='Blues'); ax.set_xticks(range(len(matrix)),matrix.columns,rotation=35,ha='right'); ax.set_yticks(range(len(matrix)),matrix.index)
    for i in range(len(matrix)):
        for j in range(len(matrix)):
            ax.text(j,i,str(matrix.iloc[i,j]) if i!=j else '—',ha='center',va='center',color='white' if matrix.iloc[i,j]>matrix.values.max()/2 else 'black')
    ax.set_title('Detected direct cross-source near-duplicate pairs (symmetric)'); fig.colorbar(im,ax=ax,label='Pair count'); save(fig,'cross_source_pairs')
    features = read('feature_source_summary.csv').set_index('source').rename(index=NAMES)
    labels = read('feature_label_summary.csv'); labels['source']=labels.source.map(NAMES)
    for name in features.columns:
        scale = 100 if name.endswith('_ratio') else 1
        unit = 'Mean percent' if scale==100 else 'Mean count per email'
        bars(features[[name]]*scale, name.replace('_',' ').title()+' by source',unit,'feature_'+name)
        bars(labels.pivot(index='source',columns='label',values=name)*scale, name.replace('_',' ').title()+' by supplied label (missing classes omitted)',unit,'label_'+name)
    a.assign(positive_pct=a.label_1/a.records*100,missing_subject_pct=a.missing_subjects/a.records*100,missing_body_pct=a.missing_bodies/a.records*100).to_csv(FIGURES/'dataset_rates.csv')
    d.assign(exact_pct=d.exact_duplicate_records/d.records*100,near_pct=d.near_duplicate_cluster_records/d.records*100).to_csv(FIGURES/'duplicate_rates.csv')
    c.nlargest(10,'records').to_csv(FIGURES/'largest_clusters.csv',index=False)
    matrix.to_csv(FIGURES/'cross_source_pair_counts.csv')
    print(f'{int(total.total_records):,} emails; {int(s.total_clusters):,} clusters; largest {int(s.largest_cluster)}; {len(pairs)} cross-source direct pairs.')

if __name__ == '__main__': main()
