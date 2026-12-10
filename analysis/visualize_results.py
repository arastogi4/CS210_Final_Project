"""Model performance plots."""
import pandas as pd
import numpy as np
from .common import read, bars, save, plt, MODELS, FIGURES

def baseline(metrics):
    return metrics[metrics.experiment.isin(['pooled','within_ceas','within_enron','cross_ceas_to_enron','cross_enron_to_ceas','cross_ceas_enron_ling_nazario_nigerian_fraud_to_spamassassin']) & metrics.model.isin(MODELS) & metrics.preprocessing.eq('standard') & metrics.engineered.eq(False) & metrics.balanced.eq(False) & metrics.deduplication_method.isna() & metrics.sampling_method.isna() & metrics.label_column.eq('label')].copy()

def main():
    m=read('metrics.csv'); b=baseline(m)
    assert len(b)==24 and not b.duplicated(['experiment','strategy','model']).any(), 'Expected 24 unique baseline rows.'
    assert (b[['tn','fp','fn','tp']].sum(axis=1)==b.test_records).all()
    assert np.allclose((b.tn+b.tp)/b.test_records,b.accuracy)
    assert np.allclose(b.fn/(b.fn+b.tp),b.false_negative_rate)
    names={'within_ceas':'Within CEAS','within_enron':'Within Enron','cross_ceas_to_enron':'CEAS → Enron','cross_enron_to_ceas':'Enron → CEAS','cross_ceas_enron_ling_nazario_nigerian_fraud_to_spamassassin':'Other sources → SpamAssassin'}
    b['setting']=b.experiment.map(names).fillna('Pooled '+b.strategy)
    for metric in ['accuracy','f1','false_negative_rate']:
        bars(b.pivot(index='setting',columns='model',values=metric).rename(columns=MODELS)*100, 'Baseline '+metric.replace('_',' '), 'Percent', 'baseline_'+metric)
    for setting, group in b.groupby('setting'):
        fig, axes=plt.subplots(1,3,figsize=(10,3.8))
        for ax,model in zip(axes,MODELS):
            r=group[group.model==model].iloc[0]; counts=np.array([[r.tn,r.fp],[r.fn,r.tp]])
            ax.imshow(counts,cmap='Blues',vmin=0,vmax=counts.max()); ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predicted',ylabel='Actual',title=MODELS[model])
            for i in range(2):
                for j in range(2): ax.text(j,i,str(counts[i,j]),ha='center',va='center',color='white' if counts[i,j]>counts.max()/2 else 'black')
        fig.suptitle(setting+' — supplied labels'); save(fig,'confusion_'+''.join(x if x.isalnum() else '_' for x in setting))
    b.to_csv(FIGURES/'baseline_metrics.csv',index=False)
    c=read('controlled_training_comparison.csv')
    for metric in ['accuracy','f1','false_negative_rate']:
        rows=c[c.metric==metric].set_index('model').rename(index=MODELS)
        ax=(rows[['baseline','deduplicated','random_control_mean']]*100).rename(columns={'baseline':'Original','deduplicated':'Deduplicated','random_control_mean':'Random matched mean'}).plot.bar(rot=0,figsize=(10,5))
        # SD of five random controls.
        bars_random=ax.containers[2]; ax.errorbar([p.get_x()+p.get_width()/2 for p in bars_random],rows.random_control_mean*100,yerr=rows.random_control_std*100,fmt='none',ecolor='black',capsize=4)
        ax.set(title='Fixed-test training comparison: '+metric.replace('_',' '),ylabel='Percent',xlabel=''); save(ax.figure,'controlled_'+metric)
    sources=read('deduplicated_training_sources.csv').set_index('source'); bars(sources[['retained_records','removed_records']], 'Training records retained and removed', 'Count', 'training_reduction', True)

if __name__ == '__main__': main()
