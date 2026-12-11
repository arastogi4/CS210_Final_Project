import unittest
import numpy as np
import pandas as pd
from .final_analysis import cluster_intervals, paired, scores, identity, validate_cluster_identity


def fixture(pred):
    return pd.DataFrame({'email_id':['a','b','c','d'],'source':['s']*4,'actual_label':[0,1,1,0],'predicted_label':pred})


class FinalAnalysisTests(unittest.TestCase):
    def test_scores(self):
        np.testing.assert_allclose(scores([2,0,1,1]),[.75,2/3,.5])

    def test_mismatched_labels(self):
        a=fixture([0,1,1,0]); b=a.copy(); b.loc[0,'actual_label']=1
        with self.assertRaises(ValueError): paired(a,b)

    def test_nullable_parquet_identity(self):
        a=fixture([0,1,1,0]); b=a.rename(columns={'actual_label':'label'}).astype({'email_id':'string','source':'string','label':'Int64'})
        validate_cluster_identity(a, identity(b, 'label'), 'fixture')

    def test_cluster_identity_rejects_mismatch(self):
        a=fixture([0,1,1,0]); b=a.rename(columns={'actual_label':'label'}).astype({'label':'Int64'})
        for change in ('label','source','missing'):
            with self.subTest(change=change):
                c=b.copy()
                if change=='label': c.loc[0,'label']=1
                elif change=='source': c.loc[0,'source']='wrong'
                else: c=c.iloc[1:]
                with self.assertRaises(ValueError): validate_cluster_identity(a, identity(c,'label'), 'fixture')

    def test_duplicate_ids(self):
        a=fixture([0,1,1,0]); b=a.copy(); b.loc[0,'email_id']='b'
        with self.assertRaises(ValueError): paired(a,b)

    def test_mean_control_and_row_order(self):
        a=fixture([0,1,1,0]); c1=fixture([0,1,0,0]); c2=fixture([0,0,0,0]); d=fixture([0,0,1,0]); clusters=pd.Series(['x','x','y','y'],index=a.email_id)
        frames=[a,c1,c2,d]; x=cluster_intervals(frames,clusters,100,42); y=cluster_intervals([a,c1.iloc[::-1],c2,d],clusters,100,42)
        self.assertEqual(x,y)
        r=[r for r in x if r['contrast_index']==3 and r['metric']=='accuracy'][0]
        self.assertAlmostEqual(r['difference_pp'],12.5)
        self.assertEqual(r['valid_replicates'],100)

    def test_undefined_fnr(self):
        a=fixture([0,1,1,0]); a.actual_label=0
        x=cluster_intervals([a,a,a],pd.Series(['x']*4,index=a.email_id),20,42)
        self.assertTrue(all(r['skipped']==20 for r in x if r['metric']=='false_negative_rate'))

    def test_missing_cluster(self):
        a=fixture([0,1,1,0]);
        with self.assertRaises(ValueError): cluster_intervals([a,a,a],pd.Series(['x'],index=['a']),10,42)


if __name__=='__main__': unittest.main()
