"""Synthetic unit tests (not research results)."""
import unittest
import pandas as pd
from .statistical_analysis import paired_counts, bootstrap

class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.a=pd.DataFrame({'email_id':['a','b','c'],'actual_label':[0,1,1],'predicted_label':[0,0,1]})
        self.b=self.a.copy(); self.b['predicted_label']=[0,1,1]
        self.c=pd.DataFrame({'email_id':['a','b','c'],'duplicate_cluster_id':['x','x','y']})
    def test_point_and_seed(self):
        counts=paired_counts(self.a,self.b,self.c)
        result=bootstrap(counts,100,42)
        self.assertAlmostEqual(result[0]['difference_pp'],100/3)
        self.assertEqual(result,bootstrap(counts,100,42))
    def test_mismatch(self):
        with self.assertRaises(ValueError): paired_counts(self.a,self.b.iloc[:2],self.c)
    def test_label_mismatch(self):
        self.b.loc[0,'actual_label']=1
        with self.assertRaises(ValueError): paired_counts(self.a,self.b,self.c)
    def test_missing_cluster(self):
        with self.assertRaises(ValueError): paired_counts(self.a,self.b,self.c.iloc[:2])

if __name__=='__main__': unittest.main()
