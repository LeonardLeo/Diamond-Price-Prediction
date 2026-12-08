import unittest
import numpy as np
import pandas as pd
from price_lens_data import variance_partition,bands,band_metrics
from price_lens import render

class LensTests(unittest.TestCase):
    def setUp(self):
        self.frame=pd.DataFrame({"carat_bin":[1,1,2,2],"quality_bin":[1,1,2,2],"price":[10,20,30,40]})
    def test_variance_partition(self):
        v=variance_partition(self.frame)
        self.assertAlmostEqual(v["within_share"],.2)
        self.assertAlmostEqual(v["within"]+v["between"],v["total"])
    def test_quantiles_and_fallback(self):
        test=pd.DataFrame({"carat_bin":[1,1,3],"quality_bin":[1,2,2]})
        np.testing.assert_allclose(bands(self.frame,test,.8),[[11,19],[11,19],[13,37]])
    def test_validation_labels_not_used(self):
        test=self.frame.copy()
        a=bands(self.frame,test,.8)
        test["price"]=999
        np.testing.assert_allclose(a,bands(self.frame,test,.8))
    def test_coverage_includes_boundary(self):
        a=band_metrics(np.array([0,1,2,3]),np.array([[1,2],[1,2],[1,2],[1,2]]))
        self.assertEqual((a["coverage"],a["below"],a["above"]),(.5,1,1))
    def test_script_escape(self):
        self.assertIn(r"\u003c/script>",render({"x":"</script>"}))
