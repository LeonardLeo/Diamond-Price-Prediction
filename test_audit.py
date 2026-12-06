import unittest
import numpy as np
import pandas as pd
from audit import CellMean, submission, read_input, DATA


class AuditTests(unittest.TestCase):
    def test_original_data(self):
        train,test,sample=read_input(DATA)
        self.assertGreater(len(train),0)
        self.assertEqual(len(test),len(sample))
        self.assertFalse(set(train.id)&set(test.id))

    def test_unseen_cell_and_unknown_band_fallback(self):
        X=pd.DataFrame({"carat_bin":[1,1,2],"quality_bin":[1,1,1]})
        m=CellMean().fit(X,[10,20,100])
        q=pd.DataFrame({"carat_bin":[1,1,3],"quality_bin":[1,2,2]})
        np.testing.assert_allclose(m.predict(q),[15,15,130/3])

    def test_submission_alignment(self):
        sample=pd.DataFrame({"id":[2,1],"price":[0,0]})
        test=pd.DataFrame({"id":[1,2]})
        self.assertEqual(submission(sample,test,[10,20]).price.tolist(),[20,10])
        with self.assertRaises(ValueError):submission(sample,test,[float("nan"),20])

    def test_cell_estimation_only_observes_training_values(self):
        X=pd.DataFrame({"carat_bin":[1,2],"quality_bin":[0,1]})
        m=CellMean(10).fit(X,[20,100])
        np.testing.assert_allclose(m.predict(X),[20,100])

if __name__=="__main__":unittest.main()
