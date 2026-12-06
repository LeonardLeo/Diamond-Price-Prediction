import unittest,tempfile
from pathlib import Path
import pandas as pd
from stress_test import verify_submission

class StressTests(unittest.TestCase):
    def test_submission_rejects_reordered_ids(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"prediction.csv"
            pd.DataFrame({"id":[2,1],"price":[1.,2.]}).to_csv(path,index=False)
            with self.assertRaises(ValueError):verify_submission(path,pd.DataFrame({"id":[1,2]}))
    def test_submission_accepts_correct_order(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"prediction.csv"
            pd.DataFrame({"id":[1,2],"price":[1.,2.]}).to_csv(path,index=False)
            self.assertEqual(verify_submission(path,pd.DataFrame({"id":[1,2]}))["rows"],2)
if __name__=="__main__":unittest.main()
