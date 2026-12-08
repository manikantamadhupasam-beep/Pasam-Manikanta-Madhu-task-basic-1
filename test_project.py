import unittest
from pathlib import Path
import pandas as pd
import joblib
from preprocessing import TextTokenizer, check_wordnet
from train import clean_data
from app import predict_text,render
ROOT=Path(__file__).resolve().parents[1]
class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.bundle=joblib.load(ROOT/'outputs/demo/sentiment_model.joblib')
    def test_negation_preserved(self): self.assertIn('not',TextTokenizer(False)("I don't like it"))
    def test_url_handle_removed(self): self.assertEqual(TextTokenizer(False)('@abc https://example.com great'),['great'])
    def test_cleaning(self):
        df,log=clean_data(pd.DataFrame({'text':['Good','Good','Bad','Bad',None,'  '],'sentiment':['positive','positive','negative','neutral','neutral','positive']}))
        self.assertEqual(len(df),1); self.assertEqual(log['conflicting_rows'],2); self.assertEqual(log['duplicate_rows'],1)
    def test_prediction(self): self.assertIn(predict_text(self.bundle,'Wonderful service'),['positive','negative','neutral'])
    def test_invalid(self):
        for text in ['', '   ', 'x'*5001,'12345', 'zzzzzzzzzzzz']:
            with self.subTest(text=text[:20]),self.assertRaises(ValueError): predict_text(self.bundle,text)
    def test_html_escape(self): self.assertIn('&lt;script&gt;',render('<script>'))
    def test_wordnet(self):
        try: check_wordnet()
        except RuntimeError: self.skipTest('WordNet not installed in test environment')
        self.assertIn('car',TextTokenizer(True)('cars'))
if __name__=='__main__': unittest.main()
