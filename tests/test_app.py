"""Exercise the real Streamlit script and trusted saved inference artifact.

File uploads are supplied in memory because AppTest has no file-uploader driver.
Synthetic labels below test UI wiring only; they are not evaluation evidence.
"""
import io
from pathlib import Path
import unittest
from unittest.mock import patch
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import precision_score, recall_score, f1_score
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter('error', InconsistentVersionWarning)
            cls.artifact = joblib.load(ROOT / 'fraud_detector.pkl')
        cls.demo = pd.read_csv(ROOT / 'data/demo_transactions.csv')

    def run_app(self, content=None):
        upload = None if content is None else io.BytesIO(content)
        with patch('streamlit.file_uploader', return_value=upload):
            app = AppTest.from_file(str(ROOT / 'app.py')).run(timeout=30)
        self.assertEqual(len(app.exception), 0, str(app.exception))
        return app

    def test_startup(self):
        app = self.run_app()
        self.assertEqual(app.title[0].value, 'Credit Card Fraud Detection')
        self.assertEqual(len(app.error), 0)

    def test_artifact_contract(self):
        a = self.artifact
        self.assertEqual(a['features'], self.demo.columns.tolist())
        self.assertEqual(a['features'], list(a['model'].feature_names_in_))
        self.assertEqual(a['scaled_features'], list(a['scaler'].feature_names_in_))
        self.assertEqual(a['scaled_features'], ['Time', 'Amount'])
        np.testing.assert_array_equal(a['model'].classes_, [0, 1])
        self.assertEqual(a['threshold'], 0.052072046776210815)

    def test_demo_predictions_match_original_pipeline(self):
        a = self.artifact
        x = self.demo[a['features']].copy()
        x[a['scaled_features']] = a['scaler'].transform(x[a['scaled_features']])
        expected = a['model'].predict_proba(x)[:, 1]
        app = self.run_app(self.demo.to_csv(index=False).encode())
        self.assertEqual(len(app.error), 0)
        self.assertEqual(app.metric[0].value, '20')
        self.assertEqual(len(app.metric), 3)
        results = app.dataframe[-1].value
        np.testing.assert_allclose(results['Fraud Probability'], expected, rtol=0, atol=0)
        np.testing.assert_array_equal(
            results['Prediction'],
            np.where(expected >= a['threshold'], 'Potential Fraud', 'Legitimate')
        )

    def test_optional_labels_metrics(self):
        frame = self.demo.copy()
        frame['Class'] = [0, 1] * 10  # Arbitrary test fixtures, not genuine labels.
        app = self.run_app(frame.to_csv(index=False).encode())
        results = app.dataframe[-1].value
        pred = (results['Prediction'] == 'Potential Fraud').astype(int)
        self.assertEqual(len(app.metric), 6)
        self.assertEqual(app.metric[3].value, f"{precision_score(frame['Class'], pred, zero_division=0):.2%}")
        self.assertEqual(app.metric[4].value, f"{recall_score(frame['Class'], pred, zero_division=0):.2%}")
        self.assertEqual(app.metric[5].value, f"{f1_score(frame['Class'], pred, zero_division=0):.4f}")
        self.assertEqual(int(app.table[0].value.to_numpy().sum()), 20)

    def test_reordered_columns(self):
        frame = self.demo[self.demo.columns[::-1]]
        app = self.run_app(frame.to_csv(index=False).encode())
        self.assertEqual(len(app.error), 0)
        self.assertEqual(len(app.dataframe[-1].value), 20)

    def test_missing_features(self):
        app = self.run_app(b'Time,Amount\n0,1\n')
        self.assertIn('Missing required columns', app.error[0].value)

    def test_empty_inputs(self):
        for content in [b'', b'\xff\xfe', b'"unclosed']:
            with self.subTest(content=content):
                app = self.run_app(content)
                self.assertEqual(len(app.error), 1)

    def test_header_only(self):
        app = self.run_app(self.demo.iloc[:0].to_csv(index=False).encode())
        self.assertIn('no transactions', app.warning[0].value)

    def test_duplicate_columns(self):
        app = self.run_app(b'Time,Time\n0,1\n')
        self.assertIn('unique', app.error[0].value)

    def test_inconsistent_row_width(self):
        content = self.demo.to_csv(index=False) + ','.join(['0'] * 31) + '\n'
        app = self.run_app(content.encode())
        self.assertIn('same number of fields', app.error[0].value)

    def test_invalid_features(self):
        for value in ['invalid', np.nan, np.inf, -np.inf]:
            with self.subTest(value=value):
                frame = self.demo.astype(object)
                frame.loc[0, 'V1'] = value
                app = self.run_app(frame.to_csv(index=False).encode())
                self.assertEqual(len(app.error), 1)

    def test_invalid_labels(self):
        for value in [2, 'fraud', np.nan]:
            with self.subTest(value=value):
                frame = self.demo.copy()
                frame['Class'] = value
                app = self.run_app(frame.to_csv(index=False).encode())
                self.assertIn('Class labels', app.error[0].value)


if __name__ == '__main__':
    unittest.main()
