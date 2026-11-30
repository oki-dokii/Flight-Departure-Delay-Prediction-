"""Contracts for post-final, development-only calibration of saved probabilities."""
import unittest
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.calibration import calibration_metrics, reliability
from src.primary_calibration import MODELS, KEY, coverage, validation_path, verify_identity


class PrimaryCalibrationTests(unittest.TestCase):
    def test_exact_experiment_identity_rejects_pilot_and_other_fit_modes(self):
        declared=dict(feature_group='G1',fit_mode='full_fold',cohort_ids_sha256='fixed200k',manifest_sha256='manifest',run_id='selected')
        verify_identity(declared,declared,'manifest','fixed200k')
        for field,value in [('cohort_ids_sha256','pilot20k'),('fit_mode','sampled'),('feature_group','G0'),('run_id','default')]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,'fixed-200k'):
                verify_identity(dict(declared,**{field:value}),declared,'manifest','fixed200k')

    def test_exact_coverage_rejects_pilot_missing_duplicate_and_other_models(self):
        rows=pd.DataFrame(product(MODELS,(360,60),range(1,5),(42,73,101)),columns=KEY)
        coverage(rows)
        for bad in (rows.iloc[:-1],pd.concat([rows,rows.iloc[:1]]),rows.assign(model='pilot_lightgbm')):
            with self.assertRaisesRegex(ValueError,'240'):
                coverage(bad)

    def test_validation_roots_reject_holdout_and_raw(self):
        for root in ('data/raw','data/holdout','data/final_once','data/test'):
            with self.assertRaisesRegex(ValueError,'development'):
                validation_path(Path(root),'lightgbm',360,1,42)

    def test_signed_bias_and_actual_training_reference_hand_calculation(self):
        # Training labels [0,0,0,1] imply p_ref=.25, independent of y_valid=[0,1].
        m,_=calibration_metrics([0,1],[.2,.6],.25,bins=2)
        self.assertAlmostEqual(m['brier'],.10)
        self.assertAlmostEqual(m['calibration_bias'],-.10)
        self.assertAlmostEqual(m['base_rate_brier'],.3125)
        self.assertAlmostEqual(m['brier_skill'],.68)
        majority,_=calibration_metrics([0,1],[0,0],.25)
        self.assertEqual(majority['brier'],.5)
        self.assertLess(majority['brier_skill'],0)

    def test_degenerate_reference_and_invalid_base(self):
        m,_=calibration_metrics([0,0],[0,0],0)
        self.assertEqual(m['base_rate_brier'],0)
        self.assertTrue(np.isnan(m['brier_skill']))
        for p in (-1,2,np.nan):
            with self.assertRaises(ValueError):calibration_metrics([0,1],[.1,.9],p)

    def test_tied_bins_are_unsplit_supported_and_bootstrap_deterministic(self):
        y=[0,1,0,1,0,1];p=[0,0,.3,.3,.9,.9];days=['a','a','b','b','c','c']
        a=reliability(y,p,days=days,bootstrap=30,seed=20261130)
        b=reliability(y,p,days=days,bootstrap=30,seed=20261130)
        pd.testing.assert_frame_equal(a,b)
        self.assertEqual(a.n.sum(),6)
        self.assertTrue((a.n>0).all())
        self.assertTrue(a.groupby(['lower','upper']).size().eq(1).all())
