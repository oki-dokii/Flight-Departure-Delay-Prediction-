"""Verify extracted final evidence without training, BTS data or repository imports."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

MODELS = {'majority','decision_tree','random_forest','pca_rf','pca_rf_control',
          'adaboost','gradient_boosting','xgboost','lightgbm','catboost'}


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def verify(folder):
    folder = folder.resolve()
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        path = (folder/name).resolve()
        if not path.is_relative_to(folder) or digest(path) != sha:
            raise ValueError(f'Checksum/path failure: {name}')
    run = json.loads((folder/'evidence/run.json').read_text())
    config = folder/'frozen_config.json'
    if digest(config) != run['configuration_sha256']:
        raise ValueError('Frozen configuration digest differs')
    expected = {f'{model}_{cp}.parquet' for model in MODELS for cp in (360,60)}
    if {p.name for p in (folder/'predictions').glob('*.parquet')} != expected:
        raise ValueError('Expected exactly 20 prediction files')
    scores = pd.read_csv(folder/'evidence/test_scores.csv').set_index(['model','checkpoint_minutes'],verify_integrity=True)
    if set(scores.index) != {(model,cp) for model in MODELS for cp in (360,60)}:
        raise ValueError('Unexpected published score keys')
    reference = None
    rebuilt = []
    for name in sorted(expected):
        path = folder/'predictions'/name
        model, cp = path.stem.rsplit('_',1);cp=int(cp)
        frame = pd.read_parquet(path)
        if len(frame) != 1115430 or len(frame) != run['eligible_flights'] or frame.index.has_duplicates or frame.index.hasnans:
            raise ValueError(f'Invalid cohort: {name}')
        if not frame.LATE.isin([0,1]).all():
            raise ValueError(f'Invalid labels: {name}')
        if reference is None:
            reference = frame.LATE.copy()
            h=pd.util.hash_pandas_object(frame.index,index=False).to_numpy(dtype='<u8')
            if hashlib.sha256(h.tobytes()).hexdigest() != run['scoring_ids_sha256']:
                raise ValueError('Cohort digest differs from execution receipt')
        else:
            pd.testing.assert_series_equal(reference,frame.LATE)
        prob=frame.probability.to_numpy()
        if not np.isfinite(prob).all() or ((prob<0)|(prob>1)).any():
            raise ValueError(f'Invalid probabilities: {name}')
        receipt=json.loads((folder/'evidence/fit_receipts'/f'{path.stem}.json').read_text())
        if receipt['prediction_sha256'] != digest(path):
            raise ValueError(f'Fit receipt hash differs: {name}')
        row=scores.loc[(model,cp)]
        ap=average_precision_score(frame.LATE,prob);roc=roc_auc_score(frame.LATE,prob)
        if not np.allclose([ap,roc],[row.test_pr_auc,row.test_roc_auc],atol=1e-12,rtol=0):
            raise ValueError(f'Rebuilt metrics differ: {name}')
        rebuilt.append({'model':model,'checkpoint_minutes':cp,'test_pr_auc':ap,'test_roc_auc':roc})
    print(json.dumps({'verified':True,'prediction_files':len(rebuilt),'eligible_test_flights':len(reference),
                      'training_flights':run['training_rows'],'metric_tolerance':1e-12},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path)
    verify(p.parse_args().folder)
