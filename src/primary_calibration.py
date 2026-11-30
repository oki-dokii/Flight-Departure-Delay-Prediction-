"""Retrospective fixed-200k G1 validation calibration; no fitting or holdout inputs."""
import argparse
import json
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.calibration import calibration_metrics
from src.evaluate import SEEDS, revision
from src.history import file_sha256
from src.phase_b_classical import build_fits, id_digest, write_json
from src.selected_calibration import verify_predictions
from src.splits import TIME
from tools.prepare_200k_final import verify_package

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('majority', 'decision_tree', 'random_forest', 'pca_rf_control', 'pca_rf',
          'adaboost', 'gradient_boosting', 'xgboost', 'lightgbm', 'catboost')
KEY = ['model', 'checkpoint_minutes', 'fold', 'seed']
METRICS = ['brier', 'brier_skill', 'ece', 'calibration_bias', 'base_rate_brier',
           'observed_rate', 'mean_prediction']
LABELS = dict(majority='Majority', decision_tree='Decision tree', random_forest='Random forest',
              pca_rf_control='Matched forest', pca_rf='PCA forest', adaboost='AdaBoost',
              gradient_boosting='Gradient boosting', xgboost='XGBoost', lightgbm='LightGBM', catboost='CatBoost')


def coverage(frame):
    expected = set(product(MODELS, (360, 60), range(1, 5), SEEDS))
    if (len(frame) != 240 or frame.duplicated(KEY).any()
            or set(frame[KEY].itertuples(index=False, name=None)) != expected):
        raise ValueError('Require exactly 240 unique primary model/checkpoint/fold/seed exports')


def validation_path(root, model, minutes, fold, seed):
    if any(p.lower() in ('raw', 'test', 'final_once') or 'holdout' in p.lower() for p in root.parts):
        raise ValueError('Only development validation sources are allowed')
    owner = 'classical' if model in MODELS[:5] else 'boosting'
    base = (root / owner / 'predictions').resolve()
    path = (base / str(minutes) / model / f'{fold}-{seed}.parquet').resolve()
    if not path.is_relative_to(base):
        raise ValueError('Prediction path escapes validation root')
    return path


def verify_identity(actual, declared, manifest_hash, cohort_hash):
    if (actual != declared or actual.get('feature_group') != 'G1' or actual.get('fit_mode') != 'full_fold'
            or actual.get('cohort_ids_sha256') != cohort_hash or actual.get('manifest_sha256') != manifest_hash):
        raise ValueError('Source is not the exact selected fixed-200k G1 full-fold experiment')


def plot(output, bins):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for minutes in (360, 60):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), gridspec_kw={'height_ratios': [3, 1]}, sharex='col')
        for j, cp in enumerate((360, 60)):
            focal = bins[(bins.model == 'lightgbm') & (bins.checkpoint_minutes == cp) & (bins.seed == 42)]
            for fold, b in focal.groupby('fold'):
                axes[0,j].plot(b.predicted, b.observed, 'o-', label=f'Fold {fold}')
                axes[0,j].fill_between(b.predicted, b.observed_lo, b.observed_hi, alpha=.1)
                axes[1,j].plot(b.predicted, b.n, 'o-', label=f'Fold {fold}')
            axes[0,j].plot([0,1],[0,1],'--',color='gray')
            axes[0,j].set(title=f'LightGBM: {cp} minutes', ylabel='Observed late fraction', xlim=(0,1),ylim=(0,1))
            axes[0,j].legend(fontsize=8)
            axes[1,j].set(xlabel='Mean predicted probability',ylabel='Bin count')
        fig.suptitle('Selected 200k validation; seed 42; 95% day-block intervals; no recalibration')
        fig.tight_layout();fig.savefig(output/'figures/lightgbm_reliability.png',dpi=160);plt.close(fig)
        break
    for cp in (360,60):
        fig, axes = plt.subplots(5,2,figsize=(12,20))
        for ax, model in zip(axes.flat, MODELS):
            part = bins[(bins.model == model) & (bins.checkpoint_minutes == cp) & (bins.seed == 42)]
            for fold,b in part.groupby('fold'):
                ax.scatter(b.predicted,b.observed,s=10+40*b.n/b.n.max(),label=f'Fold {fold}')
                ax.plot(b.predicted,b.observed,linewidth=.8)
                ax.fill_between(b.predicted,b.observed_lo,b.observed_hi,alpha=.1)
            ax.plot([0,1],[0,1],'--',color='gray');ax.set(title=LABELS[model],xlim=(0,1),ylim=(0,1),xlabel='Predicted probability',ylabel='Observed fraction')
            ax.legend(fontsize=7)
        fig.suptitle(f'Selected 200k validation: {cp} minutes, seed 42; marker area shows bin support')
        fig.tight_layout();fig.savefig(output/f'figures/all_models_{cp}.png',dpi=130);plt.close(fig)


def run(benchmark, output, bootstrap=200, bootstrap_seed=20261130):
    if output.exists():
        raise FileExistsError('Choose a new analysis directory; preserve previous evidence')
    validation_path(benchmark,'lightgbm',360,1,42)
    inputs, schema, meta, hashes = verify_package()
    published = ROOT/'results/g1_200k'
    master = pd.read_csv(published/'master_results.csv');coverage(master)
    index = pd.read_csv(published/'final_preparation/validation_prediction_index.csv');coverage(index)
    index = index.set_index(KEY,verify_integrity=True)
    identities = {}
    for owner in ('classical','boosting'):
        declared = json.loads((published/f'{owner}_experiment.json').read_text())
        actual = json.loads((benchmark/owner/'experiment.json').read_text())
        verify_identity(actual,declared,inputs.fingerprint,id_digest(meta.index))
        identities[owner] = actual
    fits = {(k['fold'],k['seed']):(train,valid,k) for train,valid,k in build_fits(meta,('full_fold',))['full_fold']}
    rows=[];tables=[];sources=[];missing=[]
    for r in master.itertuples():
        path=validation_path(benchmark,r.model,r.checkpoint_minutes,r.fold,r.seed)
        if not path.is_file(): missing.append(str(path))
    if missing:
        raise FileNotFoundError('Missing selected validation exports: '+json.dumps(missing))
    for r in master.itertuples():
        path=validation_path(benchmark,r.model,r.checkpoint_minutes,r.fold,r.seed)
        checksum=file_sha256(path)
        key=(r.model,r.checkpoint_minutes,r.fold,r.seed)
        if checksum != index.loc[key,'sha256']:raise ValueError('Prediction checksum differs from frozen validation index')
        train,valid,fit = fits[r.fold,r.seed]
        for field in ('train_rows','validation_rows','train_ids_sha256','validation_ids_sha256'):
            if getattr(r,field) != fit[field]:raise ValueError('Fit membership differs from saved experiment')
        owner='classical' if r.model in MODELS[:5] else 'boosting'
        identity=identities[owner]
        if r.revision != identity['revision'] or r.feature_group != 'G1' or r.fit_mode != 'full_fold':
            raise ValueError('Published row identity differs')
        expected=meta.iloc[valid]
        fields=dict(model=r.model,checkpoint_minutes=r.checkpoint_minutes,fold=r.fold,seed=r.seed,fit_mode='full_fold')
        probabilities=verify_predictions(pd.read_parquet(path),expected,fields,identity['run_id'],'G1')
        ap=average_precision_score(expected.LATE,probabilities);roc=roc_auc_score(expected.LATE,probabilities)
        np.testing.assert_allclose([ap,roc],[r.pr_auc,r.roc_auc],atol=1e-12,rtol=0)
        base=float(meta.LATE.iloc[train].mean())
        metrics,b=calibration_metrics(expected.LATE,probabilities,base,days=expected[TIME].dt.floor('D').astype('int64'),
                                     bootstrap=bootstrap,seed=bootstrap_seed)
        rows.append(dict(**fields,**metrics,training_prevalence=base,train_rows=len(train),validation_rows=len(valid),
                         reference_degenerate=metrics['base_rate_brier']==0,pr_auc=ap,roc_auc=roc))
        tables.append(b.assign(**fields));sources.append(dict(**fields,path=str(path),sha256=checksum))
    output.mkdir(parents=True);(output/'tables').mkdir();(output/'figures').mkdir()
    data=pd.DataFrame(rows);bins=pd.concat(tables,ignore_index=True)
    data.to_csv(output/'tables/per_export.csv',index=False);bins.to_csv(output/'tables/reliability_bins.csv',index=False)
    grouped=data.groupby(['model','checkpoint_minutes'])[METRICS]
    summary=grouped.mean().add_suffix('_mean').join(grouped.std(ddof=0).add_suffix('_std')).reset_index()
    summary.to_csv(output/'tables/aggregate.csv',index=False)
    pd.DataFrame(sources).to_csv(output/'tables/source_predictions.csv',index=False)
    plot(output,bins)
    lines=[r'\begin{center}\scriptsize',r'\begin{tabular}{llrrrr}\toprule',r'Model & Horizon & Brier & Skill & ECE & Bias \\\midrule']
    for r in summary.itertuples():
        cells=[f'{getattr(r,m+"_mean"):.4f} $\\pm$ {getattr(r,m+"_std"):.4f}' for m in METRICS[:4]]
        lines.append(LABELS[r.model]+f' & {r.checkpoint_minutes//60}h & '+' & '.join(cells)+r' \\')
    lines.append(r'\bottomrule\end{tabular}\end{center}')
    (output/'calibration_table.tex').write_text('\n'.join(lines)+'\n')
    record=dict(mode='retrospective_selected_200k_validation_after_final_evaluation',no_model_or_calibrator_fit=True,
        holdout_predictions_read=False,verified_exports=240,code_revision=revision(),analysis_source_sha256=file_sha256(Path(__file__)),
        identities=identities,package_sha256=hashes,bootstrap_replicates=bootstrap,bootstrap_seed=bootstrap_seed,
        source_code_sha256={name:file_sha256(ROOT/name) for name in ('src/primary_calibration.py','src/calibration.py','src/selected_calibration.py','tools/prepare_200k_final.py')},
        bins='10 per-export probability quantiles; tied edges collapsed; identical probabilities never split; empty bins omitted; observed ranges exported',
        intervals='95% percentile whole scheduled-UTC-day bootstrap; fixed bins; conditional on fitted model; not refitting uncertainty or all between-day dependence',
        aggregation='unweighted means and population standard deviations across four folds and three seeds; repeated flights are not independent; no pooling or ensemble',
        figure_policy='seed 42, four separate fold curves; no seed averaging',
        source_artifact_sha256={str(p.relative_to(ROOT)):file_sha256(p) for p in [published/'master_results.csv',published/'selected_recipes.json',published/'boosting_recipes.json',published/'final_preparation/validation_prediction_index.csv']},
        versions={n:version(n) for n in ('numpy','pandas','scikit-learn','matplotlib')})
    record['output_sha256']={str(p.relative_to(output)):file_sha256(p) for p in output.rglob('*') if p.is_file()}
    write_json(output/'provenance.json',record)
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--bootstrap',type=int,default=200);p.add_argument('--bootstrap-seed',type=int,default=20261130)
    run(**vars(p.parse_args()))
