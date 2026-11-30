"""Build separately versioned development G2 weather-v2 matrices/audits; no fitting."""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.evaluate import revision
from src.features import AUDITED_PREDICTORS
from src.history import file_sha256
from src.phase_b_classical import write_json
from src.run_classical import read_manifest,paired_metadata,checkpoint_features
from src.splits import TIME,START,DEVELOPMENT_END
from src.weather_v2 import REVISION,CONTEXT_START,LAGS,VALUES,PREDICTORS,load_development_raw,normalize,features


def run(raw_path, mapping_path, g1_manifest, output, mode='assumed'):
    if output.exists():raise FileExistsError('Use a new weather-v2 output directory')
    raw,source=load_development_raw(raw_path)
    inputs=read_manifest(g1_manifest);meta=paired_metadata(inputs)
    mapping=pd.read_csv(mapping_path)
    if inputs.schema.predictors!=tuple((p['name'],p['role']) for p in AUDITED_PREDICTORS):
        raise ValueError('Require the unchanged G1 schema as the baseline')
    input_hashes={str(p):file_sha256(p) for p in [inputs.development,*[cp.path for cp in inputs.checkpoints],
        *([inputs.sampled_ids] if inputs.sampled_ids else [])]}
    output.mkdir(parents=True)
    coverage=[];missing=[];ages=[];receipts=[]
    grid=LAGS if mode=='assumed' else (None,)
    for lag in grid:
        tag=f'assumed-{lag}m' if lag is not None else 'actual-receipt'
        directory=output/tag;directory.mkdir()
        weather=normalize(raw,mode=mode,lag_minutes=lag,evidence=source.get('timing_evidence'),trace_token=source.get('trace_token','T'))
        weather.to_parquet(directory/'observations.parquet',index=False)
        checkpoints=[]
        for cp in inputs.checkpoints:
            g1=checkpoint_features(cp,inputs.schema,meta.index)
            targets=meta.assign(Origin=g1.origin)
            wx,diag=features(targets,targets[TIME]-pd.Timedelta(minutes=cp.minutes),weather,mapping)
            X=pd.concat([g1,wx],axis=1)
            pd.testing.assert_frame_equal(X[g1.columns],g1)
            X.reset_index().to_parquet(directory/f'features_G2_{cp.minutes}m.parquet',index=False)
            diag.reset_index().to_parquet(directory/f'diagnostics_{cp.minutes}m.parquet',index=False)
            obs=diag.observation_age_minutes.dropna()
            ages.append(dict(variant=tag,checkpoint_minutes=cp.minutes,n=len(obs),p50=obs.median(),p95=obs.quantile(.95),max=obs.max()))
            for c in VALUES:
                missing.append(dict(variant=tag,checkpoint_minutes=cp.minutes,variable=c,rows=len(wx),
                    missing=int(wx[c].isna().sum()),null_with_available_report=int((wx[c].isna()&wx.weather_missing.eq(0)).sum())))
            audit=diag.assign(month=targets[TIME].dt.strftime('%Y-%m'),origin=targets.Origin,available=wx.weather_missing.eq(0))
            for group in ('month','origin'):
                for key,part in audit.groupby(group):
                    coverage.append(dict(variant=tag,checkpoint_minutes=cp.minutes,group=group,key=key,flights=len(part),
                        available_reports=int(part.available.sum()),coverage=float(part.available.mean()),
                        reasons=json.dumps(part.weather_reason.value_counts().to_dict(),sort_keys=True)))
            feature_path=directory/f'features_G2_{cp.minutes}m.parquet'
            checkpoints.append(dict(offset_minutes=cp.minutes,path=str(feature_path.resolve()),source_release=inputs.release,sha256=file_sha256(feature_path)))
        manifest=dict(development=dict(path=str(inputs.development),release=inputs.release),
            sampled_ids=str(inputs.sampled_ids) if inputs.sampled_ids else None,feature_spec_revision=f'{REVISION}-{tag}',
            predictors=[dict(name=n,role=r) for n,r in inputs.schema.predictors]+PREDICTORS,checkpoints=checkpoints,
            exploratory=True,availability_mode=mode,assumed_lag_minutes=lag,receipt_evidence=source.get('timing_evidence'),
            freshness='checkpoint - observation_time <= 6 hours; inclusive',station_map_sha256=file_sha256(mapping_path),
            source_sha256=file_sha256(raw_path),normalized_sha256=file_sha256(directory/'observations.parquet'),
            g1_input_sha256=input_hashes,
            legacy_g1_manifest_sha256=inputs.fingerprint,code_revision=revision(),development_bounds=[str(START),str(DEVELOPMENT_END)],
            context_start_utc=str(CONTEXT_START),source_sidecar_sha256=file_sha256(raw_path.with_suffix('.json')),
            station_map_revision='weather-v2-map-2026-11-30',
            source_documentation=['https://mesonet.agron.iastate.edu/request/download.phtml?network=IA_ASOS',
                'https://www.weather.gov/media/asos/aum-toc.pdf','https://www.weather.gov/media/surface/WSOH8.pdf'],
            conventions='unknown=null; explicit zero retained; trace numeric=null plus indicator; no gust group is not measured zero',
            units=dict(tmpf='F -> C',sknt='knots',gust='knots',vsby='statute miles',p01i='inches since hourly reset -> mm'),
            duplicate_policy='identical coalesce; untimed conflicts unavailable; vetted timed versions as-of; same-instant conflicts unavailable',
            code_sha256={str(p):file_sha256(p) for p in map(Path,['src/weather_v2.py','src/build_weather_v2.py','src/features.py'])})
        write_json(directory/'manifest_G2.json',manifest);receipts.append(manifest)
    pd.DataFrame(coverage).to_csv(output/'coverage.csv',index=False)
    pd.DataFrame(missing).to_csv(output/'missingness.csv',index=False)
    pd.DataFrame(ages).to_csv(output/'observation_age.csv',index=False)
    dev=raw.loc[raw.obs_time_utc>=START]
    write_json(output/'normalization_audit.json',dict(development_rows=len(dev),context_rows=len(raw)-len(dev),
        legacy_precip_missing_to_zero_candidates=int(pd.to_numeric(dev.p01i,errors='coerce').isna().sum()),
        legacy_gust_missing_to_zero_candidates=int((pd.to_numeric(dev.sknt,errors='coerce').notna()&pd.to_numeric(dev.gust,errors='coerce').isna()).sum()),
        variants=receipts,predictive_ablation='not executed by this feature/audit builder; requires separate matched development evaluation'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-path',type=Path,required=True);p.add_argument('--mapping-path',type=Path,required=True)
    p.add_argument('--g1-manifest',type=Path,default=Path('data/backup_200k/manifest_G1.json'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--mode',choices=['assumed','actual'],default='assumed')
    run(**vars(p.parse_args()))
