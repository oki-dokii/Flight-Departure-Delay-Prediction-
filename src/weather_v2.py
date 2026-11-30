"""Exploratory weather-v2: nullable measurements and explicit availability.

This module never consumes the legacy mixed-period, zero-filled artifact.
Observation/issue timestamps are not evidence of operator receipt time.
"""
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.history import file_sha256
from src.splits import START, DEVELOPMENT_END, TIME, utc_column

REVISION = 'weather-v2'
CONTEXT_START = START - pd.Timedelta(hours=12)
LAGS = (0, 15, 30, 60)
VALUES = ['wx_temp_c','wx_wind_speed_kt','wx_wind_gust_kt','wx_visibility_mi','wx_precip_1h_mm']
FLAGS = [c+'_missing' for c in VALUES] + ['wx_precip_trace','wx_gust_not_reported']
PREDICTORS = ([dict(name=c,role='numeric') for c in VALUES]
              +[dict(name=c,role='indicator') for c in ['weather_missing',*FLAGS]])


def build_g2(targets, delta, history, weather, mapping):
    """Append corrected weather to unchanged G1; no aircraft-chain code runs."""
    from src.features import build_features
    g1=build_features(targets,delta,history_df=history,feature_group='G1')
    wx,diagnostics=features(targets,targets[TIME]-delta,weather,mapping)
    return pd.concat([g1,wx],axis=1),diagnostics


def development_bounds(frame, name='obs_time_utc'):
    times=utc_column(frame,name)
    if not times.between(CONTEXT_START,DEVELOPMENT_END,inclusive='left').all():
        raise ValueError('weather-v2 accepts bounded development/context observations only; reserved period rejected')
    return times


def load_development_raw(path):
    """Require a separately acquired raw development-only Parquet and sidecar.

    Validate the declared scope before opening measurement payloads. Mixed-year
    archives and normalized legacy columns cannot restore destroyed missingness.
    """
    path=Path(path);meta=json.loads(path.with_suffix('.json').read_text())
    if (meta.get('scope')!='raw_development_only'
            or pd.Timestamp(meta['start_utc']) < CONTEXT_START
            or pd.Timestamp(meta['end_exclusive_utc']) > DEVELOPMENT_END):
        raise ValueError('Require a raw development-only artifact; refuse mixed/reserved-period input before reading measurements')
    if meta.get('sha256') != file_sha256(path):raise ValueError('Development raw weather hash mismatch')
    raw=pd.read_parquet(path)
    if not {'station','obs_time_utc','tmpf','sknt','gust','vsby','p01i'}.issubset(raw):
        raise ValueError('Raw fields required; legacy zero-filled normalized weather is not recoverable')
    development_bounds(raw)
    if not raw.obs_time_utc.between(pd.Timestamp(meta['start_utc']),pd.Timestamp(meta['end_exclusive_utc']),inclusive='left').all():
        raise ValueError('Raw rows contradict declared development bounds')
    return raw,meta


def normalize(raw, *, mode, lag_minutes=None, evidence=None, trace_token='T'):
    """Normalize only development rows; do not impute or select stations.

    Actual mode requires trusted receipt evidence. Assumed mode must declare a
    nonnegative lag. Issue/revision times, if supplied, must themselves be vetted.
    Same-instant conflicts are tombstones, never arbitrary last-row wins.
    """
    obs=development_bounds(raw)
    if mode not in ('actual','assumed'):raise ValueError('Declare actual or assumed availability')
    if mode=='actual' and (not evidence or 'available_at_utc' not in raw):
        raise ValueError('Actual availability requires trustworthy receipt evidence and timestamps')
    if mode=='assumed' and (lag_minutes is None or not np.isfinite(lag_minutes) or lag_minutes < 0):
        raise ValueError('Assumed availability requires an explicit nonnegative latency')
    r=raw.reset_index(drop=True);obs=obs.reset_index(drop=True)
    def numeric(name):
        x=pd.to_numeric(r[name],errors='coerce').astype(float)
        return x.where(np.isfinite(x))
    precip=r.p01i.astype('string').str.strip()
    trace=precip.eq(trace_token).fillna(False)
    if 'metar' in r:
        trace |= r.metar.astype('string').str.contains(r'\bP0000\b',na=False)
    q=numeric('p01i').where(lambda x:x>=0)
    if 'metar' in r:
        precip_unusable=r.metar.astype('string').str.contains(r'\bPNO\b',na=False)
        trace=trace & ~precip_unusable
        q=q.mask(precip_unusable)
    q=q.mask(trace)
    gust=numeric('gust').where(lambda x:x>=0)
    state=pd.Series('unknown',index=r.index,dtype='string')
    state.loc[gust.notna()]='observed'
    if 'metar' in r:
        # A complete wind group without G means no gust group was reported,
        # not an observed gust of zero. Do not infer a functioning gust sensor.
        no_group=r.metar.astype('string').str.contains(r'\b(?:\d{3}|VRB)\d{2,3}KT\b',na=False)
        state.loc[gust.isna() & no_group]='not_reported'
    n=pd.DataFrame(dict(station=r.station.astype('string').str.strip(),obs_time_utc=obs,
        wx_temp_c=(numeric('tmpf')-32)*5/9,
        wx_wind_speed_kt=numeric('sknt').where(lambda x:x>=0),wx_wind_gust_kt=gust,
        wx_visibility_mi=numeric('vsby').where(lambda x:x>=0),wx_precip_1h_mm=q*25.4,
        wx_precip_trace=trace.astype('uint8'),wx_gust_not_reported=state.eq('not_reported').astype('uint8'),
        gust_state=state,precip_state=np.where(trace,'trace',np.where(q.isna(),'unknown',np.where(q.eq(0),'observed_zero','observed')))))
    issue=pd.Series(pd.NaT,index=r.index,dtype='datetime64[ns, UTC]')
    def timing(name):
        for value in r[name].dropna():
            try: timestamp=pd.Timestamp(value)
            except (ValueError,TypeError): continue  # unusable time becomes unavailable below
            if pd.notna(timestamp) and timestamp.tzinfo is None:
                raise ValueError('Timing evidence must use timezone-aware timestamps; never assume receipt timezone')
        return pd.to_datetime(r[name],utc=True,errors='coerce')
    for name in ('issue_time_utc','revision_time_utc'):
        if name in r:
            if not evidence:raise ValueError('Issue/revision timestamp use requires documented timing evidence')
            times=timing(name)
            issue=pd.concat([issue,times],axis=1).max(axis=1)
    if mode=='actual':
        available=timing('available_at_utc')
        available=available.where(available>=obs)
        available=available.where(issue.isna()|(available>=issue))
    else:available=obs+pd.to_timedelta(lag_minutes,unit='min')
    # Issue/revision may postpone availability; it can never establish receipt.
    n['available_at_utc']=(available if mode=='actual' else
        pd.concat([available,issue],axis=1).max(axis=1).where(available.notna()))
    n['availability_mode']=mode
    n['report_reason']='available'
    n.loc[n.station.isna()|n.station.eq(''),'report_reason']='invalid_station'
    n.loc[n.available_at_utc.isna(),'report_reason']='availability_unknown'
    has_measurement=n[VALUES].notna().any(axis=1)|trace
    n.loc[~has_measurement,'report_reason']='unusable_measurements'
    if 'metar' in r:
        n.loc[r.metar.astype('string').str.contains(r'\bNIL\b',na=False),'report_reason']='unsupported_report_state'
    if mode=='assumed' and 'metar' in r:
        corrected=r.metar.astype('string').str.contains(r'\bCOR\b',na=False)&issue.isna()
        n.loc[corrected,'report_reason']='correction_timing_unknown'
    # Compare semantic payloads; different raw strings can describe the same data.
    payload=[*VALUES,'wx_precip_trace','wx_gust_not_reported','gust_state','precip_state','report_reason']
    n['_issue']=issue
    if mode=='assumed':
        for _,g in n.groupby(['station','obs_time_utc'],dropna=False):
            untimed=g.loc[g._issue.isna()]
            if len(untimed[payload].drop_duplicates())>1:
                n.loc[g.index,'report_reason']='conflicting_duplicates_no_timing'
    n=n.drop_duplicates(['station','obs_time_utc','available_at_utc','_issue',*payload])
    # If timing can distinguish revisions, choose only within the same available
    # instant. Conflicts with no distinguishable revision remain unavailable.
    rows=[]
    for _,g in n.groupby(['station','obs_time_utc','available_at_utc'],dropna=False,sort=False):
        if g._issue.notna().all():g=g.loc[g._issue==g._issue.max()]
        row=g.iloc[0].copy()
        if len(g[payload].drop_duplicates())>1:row['report_reason']='conflicting_duplicates_no_order'
        rows.append(row)
    if rows:n=pd.DataFrame(rows).drop(columns='_issue')
    else:n=n.drop(columns='_issue')
    n.loc[n.report_reason.ne('available'),VALUES]=np.nan
    n.loc[n.report_reason.ne('available'),['wx_precip_trace','wx_gust_not_reported']]=0
    for c in VALUES:n[c]=n[c].astype('float32')
    return n.sort_values(['available_at_utc','station','obs_time_utc'],kind='stable').reset_index(drop=True)


def features(targets, cutoff, weather, mapping, freshness_hours=6):
    """Latest observation whose version is available by T; freshness is T-obs.

    Returns diagnostics separately so timestamp/mode/reason fields cannot enter
    a learned predictor matrix accidentally. Targets must remain development-only.
    """
    if not utc_column(targets,TIME).between(START,DEVELOPMENT_END,inclusive='left').all():
        raise ValueError('Corrected weather target features are development-only')
    development_bounds(weather)
    if mapping.origin_iata.duplicated().any():raise ValueError('Station mapping must be unique by origin')
    if not cutoff.index.equals(targets.index):raise ValueError('Checkpoint pairing must match target order')
    out=pd.DataFrame(np.nan,index=targets.index,columns=VALUES,dtype='float32')
    diag=pd.DataFrame(index=targets.index)
    diag['weather_reason']='unmapped';diag['observation_age_minutes']=np.nan
    diag['delivery_latency_minutes']=np.nan;diag['availability_mode']='unavailable'
    good=mapping.loc[mapping.mapped.eq(True)&mapping.station_id.notna()&mapping.station_id.ne('')]
    stations=targets.Origin.map(good.set_index('origin_iata').station_id)
    left=pd.DataFrame(dict(pos=np.arange(len(targets)),station=stations.to_numpy(),cutoff=cutoff.to_numpy()))
    left=left.loc[left.station.notna()].sort_values('cutoff')
    # Build the latest-observation frontier: a late correction to an older
    # observation must not displace a newer observation already available.
    w=weather.loc[weather.available_at_utc.notna()].sort_values(['available_at_utc','obs_time_utc'],kind='stable').copy()
    w['_obs_int']=w.obs_time_utc.astype('int64')
    frontier=w.groupby('station')._obs_int.cummax()
    w=w.loc[w._obs_int.eq(frontier)].drop(columns='_obs_int')
    if len(left) and len(w):
        joined=pd.merge_asof(left,w,on=None,left_on='cutoff',right_on='available_at_utc',by='station',direction='backward',allow_exact_matches=True)
        for row in joined.itertuples():
            pos=row.pos;label=targets.index[pos]
            if pd.isna(row.obs_time_utc):reason='no_available_report'
            else:
                age=(row.cutoff-row.obs_time_utc).total_seconds()/60
                diag.iloc[pos,diag.columns.get_loc('observation_age_minutes')]=age
                diag.iloc[pos,diag.columns.get_loc('delivery_latency_minutes')]=(row.available_at_utc-row.obs_time_utc).total_seconds()/60
                diag.iloc[pos,diag.columns.get_loc('availability_mode')]=row.availability_mode
                reason='stale' if age>freshness_hours*60 else row.report_reason
            diag.iloc[pos,diag.columns.get_loc('weather_reason')]=reason
            if reason=='available':
                for c in VALUES:out.iloc[pos,out.columns.get_loc(c)]=getattr(row,c)
    else:
        diag.loc[stations.notna(),'weather_reason']='no_available_report'
    out['weather_missing']=diag.weather_reason.ne('available').astype('uint8')
    for c in VALUES:out[c+'_missing']=out[c].isna().astype('uint8')
    for c in ('wx_precip_trace','wx_gust_not_reported'):
        out[c]=np.uint8(0)
        if len(left) and len(w):
            for row in joined.itertuples():
                if out.weather_missing.iloc[row.pos]==0:out.iloc[row.pos,out.columns.get_loc(c)]=getattr(row,c)
    return out,diag
